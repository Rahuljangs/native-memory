"""Build the final report only from complete, independently verified evidence.

Stdlib only. Replays the interface verifier; never imports a model framework,
loads weights, calls an API, executes a library fixture, or runs inference.
Run after BOTH heldout runs and the final CPU tokenizer audit have completed:

    python3.12 revalidation-study/build_results_report.py

Writes RESULTS.md and evidence/analysis.json under --root (this directory by
default). Existing outputs require --overwrite. No output is written on a failed
gate. Build/calibration evidence can never substitute for heldout evidence.
Use --check to rerun all gates and require byte-exact equality with both existing
outputs, without writing anything. This mode is suitable for offline CI.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sys


HERE = Path(__file__).resolve().parent
MODELS = ("qwen3-14b", "tacit-4b")
POLICIES = ("none", "raw", "whole", "components")
MODES = ("prompt_only", "constrained")
CONDITIONS = (
    "stable_unseen_instance", "irrelevant_fact_edit", "relevant_fact_edit",
    "incompatible_version_change", "equivalent_version_bump", "deleted_dependency",
)
METRICS = (
    "correct", "cases", "calls", "parse_errors", "interface_errors",
    "tool_contract_errors", "precondition_errors", "accepted_wrong_runs",
    "accepted_wrong_abstentions", "get_contract_calls", "read_facts_calls",
    "input_tokens", "output_tokens",
)


class EvidenceError(ValueError):
    pass


def require(condition, message):
    if not condition:
        raise EvidenceError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def read(path):
    require(path.is_file(), "Required evidence is absent: " + str(path))
    try:
        return json.loads(path.read_text())
    except (ValueError, OSError) as exc:
        raise EvidenceError("Cannot read evidence: " + str(path)) from exc


def passed(record, label):
    require(record.get("passed") is True and record.get("errors", []) == [],
            label + " did not pass")


def load_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def validate_heldout_run(run):
    """Small independently callable gate; rejects completed build results too."""
    passed(run, "Interface run")
    require(run.get("completed") is True and run.get("split") == "heldout",
            "A completed heldout run is required; build/partial runs are inadmissible")
    require(run.get("model") in MODELS, "Unexpected model")
    require(run.get("independent_instances") == 6 and run.get("policy_cases") == 288,
            "Heldout denominators differ from this frozen study")
    require(set(run.get("modes", {})) == set(MODES), "Both decoder modes are required")
    require(set(run.get("by_condition", {})) == set(CONDITIONS), "Condition coverage differs")
    for mode in MODES:
        require(set(run["modes"][mode]) == set(POLICIES), "Policy coverage differs")
        for policy in POLICIES:
            metric = run["modes"][mode][policy]
            require(metric.get("cases") == 36, "Every model/mode/policy needs all 36 cases")
            require(all(type(metric.get(k)) is int and metric[k] >= 0 for k in METRICS),
                    "Metric is absent, negative, or not an integer")
            require(metric["correct"] <= 36 and metric["calls"] <= 108,
                    "Outcome/action count exceeds the frozen budget")
            require(abs(metric["mean_calls"] - metric["calls"] / 36) < 1e-12,
                    "Mean call count differs from numerator")
            for condition in CONDITIONS:
                cell = run["by_condition"][condition][mode][policy]
                require(cell["cases"] == 6, "Each paired condition needs six cases")
            for key in METRICS:
                require(sum(run["by_condition"][c][mode][policy][key] for c in CONDITIONS)
                        == metric[key], "Condition and aggregate numerators differ: " + key)


def source_proof(root, record, label, resolver):
    resolutions = record.get("source_resolution", [])
    require(bool(resolutions), label + " has no source-resolution evidence")
    for item in resolutions:
        resolver(root, item["original_path"], item["sha256"])


def controls(root, selection_hash):
    directory = root / "evidence/existing-controls"
    summary = read(directory / "summary.json")
    protocol = read(directory / "protocol.json")
    require(summary["protocol_sha256"] == sha(directory / "protocol.json"),
            "Existing-system protocol hash differs")
    require(protocol["selection_sha256"] == selection_hash, "Existing controls use a different selection run")
    require(summary["receipt_count"] == 60 and summary["positive_receipts"] == 22
            and summary["negative_receipts"] == 38, "Existing-control receipt coverage differs")
    require(summary["model_calls"] == summary["new_probe_executions"] == 0,
            "Unexpected execution in mechanical controls")
    native = {r["id"]: r for r in summary["native_checks"]}
    require(len(native) == len(summary["native_checks"]) == 540, "Native control coverage differs")
    result = {}
    for system in ("sepm", "langgraph"):
        record = read(directory / (system + ".json"))
        rows = record["rows"]
        require(record["system"] == system and record["model_calls"] == 0
                and record["network_attempts"] == [] and record["mlx_imported"] is False,
                "Unexpected execution/provenance in " + system)
        require(len(rows) == 540 and len({r["id"] for r in rows}) == 540,
                "Existing-system rows are incomplete or duplicated")
        for row in rows:
            target = native.get(row["id"])
            require(target is not None and row["payload_sha256"] == target["native_payload_sha256"]
                    and row["reuse"] is target["native_reuse"] and row["matches_native"] is True,
                    "Existing-system payload/decision parity failed")
        require(summary["systems"][system] == {"comparisons": 540, "matching": 540},
                "Existing-system summary differs")
        result[system] = {"comparisons": 540, "matching": 540,
                          "provenance": record["provenance"]}
    return result


def gather(root):
    """All completeness gates run before looking at per-model outcome aggregates."""
    evidence = root / "evidence"
    files = {
        "selection": evidence / "selection-verification.json",
        "stress": evidence / "stress/verification.json",
        "probe_cache": evidence / "probe-cache/verification.json",
        "interface": evidence / "interface-verification.json",
        "tokens": evidence / "interface-tokenization-audit.json",
    }
    for path in files.values():
        require(path.is_file(), "Required completed verification is absent: " + str(path))
    records = {key: read(path) for key, path in files.items()}
    for key, record in records.items():
        passed(record, key)
    main, stress, interface, tokens = (records[k] for k in ("selection", "stress", "interface", "tokens"))
    probe_cache = records["probe_cache"]
    require(main.get("status") == stress.get("status") == probe_cache.get("status") == "complete", "CPU evidence is incomplete")
    runs = interface.get("runs", [])
    require(len(runs) == 2 and {r.get("model") for r in runs} == set(MODELS),
            "Exactly the two completed heldout model runs are required")
    for run in runs:
        # Reject partial/build before traversing its metrics.
        require(run.get("completed") is True and run.get("split") == "heldout",
                "Final verifier includes partial or build evidence")
    audit_runs = tokens.get("runs", [])
    audit_names = [r.get("run") for r in audit_runs]
    heldout_names = {r["run"] for r in runs}
    require(len(set(audit_names)) == len(audit_names) and heldout_names <= set(audit_names),
            "Tokenizer audit must cover both heldout runs exactly once")
    require(tokens.get("candidate_audit_passed") is True and tokens.get("network_attempt_count") == 0
            and tokens.get("model_frameworks_imported") == [], "Tokenizer audit was not clean and CPU-only")
    for record in audit_runs:
        passed(record, "Tokenizer run")
        require(record.get("complete") is True, "Tokenizer audit includes partial evidence")
        if record["run"] not in heldout_names:
            name = record["run"]
            require(isinstance(name, str) and Path(name).name == name and name not in (".", ".."),
                    "Unsafe extra tokenizer-audit run path")
            protocol = read(evidence / name / "protocol.json")
            require(protocol.get("split") == "build" and protocol.get("model") in MODELS,
                    "Extra tokenizer audits may only be completed build runs for the same models")

    sys.path.insert(0, str(root))
    verify = load_module(root / "verify_interface.py", "report_interface_verifier")
    selection_verify = load_module(root / "verify_selection.py", "report_selection_verifier")
    require(main["selection_sha256"] == sha(evidence / "selection.json"), "Selection verifier is stale")
    require(stress["results_sha256"] == sha(evidence / "stress/results.json"), "Stress verifier is stale")
    require(probe_cache["results_sha256"] == sha(evidence / "probe-cache/results.json")
            and probe_cache["freeze_sha256"] == sha(evidence / "probe-cache/freeze.json"),
            "Shared probe-cache verifier is stale")
    source_proof(root, main, "Selection", selection_verify.resolve_source)
    source_proof(root, stress, "Stress", selection_verify.resolve_source)
    source_proof(root, probe_cache, "Shared probe cache", selection_verify.resolve_source)
    raw_main, raw_stress = read(evidence / "selection.json"), read(evidence / "stress/results.json")
    require(main["summary"] == raw_main["summary"] and main["curves_summary"] == raw_main["curves_summary"],
            "Selection aggregates differ from bound results")
    require(stress["summary"] == raw_stress["summary"], "Stress aggregates differ from bound results")
    cache_results = read(evidence / "probe-cache/results.json")
    cache_freeze = read(evidence / "probe-cache/freeze.json")
    require(probe_cache["summary"] == {name: {strategy: record["summary"]
                for strategy, record in dataset["strategies"].items()}
                for name, dataset in cache_results["datasets"].items()},
            "Shared probe-cache aggregates differ from bound results")
    require(probe_cache["rows_verified"] == 916 and probe_cache["lifecycle_ledgers_verified"] == 144,
            "Shared probe-cache coverage differs")
    for relative, expected in cache_freeze["inputs_sha256"].items():
        require(sha(root.parent / relative) == expected, "Shared probe-cache frozen input differs: " + relative)
    require(main["accounting"]["downstream_tasks"] == 60 and main["accounting"]["independent_procedures"] == 30
            and main["accounting"]["library_clusters"] == 3, "CPU study denominator differs")
    require(raw_stress["eligible_candidates"] == 169 and raw_stress["eligible_procedures"] == 25,
            "Stress denominator differs from this report's frozen study")
    candidate_path = evidence / "candidates.json"
    candidate_audit, refs = verify.verify_candidates(candidate_path)
    passed(candidate_audit, "Fresh candidate replay")
    require(candidate_audit == interface["candidate_audit"], "Saved candidate verifier is stale")
    sources = {str(p.relative_to(root)): sha(p) for p in files.values()}
    for path in (evidence / "selection.json", evidence / "stress/results.json", candidate_path,
                 evidence / "probe-cache/results.json", evidence / "probe-cache/freeze.json",
                 evidence / "probe-cache/run-protocol.json", root / "verify_probe_cache.py",
                 root / "verify_interface.py", root / "verify_selection.py", root / "audit_tokenizations.py"):
        sources[str(path.relative_to(root))] = sha(path)
    models = {}
    for run in runs:
        validate_heldout_run(run)
        name = run["run"]
        require(Path(name).name == name and name not in (".", ".."), "Unsafe run path")
        directory = evidence / name
        protocol, environment = read(directory / "protocol.json"), read(directory / "environment.json")
        require(protocol["split"] == "heldout" and protocol["model"] == run["model"], "Run protocol mismatch")
        require(environment["model_ref"] == protocol["model_ref"], "Environment model reference mismatch")
        require(environment["architecture"] == "mlx_lm.models.qwen3.Model", "Architecture differs; revise report scope")
        audit = next(r for r in audit_runs if r["run"] == name)
        expected = {file: sha(directory / file) for file in ("protocol.json", "episodes.jsonl", "environment.json")}
        require(audit.get("input_sha256") == expected, "Tokenizer audit lacks exact current input binding: " + name)
        require(audit.get("audit_source_sha256") == sha(root / "audit_tokenizations.py"),
                "Tokenizer-audit source proof differs")
        provenance = tokens["tokenizers"][run["model"]]
        require(audit.get("tokenizer_provenance") == provenance
                and audit.get("tokenizer_provenance_sha256") == digest(provenance),
                "Tokenizer provenance binding differs")
        require(provenance["model_ref"] == protocol["model_ref"] and provenance["tokenizer_files_sha256"],
                "Tokenizer/model identity differs or lacks file hashes")
        for package in ("transformers", "tokenizers"):
            require(provenance[package] == environment["versions"][package], "Tokenizer runtime differs")
        require(audit["episodes"] == run["unique_episodes"] and audit["turns"] == run["actual_model_calls"],
                "Tokenizer audit execution coverage differs")
        fresh = verify.verify_run(directory, candidate_path, refs)
        passed(fresh, "Fresh interface replay")
        require(fresh == run, "Saved interface verification differs from current raw receipts")
        for file in (*expected, "summary.json"):
            sources[str((directory / file).relative_to(root))] = sha(directory / file)
        models[run["model"]] = {
            **{k: run[k] for k in ("run", "split", "independent_instances", "policy_cases", "unique_episodes",
                                  "actual_model_calls", "modes", "by_condition", "paired_decoders", "paired_policies")},
            "model_ref": protocol["model_ref"], "architecture": environment["architecture"],
            "verification_checks": run["checks"], "tokenization_checks": audit["checks"],
            "tokenizer_provenance": provenance,
        }
    parity = controls(root, main["selection_sha256"])
    for filename in ("summary.json", "protocol.json", "sepm.json", "langgraph.json"):
        path = evidence / "existing-controls" / filename
        sources[str(path.relative_to(root))] = sha(path)
    selected, ordered = main["summary"]["selective"], main["curves_summary"]["nearest"]["6"]
    reduction = 100 * (1 - selected["probe_calls"] / ordered["probe_calls"])
    shared = probe_cache["summary"]["main"]
    shared_reduction = 100 * (1 - shared["nearest_1"]["new_probe_calls"] / shared["full_nearest"]["new_probe_calls"])
    require(selected["probe_calls"] == 60 and ordered["probe_calls"] == 170,
            "Frozen main comparison differs; review the report template")
    require(stress["summary"]["selective"]["unsafe_reuse"] == 1
            and stress["summary"]["selective"]["accepted_wrong"] == 0,
            "Frozen stress counterexample differs; review the report template")
    return {
        "schema": "native-memory-revalidation-combined-analysis-v1", "passed": True,
        "study_date": "2026-12-27", "report_generator_sha256": sha(Path(__file__)),
        "inputs_sha256": sources,
        "cpu": {"accounting": main["accounting"], "summary": main["summary"],
                "order_matched_full": ordered, "per_query_probe_reduction_percent": reduction,
                "folds": main["folds"], "authored_repair_upper_bound": main["authored_repair_upper_bound"],
                "verification_checks": main["checks"], "source_resolution": main["source_resolution"]},
        "stress": {"eligible_candidates": raw_stress["eligible_candidates"],
                   "eligible_procedures": raw_stress["eligible_procedures"], "summary": stress["summary"],
                   "counterexamples": stress["selective_counterexamples"], "verification_checks": stress["checks"]},
        "probe_cache": {"summary": probe_cache["summary"], "main_acquisition_reduction_percent": shared_reduction,
                        "verification_checks": probe_cache["checks"], "rows_verified": probe_cache["rows_verified"],
                        "lifecycle_ledgers_verified": probe_cache["lifecycle_ledgers_verified"],
                        "source_resolution": probe_cache["source_resolution"], "limits": probe_cache["limits"]},
        "existing_systems": parity, "models": models,
        "limits": [
            "Main CPU selection uses no LLM; replay probe counts are charged observations, not timings.",
            "Original per-query validation counts omit cross-query memoization; the separate post-result control supplies the stronger cache-aware accounting.",
            "Phase A is post-observation and reuses six independent inputs under paired conditions.",
            "Both models use Qwen3 architecture. Aliased policies share traces and are not independent trials.",
            "Constrained canonical serialization affects model choice; it does not ensure semantic correctness.",
            "Positive receipts are not automatically retired after downstream failure in this replay.",
            "Validation artifacts share the store retention budget with KV artifacts; no joint cache speedup measured.",
        ],
    }


def table(headers, rows):
    return "\n".join(["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
                     + ["| " + " | ".join(str(v) for v in row) + " |" for row in rows])


def render(data):
    cpu, stress = data["cpu"], data["stress"]
    s, f = cpu["summary"]["selective"], cpu["order_matched_full"]
    cache = data["probe_cache"]
    shared_main = cache["summary"]["main"]
    shared_selected, shared_full = shared_main["nearest_1"], shared_main["full_nearest"]
    stress_selected = cache["summary"]["stress"]["nearest_1"]
    stress_full = cache["summary"]["stress"]["full_nearest"]
    stress_random = cache["summary"]["stress"]["random_4"]
    qwen_modes = data["models"]["qwen3-14b"]["modes"]
    tacit_modes = data["models"]["tacit-4b"]["modes"]
    lines = [
        "# Scoped procedure memory: verified results", "", "**Evidence date: 27 December 2026.**", "",
        f"With deterministic probe observations cached across queries, nearest-one validation acquires "
        f"**{shared_selected['new_probe_calls']} observations versus {shared_full['new_probe_calls']}** for nearest-order full replay "
        f"(**{cache['main_acquisition_reduction_percent']:.1f}% fewer**) on the directed 60-input CPU set. "
        f"Both preserve {s['correct_reuse']} correct reuses and {s['appropriate_abstention']} appropriate abstentions. "
        "This stronger cost control was added after the original results. "
        "A subsequent stress set contains one unsafe reuse, so this does not establish zero-risk reuse. "
        "The model interface experiment below is a separate, post-observation ablation. "
        "Constrained decoding changes component-filtering correctness from "
        f"{qwen_modes['prompt_only']['components']['correct']}→{qwen_modes['constrained']['components']['correct']}/36 for Qwen3-14B "
        f"and {tacit_modes['prompt_only']['components']['correct']}→{tacit_modes['constrained']['components']['correct']}/36 for Tacit-4B; "
        "decoder effects depend on the model and memory policy, with no monotonic gain across these runs. "
        "Under stress, the acquisition advantage over full replay becomes small, while a random control acquires fewer observations "
        "than nearest-one with no unsafe reuse but more unnecessary abstentions. The evidence supports a reproducible risk–cost pilot, "
        "not a general efficiency/reliability advantage, new memory architecture, or file-format accuracy advantage.", "",
        "## Main CPU experiment", "",
        "Thirty authored procedures span three real upgrades: NumPy 1.26.4→2.0.2, pandas 1.5.3→2.0.3, "
        "and Pydantic 1.10.21→2.10.6. Each has six old reference inputs and two downstream inputs. "
        "The selector uses generic JSON input features; budget selection holds out one library and trains on the other two. "
        "Humans authored the cases after reading migration documentation. Library holdout does not imply author blindness.", "",
        "**No LLM selects probes or generates repairs in this experiment.** Policies replay recorded actual library calls. "
        "The original probe counts charge requested observations separately for each query, without cross-query probe memoization; "
        "they are not independent reruns or wall-clock speedups. "
        "All 240 old source/input checks pass; the 180 reference-construction calls are a subset, not another 180 checks. "
        "Common preparation, storage and downstream execution are excluded from the probe-reduction percentage.", "",
    ]
    rows = []
    for label, item in [("Raw reuse", cpu["summary"]["raw"]), ("Version retirement", cpu["summary"]["retire"]),
                        ("Nearest-first full replay (cap 6)", f), ("Nearest selected (cap 1)", s),
                        ("Random, matched cap 1", cpu["summary"]["random_matched"]),
                        ("Random, independently tuned", cpu["summary"]["random_tuned"]),
                        ("Original-order full replay", cpu["summary"]["full"])]:
        rows.append([label, item["correct_reuse"], item["unsafe_reuse"], item["accepted_wrong"],
                     item["appropriate_abstention"], item["unnecessary_abstention"], item["probe_calls"]])
    lines += [table(["Policy (60 inputs)", "Correct reuse", "Unsafe reuse", "Accepted wrong", "Correct abstain", "Unneeded abstain", "Probes"], rows), "",
              "Unsafe reuse includes accepted wrong answers and rejected downstream executions; accepted wrong is a subset. "
              "Both full-replay baselines stop at the first mismatch. The nearest-first cap-6 row controls probe order within the original per-query accounting; "
              f"the {s['probe_calls']}-versus-{f['probe_calls']} comparison is {cpu['per_query_probe_reduction_percent']:.1f}% fewer per-query probes, "
              "not the cache-aware acquisition saving. The 250-probe original-order row is secondary. Predeclared repairs achieve "
              f"{cpu['authored_repair_upper_bound']['correct_reuse']}/60 and are an authored upper bound, not learned repair.", "",
              "## Stronger cross-query cache control", "",
              "The original accounting omitted reuse of a deterministic probe observation across different downstream queries. "
              "This separately frozen post-result control uses actual `.nmem` and matched JSON storage, fixed original query order, "
              "and fresh caches for each corpus, strategy and library. It acquires no new real-library or model calls: an acquisition "
              "means a requested previously uncached observation from the already executed raw grid. No budgets are retuned.", "",
              "Full validation first inspects all six cached bank entries and can reject from any cached mismatch. Otherwise it consumes "
              "ranked observations, acquires misses, and stops on failure. Nearest-one and random-four only inspect their selected probes. "
              "All cached methods preserve their corresponding original logical decisions; the fuller strategy's cached-failure shortcut "
              "can change the number of consumed observations. Cache keys bind exact probe input, procedure document and declared environment, "
              "while record epochs prevent restored values from reviving expired entries.", ""]
    shared_rows = []
    for corpus in ("main", "stress"):
        for strategy in ("nearest_1", "random_4", "full_nearest", "full_fixed"):
            item = cache["summary"][corpus][strategy]
            shared_rows.append([corpus + " / " + strategy, item["tasks"], item["new_probe_calls"],
                item["cache_lookup_calls"], item["cache_hits"], item["consumed_cache_hits"],
                item["correct_reuse"], item["unsafe_reuse"], item["unnecessary_abstention"]])
    lines += [table(["Corpus / policy", "Inputs", "Acquisitions", "Lookups", "Lookup hits", "Consumed hits", "Correct reuse", "Unsafe", "Unneeded abstain"], shared_rows), "",
              "Lookup hits include cached entries that full replay inspects but never consumes; they must not all be counted as avoided "
              "probe executions. Consumed hits plus acquisitions equal consumed probe observations. In stress, nearest-one uses "
              f"{stress_selected['new_probe_calls']} acquisitions and has {stress_selected['unsafe_reuse']} unsafe reuse; "
              f"full-nearest uses {stress_full['new_probe_calls']} with {stress_full['unsafe_reuse']} unsafe; random-four uses "
              f"{stress_random['new_probe_calls']} with {stress_random['unsafe_reuse']} unsafe but {stress_random['unnecessary_abstention']} "
              f"unnecessary abstentions rather than nearest-one's {stress_selected['unnecessary_abstention']}. "
              "This does not establish a general selective-method advantage. "
              "Acquisition counts omit already-paid grid construction and do not measure cache I/O, latency, or total execution cost. "
              "The control assumes deterministic, state-free tools under host-declared environment bindings; it is not valid unchanged for "
              "randomized, stateful, time-sensitive, or side-effecting tools.", "",
              "## Supplementary stress and lifecycle limits", "",
              "After observing the main result, deterministic perturbations produced 169 old-valid inputs across 25 existing procedures. "
              "The policy, budgets and old probe bank were unchanged. This is a supplementary stress test, not independent confirmation or new families.", ""]
    rows = []
    for label, key in (("Selective", "selective"), ("Original-order full replay", "full"), ("Tuned random", "random_tuned")):
        item = stress["summary"][key]
        rows.append([label, item["correct_reuse"], item["unsafe_reuse"], item["accepted_wrong"], item["unnecessary_abstention"], item["probe_calls"]])
    lines += [table(["Policy (169 inputs)", "Correct reuse", "Unsafe reuse", "Accepted wrong", "Unneeded abstain", "Probes"], rows), "",
              "The miss is Pydantic integer conversion: downstream `-40.5625` selects the nearby integral probe `-36.0`, "
              "which passes, but the fractional downstream input is rejected under Pydantic 2. This is a visible execution failure, "
              "not a silently accepted wrong output. Input distance does not establish semantic compatibility.", "",
              "The replay does not automatically retire a positive validation receipt after a downstream failure. "
              "The same miss could recur until the host updates evidence. Exact-repeat cache hits show retention, not corrective learning. "
              "Capture/record APIs can persist failed probes, but do not implement an autonomous feedback lifecycle. "
              "Validation artifacts share a retention budget with KV artifacts; no combined KV/validation speedup was measured.", "",
              "## Representation controls", "",
              "Matched JSON reproduces the main receipt decisions. Actual SEPM and LangGraph each match `.nmem` in "
              "540/540 payload-and-decision comparisons: 60 positive/negative receipts across nine retention/invalidation scenarios. "
              "SEPM uses its real persistent SOP store and native context-condition filtering; LangGraph uses its real store with the shared host filter. "
              "Applicability stamps are supplied externally. These checks execute no new probes or model calls. "
              "They establish a representation null, not new independent quality trials, autonomous applicability discovery, or a full-system benchmark. "
              "See [the integration scope](EXISTING_CONTROLS.md).", "",
              "## Phase A: model interface ablation", "",
              "This phase reuses the earlier study's **six independent input instances**, paired across six conditions, giving "
              "36 cases per policy and decoder arm. The split is named `heldout` in the frozen fixtures, but these are previously observed "
              "cases, not a fresh confirmatory test. There are three synthetic tool families and at most three tool actions per case. "
              "Policies are no memory (`none`), unchecked saved memory (`raw`), whole-note dependency filtering (`whole`), "
              "and component filtering (`components`).", "",
              "Within each task and memory policy, both decoder arms start from identical public inputs and use the same rules for "
              "standard JSON schemas, component markers, observations and action availability. Later observations and prompts can diverge "
              "because the model chooses different actions. "
              "Prompt-only decoding is ordinary greedy generation. Constrained decoding masks a finite token trie over canonical legal calls. "
              "It keeps all enumerated semantic choices, including wrong ones, but canonical serialization can change model choice. "
              "This is a bounded interface intervention, not a general arbitrary-string JSON-schema engine or semantic validator. "
              "Comparing with the older study additionally changes schema presentation and availability of `run`, so that cross-study comparison cannot isolate decoding.", "",
              "Both locally executed models record `mlx_lm.models.qwen3.Model`; this is not evidence across two independent architectures. "
              "Inference used local weights and MLX, with no paid API. Only exact initial messages within the same task and decoder mode "
              "share a trace. Policy aliases and equivalent storage backends are not independent repetitions.", ""]
    labels = {"qwen3-14b": "Qwen3-14B", "tacit-4b": "Tacit-4B"}
    for name in MODELS:
        model = data["models"][name]
        lines += ["### " + labels[name], "", f"Model reference: `{model['model_ref']}`. "
                  f"There are {model['unique_episodes']} unique executed episodes and {model['actual_model_calls']} actual generation calls. "
                  "The 288 policy-case assignments below include shared aliases; their call totals must not be summed as actual execution cost.", ""]
        rows = []
        for mode in MODES:
            for policy in POLICIES:
                m = model["modes"][mode][policy]
                rows.append([mode, policy, f"{m['correct']}/36", m["calls"], f"{m['mean_calls']:.2f}",
                             m["parse_errors"], m["interface_errors"], m["tool_contract_errors"],
                             m["precondition_errors"], m["accepted_wrong_runs"], m["accepted_wrong_abstentions"]])
        lines += [table(["Decoder", "Policy", "Correct", "Calls", "Calls/case", "Parse", "Interface", "Contract", "Precondition", "Wrong run", "Wrong abstain"], rows), ""]
        pairs = []
        for policy in POLICIES:
            pair = model["paired_decoders"][policy]
            pairs.append([policy, pair["benefit"], pair["harm"], pair["both_correct"], pair["both_wrong"], pair["call_delta"]])
        lines += ["Paired constrained versus prompt-only outcomes (36 paired cases, not 36 independent inputs):", "",
                  table(["Policy", "Only constrained correct", "Only prompt correct", "Both correct", "Both wrong", "Call delta"], pairs), ""]
        prompt, constrained = model["modes"]["prompt_only"], model["modes"]["constrained"]
        relevant = model["by_condition"]["relevant_fact_edit"]
        deleted = model["by_condition"]["deleted_dependency"]
        lines += [
            "Diagnostic interpretation: under constrained decoding, whole-note filtering scores "
            f"{constrained['whole']['correct']}/36, component filtering {constrained['components']['correct']}/36, "
            f"and no memory {constrained['none']['correct']}/36. Raw memory produces "
            f"{prompt['raw']['accepted_wrong_runs']} accepted wrong runs prompt-only and "
            f"{constrained['raw']['accepted_wrong_runs']} constrained; exposed-schema legality does not establish correct use of current facts. "
            f"Constrained component filtering records {constrained['components']['precondition_errors']} precondition violations "
            f"and {constrained['components']['accepted_wrong_runs']} accepted wrong runs.", "",
            "In the six paired relevant-fact-edit cases, component filtering scores "
            f"{relevant['prompt_only']['components']['correct']}→{relevant['constrained']['components']['correct']} "
            "from prompt-only to constrained; in the six deleted-dependency cases it scores "
            f"{deleted['prompt_only']['components']['correct']}→{deleted['constrained']['components']['correct']}. "
            "These slices diagnose different failure modes within the same reused inputs; they are not additional independent trials. "
            "Paired harms above must be retained even when the aggregate score rises.", "",
        ]
    lines += [
        "Error columns count tool actions: **parse** means failure to parse a JSON tool-call object (malformed JSON or a non-object top-level value); "
        "**interface** means rejection by the exposed schema and includes those parse failures, so the two columns must not be added; "
        "**contract** means arguments pass the remembered/exposed interface but do not match the current simulator contract; "
        "**precondition** includes abstaining before reading facts. Wrong-run and wrong-abstention columns count accepted terminal actions "
        "whose result is incorrect. A schema-valid call is not necessarily a correct call. Call delta is constrained minus prompt-only. "
        "Fewer calls can reflect earlier wrong terminal actions; call counts must be interpreted alongside correctness. "
        "Zero exposed-schema errors is an expected property of this finite constraint mechanism, not evidence of improved semantic reasoning. "
        "The three-action limit makes malformed calls, premature abstention and unnecessary inspections consequential. "
        "Condition-level numerators, token counts and paired policy differences are retained in [combined analysis](evidence/analysis.json). "
        "No confidence intervals or significance claims are made from six reused input instances.", "",
        "## Verification and reproducibility", "",
        f"Main CPU verification passes {cpu['verification_checks']:,} checks; stress verification passes {stress['verification_checks']:,}; "
        f"the shared probe-cache control passes {cache['verification_checks']:,} checks over {cache['rows_verified']} policy-query rows "
        f"and {cache['lifecycle_ledgers_verified']} lifecycle ledgers. The latter independently reconstructs cache keys, dependency epochs, "
        "reads, acquisitions and full receipt hashes. Its original temporary SQLite files were removed, so the audit checks recorded "
        "lifecycle scope/counts rather than reopening those historical files. "
        "For each model, the report builder reruns the stdlib schema/simulator/message replay and requires exact equality with the saved final verifier. "
        "A separate CPU tokenizer audit binds exact protocol, raw episode and environment hashes, checks prompt/output tokenization, and verifies "
        "constrained token paths. It loads no model framework and attempts no network connection. "
        "The combined analysis records all consumed evidence hashes and local tokenizer-file hashes.", "",
        "Historical CPU receipt code predates a strict malformed-observation fix. Original source bytes remain explicitly indexed by hash; "
        "all recorded observations contain the required result field, so the defect was not exercised here. "
        "Source resolution distinguishes current files from archived originals rather than silently replacing historical code. "
        "These checks verify recorded behavior and provenance; they do not rerun the local models or certify every transitive runtime dependency.", "",
        "After both final heldout verifications and the tokenizer audit exist, regenerate without inference:", "",
        "```sh", "python3.12 revalidation-study/build_results_report.py", "```", "",
        "Use `--root PATH` for the study directory and `--overwrite` for deliberate report regeneration. "
        "Missing, failed, partial, build-only, stale or source-mismatched evidence is rejected before either output is written.", "",
        "Verify the saved report and analysis without writing either file (for CI or review):", "",
        "```sh", "python3.12 revalidation-study/build_results_report.py --check", "```", "",
        "## Research interpretation", "",
        "Dependency invalidation, persistence, ordinary caching and the `.nmem` extension are not established novel mechanisms. "
        "The main contribution remains a transparent pilot of scoped validation risk and cost. The stress failure and shared-storage parity "
        "bound that claim. A next frozen study should compare boundary-aware selection with nearest-first, representative, trace-based "
        "and order-matched full replay with shared probe memoization on independently collected library families, "
        "charging preparation, cache work and downstream failures as well as probes. "
        "Savings that disappear under those controls, or added unsafe reuse, would disprove a stronger method claim. "
        "See [primary-source overlap](SOURCES.md) and the [CPU research assessment](RESEARCH_ASSESSMENT.md). "
        "These results imply no publication or acceptance guarantee.", "",
    ]
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=HERE)
    outputs = parser.add_mutually_exclusive_group()
    outputs.add_argument("--overwrite", action="store_true")
    outputs.add_argument("--check", action="store_true", help="Rerun all gates and require exact existing output equality; write nothing")
    args = parser.parse_args()
    root = args.root.resolve()
    report, analysis = root / "RESULTS.md", root / "evidence/analysis.json"
    try:
        if args.check:
            require(report.is_file() and analysis.is_file(), "Check mode requires both existing report outputs")
        elif not args.overwrite:
            require(not report.exists() and not analysis.exists(), "Outputs already exist; use --overwrite deliberately")
        result = gather(root)
        markdown = render(result)
        analysis_text = json.dumps(result, indent=2, sort_keys=True) + "\n"
        # All gates and rendering complete before writing either deliverable.
        if args.check:
            require(report.read_text() == markdown, "RESULTS.md differs from freshly verified rendering")
            require(analysis.read_text() == analysis_text, "evidence/analysis.json differs from freshly verified analysis")
        else:
            report.write_text(markdown)
            analysis.write_text(analysis_text)
    except (EvidenceError, KeyError, TypeError, OSError, ValueError) as exc:
        print("Report refused: " + str(exc), file=sys.stderr)
        raise SystemExit(2)
    print(json.dumps({"passed": True, "checked_without_writing": args.check, "report": str(report), "analysis": str(analysis),
                      "models": sorted(result["models"])}))


if __name__ == "__main__":
    main()
