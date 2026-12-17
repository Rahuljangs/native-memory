"""Independent CPU audit of the fixed length probe; no model imports or execution."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from decision_memory_benchmark.report import require, stats, validate_answer, validate_execution
from .fixtures import TARGETS, QUESTIONS
from .protocol import CONDITIONS, MODEL, REVISION, accuracy_plan, answer_signature, probability_metrics, timing_plan
from .run import digest, guard, write_json


def capture(raw, vocab):
    require(raw["full_probability_dtype"] == "float32-little-endian"
            and raw["full_probability_shape"] == [vocab]
            and isinstance(raw["full_probability_sha256"], str)
            and re.fullmatch(r"[0-9a-f]{64}", raw["full_probability_sha256"]) is not None,
            "Missing full vocabulary capture")


def uncaptured(raw):
    require(all(raw[k] is None for k in ("full_probability_dtype", "full_probability_shape", "full_probability_sha256")),
            "Unplanned full-probability capture")


def summarize(root):
    root = Path(root)
    protocol = guard(root)
    dataset, oracle, record = [json.loads((root / name).read_text())
                               for name in ("dataset.json", "oracle.json", "model_record.json")]
    prep, evaluated, timed = [json.loads((root / (name + ".json")).read_text())
                              for name in ("prepare", "evaluate", "timing")]
    require(protocol["schema"] == "decision-length-protocol-v1", "Wrong experiment")
    require(record["model"] == MODEL and record["revision"] == REVISION and prep["record"] == record,
            "Wrong frozen model")
    ident = prep["identity"]
    expected_files = sorted([{k: f[k] for k in ("name", "bytes", "sha256")} for f in record["files"]],
                            key=lambda f: f["name"])
    canonical = json.dumps(expected_files, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(ident["model_files"] == expected_files
            and ident["model_files_sha256"] == hashlib.sha256(canonical.encode()).hexdigest()
            and ident["backend_source_sha256"] == protocol["source_sha256"]["storage_bridge/mlx_backend.py"]
            and ident["dtype_policy"] == "native" and ident["parameter_dtypes"] == ["mlx.core.bfloat16"]
            and ident["prefill_chunk_size"] == 512 and ident["kv_quantization"] is None,
            "Model/runtime identity differs from frozen original weights")
    require(len({v["pid"] for v in (prep, evaluated, timed)}) == 3, "Phases need separate processes")
    for result, mode in ((prep, "prepare"), (evaluated, "evaluate"), (timed, "timing")):
        require(result["schema"] == "decision-memory-scaling-results-v1" and result["mode"] == mode
                and result["protocol_sha256"] == digest(root / "protocol.json")
                and result["source_sha256"] == protocol["source_sha256"]
                and result["dataset_sha256"] == protocol["frozen_files"]["dataset.json"]
                and result["identity"] == ident and result["record"] == record
                and result["disk_budget_per_store"] == 2 * 1024**3, "Phase lineage mismatch")
    for result in (evaluated, timed):
        require(result["prepare_pid"] == prep["pid"] and result["prepare_sha256"] == digest(root / "prepare.json")
                and result["process_reopen_verified"] is True, "Preparation lineage mismatch")
        integ = result["payload_integrity"]
        require(integ["unchanged"] is True and integ["before"] == integ["after"], "Snapshot changed")
    require(timed["evaluate_pid"] == evaluated["pid"] and timed["evaluate_sha256"] == digest(root / "evaluate.json"),
            "Timing lineage mismatch")
    specs = {m["id"]: m for m in dataset["memories"]}
    require(len(specs) == 3 and [m["target_prefix_tokens"] for m in dataset["memories"]] == list(TARGETS),
            "Wrong fixed length coverage")
    specs["empty/v1"] = {"state_text": "", "tenant_id": "empty", "version": "v1"}
    prepared = {m["memory_id"]: m for m in prep["memories"]}
    require(len(prep["memories"]) == 4 and set(prepared) == set(specs), "Prepared-state coverage changed")
    for mid, item in prepared.items():
        spec, info = specs[mid], item["inspect"]
        require(info["state_text"] == spec["state_text"] and info["inactive_tensor_bytes"] == 0,
                "Prepared content differs from frozen input")
        m = len(info["token_ids"])
        if mid != "empty/v1":
            require(m == spec["prefix_tokens"] and spec["target_prefix_tokens"] - 32 <= m <= spec["target_prefix_tokens"],
                    "Prepared token length differs")
        require(sum(info["operation_lengths"]) == m and all(type(n) is int and 0 < n <= 512 for n in info["operation_lengths"]),
                "Invalid prefill schedule")
        manifest = info["manifest"]
        require(manifest["tenant_id"] == spec["tenant_id"] and manifest["version"] == spec["version"]
                and manifest["base_identity"] == ident, "State identity differs")
        require(manifest["execution_policy"]["sources"] == {
            n: protocol["source_sha256"]["decision_memory/" + n] for n in ("core.py", "prompt.py", "readout.py")}
                and manifest["readout_identity"]["source_sha256"] == protocol["source_sha256"]["decision_memory/readout.py"],
                "Reader source identity differs")
        provenance = manifest["prompt_identity"]
        require(provenance["prompt_source_model"] == MODEL and provenance["prompt_source_revision"] == REVISION
                and provenance["upstream_prompt_sha256"] == protocol["source_sha256"]["decision_models/reference/tacit_decision.py"],
                "Prompt provenance differs")
        receipt = item["receipt"]
        require(receipt["compiled"] is True and receipt["snapshot_id"] == info["snapshot_id"]
                and receipt["memory_tokens"] == m and receipt["operation_lengths"] == info["operation_lengths"],
                "Compilation receipt differs")
        require(len(item["payloads"]) == 1, "Expected one immutable native state")
        for relative, value in item["payloads"].items():
            require(not Path(relative).is_absolute() and ".." not in Path(relative).parts, "Unsafe payload path")
            path = root / relative
            require(path.stat().st_size == value["bytes"] and digest(path) == value["sha256"], "Payload hash changed")
        for result in (evaluated, timed):
            require(result["payload_integrity"]["before"][mid] == item["payloads"], "Payload lineage differs")
            require(all(result["inspect"][mid][k] == info[k] for k in
                        ("snapshot_id", "state_text", "token_ids", "operation_lengths", "manifest")), "Reopened state differs")
    checks = {c["kind"]: c for c in evaluated["protections"]}
    require(set(checks) == {"tenant", "version", "tamper"}, "Protection probes missing")
    for kind, check in checks.items():
        require(check["rejected"] is True and check["exception"]["type"] == (
            "DecisionStateUnavailable" if kind == "tamper" else "DecisionIdentityMismatch"), "Wrong protection error")
    cases = {c["id"]: c for c in dataset["cases"]}
    require(len(dataset["cases"]) == len(cases) == 12 and set(cases) == set(oracle["cases"])
            and dataset["rotations"] == [[0, 1, 2, 3]], "Case coverage changed")
    for target in TARGETS:
        subset = [c for c in cases.values() if c["target_prefix_tokens"] == target]
        require(len(subset) == 4, "Wrong questions per length")
        for case, (category, question, expected, support) in zip(subset, QUESTIONS):
            require(case["category"] == category and case["question"] == question
                    and oracle["cases"][case["id"]] == {"expected_index": expected, "expected_support_ids": support},
                    "Semantic question or target changed with length")
    plan = accuracy_plan(dataset)
    require(protocol["accuracy_plan"] == plan and len(evaluated["rows"]) == len(plan), "Accuracy plan mismatch")
    scored = {target: {c: [] for c in CONDITIONS} for target in TARGETS}
    reference, parity_details = {}, []
    for row, step in zip(evaluated["rows"], plan):
        require(all(row[k] == v for k, v in step.items()) and list(row["answers"]) == step["order"], "Actual accuracy order differs")
        case = cases[row["case_id"]]
        for condition, value in row["answers"].items():
            raw = value["answer"]
            p = validate_answer(raw, case, [0, 1, 2, 3], condition, evaluated["inspect"])
            selected_mid = "empty/v1" if condition == "no_memory" else case["memory_id"]
            validate_execution(value, evaluated["inspect"][selected_mid])
            require(value["memory_metrics"] is None, "Accuracy allocation is not timing evidence")
            audit = row["prompt_audits"][condition]
            require(audit["compiled_prefix_equals_native_prompt_prefix"] is True
                    and audit["native_prompt_tokens"] == raw["state_offset"]
                    and re.fullmatch(r"[0-9a-f]{64}", audit["native_prompt_tokens_sha256"]) is not None,
                    "Native prompt parity failed")
            if condition == "no_memory":
                uncaptured(raw)
            else:
                capture(raw, record["config"]["vocab_size"])
            scored[case["target_prefix_tokens"]][condition].append({"case_id": case["id"], "probabilities": p,
                "predicted_index": raw["index"], "expected_index": oracle["cases"][case["id"]]["expected_index"]})
        parity = row["parity"]
        replay = parity["fresh_replay"]
        validate_answer(replay["answer"], case, [0, 1, 2, 3], "fresh_replay", evaluated["inspect"])
        validate_execution(replay, evaluated["inspect"][case["memory_id"]])
        capture(replay["answer"], record["config"]["vocab_size"])
        disk, full = [row["answers"][c]["answer"] for c in ("disk_correct", "fresh_full")]
        require(all(disk[k] == replay["answer"][k] for k in ("full_probability_sha256", "label_logits", "probabilities", "label_mass"))
                and parity["disk_replay_full_vocabulary_equal"] is True and parity["replay_max_abs_logprob_difference"] == 0,
                "Same-schedule replay parity failed")
        equal = disk["full_probability_sha256"] == full["full_probability_sha256"]
        difference = parity["full_once_max_abs_logprob_difference"]
        require(parity["full_once_equal"] == equal and math.isfinite(difference) and difference >= 0
                and (difference == 0) == equal, "All-at-once numerical comparison differs")
        parity_details.append({"case_id": case["id"], "full_once_equal": equal, "max_abs_logprob_difference": difference})
        reference[case["id"]] = row
    tplan = timing_plan(dataset)
    require(protocol["timing_plan"] == tplan and len(timed["rows"]) == 36, "Timing plan incomplete")
    require(len(timed["warmups"]) == 9 and {(w["memory_id"], w["condition"]) for w in timed["warmups"]}
            == {(mid, c) for mid in specs if mid != "empty/v1" for c in CONDITIONS}, "Warmup coverage differs")
    for w in timed["warmups"]:
        require(w["memory_metrics"] is None and w["execution_audit"] is None, "Warmup is instrumented")
        uncaptured(w["answer"])
    samples = {t: {c: [] for c in CONDITIONS} for t in TARGETS}
    peaks = {t: {c: [] for c in CONDITIONS} for t in TARGETS}
    increments = {t: {c: [] for c in CONDITIONS} for t in TARGETS}
    per_case = {cid: {c: [] for c in CONDITIONS} for cid in cases}
    for row, step in zip(timed["rows"], tplan):
        require(all(row[k] == v for k, v in step.items()) and list(row["answers"]) == step["order"], "Timing order differs")
        case = cases[row["case_id"]]; target = case["target_prefix_tokens"]
        for condition, value in row["answers"].items():
            raw = value["answer"]
            validate_answer(raw, case, [0, 1, 2, 3], condition, timed["inspect"])
            require(value["execution_audit"] is None, "Timing contains wrappers")
            uncaptured(raw)
            require(value["matches_evaluation"] is True and answer_signature(raw) == answer_signature(
                reference[case["id"]]["answers"][condition]["answer"]), "Timed output differs from captured accuracy")
            m = value["memory_metrics"]
            require(m["reset_peak"] is True and m["peak_bytes"] >= max(m["active_before_bytes"], m["active_after_bytes"])
                    and all(type(m[k]) is int and m[k] >= 0 for k in ("peak_bytes", "active_before_bytes", "active_after_bytes")),
                    "Invalid allocation evidence")
            samples[target][condition].append(value["seconds_api"])
            peaks[target][condition].append(m["peak_bytes"])
            increments[target][condition].append(m["peak_bytes"] - m["active_before_bytes"])
            per_case[case["id"]][condition].append(value["seconds_api"])
    lengths = {}
    for target in TARGETS:
        mid = f"length_{target}/v1"; item = prepared[mid]
        times = {c: stats(v) for c, v in samples[target].items()}
        saving = times["fresh_full"]["mean"] - times["disk_correct"]["mean"]
        compile_cost = item["compile_and_save_seconds"] + item["construction_seconds"]
        require(math.isfinite(compile_cost) and compile_cost >= 0, "Invalid compilation time")
        pairs = []
        for cid, vals in per_case.items():
            if cases[cid]["target_prefix_tokens"] == target:
                f, d = statistics.fmean(vals["fresh_full"]), statistics.fmean(vals["disk_correct"])
                pairs.append({"case_id": cid, "fresh_mean_seconds": f, "disk_mean_seconds": d,
                              "disk_minus_fresh_seconds": d - f, "disk_faster": d < f})
        lengths[str(target)] = {
            "actual_memory_tokens": specs[mid]["prefix_tokens"], "distractor_records": specs[mid]["distractor_records"],
            "accuracy": {c: probability_metrics(rows) for c, rows in scored[target].items()},
            "cases": scored[target], "timing_seconds": times,
            "fresh_over_disk_total_time_ratio": sum(samples[target]["fresh_full"]) / sum(samples[target]["disk_correct"]),
            "disk_minus_no_memory_mean_seconds": times["disk_correct"]["mean"] - times["no_memory"]["mean"],
            "mlx_peak_bytes": {c: stats(v) for c, v in peaks[target].items()},
            "mlx_incremental_peak_bytes": {c: stats(v) for c, v in increments[target].items()},
            "compile_and_save_seconds": item["compile_and_save_seconds"],
            "construction_plus_compile_seconds": compile_cost,
            "compile_peak_mlx_bytes": item["compile_peak_mlx_bytes"],
            "payload_bytes": sum(p["bytes"] for p in item["payloads"].values()),
            "estimated_break_even_queries": math.floor(compile_cost / saving) + 1 if saving > 0 else None,
            "paired_case_means": pairs, "disk_faster_case_means": sum(p["disk_faster"] for p in pairs),
        }
    return {"schema": "decision-memory-scaling-summary-v1", "audit_passed": True,
            "raw_sha256": {name: digest(root / name) for name in ("dataset.json", "protocol.json", "prepare.json", "evaluate.json", "timing.json")},
            "counts": {"semantic_questions": 4, "length_conditions": 3, "accuracy_calls": 36,
                       "exact_same_schedule_replay_cases": 12, "timing_calls": 108, "immutable_snapshots": 4},
            "by_length": lengths, "all_at_once_numerical_comparison": parity_details,
            "limits": ["Prespecified synthetic length stress probe; four correlated repeated questions, not a public capability benchmark.",
                       "Unrelated distractors test longer native context, not adversarial near-duplicate routing rules or unlimited memory.",
                       "Same-schedule replay parity preserves execution, not semantic correctness or equality across different forward shapes.",
                       "Warm filesystem and resident model; per-query API includes cleanup and restore, but fresh controls reuse prefix token IDs.",
                       "MLX active allocations are not OS RAM. Restored KV is live memory; idle tensor retention is zero.",
                       "Disk minus no-memory latency changes attended context and includes useful memory work; it is not isolated retrieval overhead.",
                       "Break-even estimates use this query mix and measured mean times, excluding model startup; no confidence interval or universal speed claim.",
                       "Restricted label probabilities and tiny-sample proper scores are not calibrated confidence."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root.resolve(strict=True))
    write_json(args.root / "summary.json", result)
    print(json.dumps({"audit_passed": True, "lengths": {k: {"accuracy": v["accuracy"], "timing_seconds": v["timing_seconds"]}
                                                       for k, v in result["by_length"].items()}}))


if __name__ == "__main__":
    main()
