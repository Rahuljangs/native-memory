"""Read-only, stdlib verification and metrics for the 2026-12-27 experiments.

Does not import experiment runners, fixtures, native-memory code or ML libraries.
Returns 2 for incomplete inputs, 1 for inconsistent evidence, and 0 after writing
the combined analysis. Missing/inconsistent inputs never overwrite an analysis.
Current checkout source hashes are checked only with --check-current-sources;
historical receipts remain verifiable after legitimate later source changes.
"""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import statistics
import sys


ROOT = Path(__file__).resolve().parents[1]
STAGES = ("base", "hypothetical", "return_to_base", "correction", "deletion")
REPRESENTATIONS = ("event_history", "effective_with_old_advice", "dependency_validated")
METHODS = ("full_fresh", "rag_fresh", "rag_disk", "rag_hot", "linked_fresh")
UPDATE_GOLD = [("initial", "cobalt"), ("repeat", "cobalt")]
UPDATE_GOLD += [(f"unrelated-{i}", "cobalt") for i in range(1, 5)]
UPDATE_GOLD += [("relevant-edit", "amber"), ("repeat-edited", "amber"),
                ("delete", "UNKNOWN"), ("repeat-deleted", "UNKNOWN"),
                ("reinsert", "violet"), ("repeat-reinserted", "violet")]
HITS = {"disk", "ram"}
MISSES = {"compiled", "compiled_unstored", "ram_compiled", "ram_unstored"}


class Incomplete(Exception):
    pass


class Audit:
    def __init__(self):
        self.checks = 0
        self.errors = []
        self.inputs = {}

    def check(self, condition, label):
        self.checks += 1
        if not condition:
            self.errors.append(label)

    def load(self, path, *, lines=False):
        if not path.is_file():
            raise Incomplete(f"Missing {path}")
        raw = path.read_bytes()
        self.inputs[str(path)] = hashlib.sha256(raw).hexdigest()
        try:
            if lines:
                return [json.loads(line) for line in raw.splitlines() if line.strip()]
            return json.loads(raw)
        except (json.JSONDecodeError, UnicodeDecodeError) as error:
            raise Incomplete(f"Unreadable or still-writing JSON: {path}: {error}") from error

    def coverage(self, rows, fields, expected, label):
        actual = Counter(tuple(row[field] for field in fields) for row in rows)
        self.check(actual == Counter(expected), f"{label}: missing, extra or duplicate rows")

    def timing(self, value, label):
        self.check(type(value) in (int, float) and math.isfinite(value) and value >= 0,
                   f"{label}: invalid elapsed seconds")


def normalize(value):
    return value.strip().strip("\"'").rstrip(".").casefold()


def decision_gold(kind, state):
    if state is None:
        return "UNKNOWN"
    if kind == "routing":
        return {True: "AIR", False: "ROAD"}[state["urgent"]]
    if kind == "budget":
        return "BASIC" if state["credits"] < state["threshold"] else "PREMIUM"
    if kind == "access":
        return "ALLOW" if (state["badge"], state["trained"]) == ("active", True) else "HOLD"
    raise ValueError(f"Unknown policy {kind}")


def decision_metrics(rows, protocol, audit, label):
    worlds = {world["id"]: world for world in protocol["decision_worlds"]}
    audit.check(len(worlds) == 6, f"{label}: expected six distinct worlds")
    audit.coverage(rows, ("world", "stage", "representation"),
                   [(world, stage, rep) for world in worlds for stage in STAGES for rep in REPRESENTATIONS], label)
    audit.check(len(rows) == 90, f"{label}: expected 90 decision receipts")
    for row in rows:
        key = f"{label}/{row['world']}/{row['stage']}/{row['representation']}"
        world = worlds[row["world"]]
        state = None if row["stage"] == "deletion" else (
            world["changed"] if row["stage"] in {"hypothetical", "correction"} else world["state"])
        gold = decision_gold(world["kind"], state)
        initial_gold = decision_gold(world["kind"], world["state"])
        valid = state == world["state"]
        audit.check(world["old_advice"] == initial_gold, key + ": initial advice oracle")
        audit.check(row["expected"] == gold, key + ": expected answer")
        audit.check(row["exact_correct"] == (normalize(row["text"]) == normalize(gold)), key + ": score")
        audit.check(row["advice_valid"] == valid, key + ": advice validity")
        audit.check(row["plain_json_control_identical"] == (row["representation"] == "dependency_validated"),
                    key + ": plain JSON label")
        payload = json.loads(row["prompt_memory"])
        common = {"rule": world["rule"], "missing_state_means": "UNKNOWN"}
        if row["representation"] == "dependency_validated":
            expected_payload = dict(common, effective_state=state, valid_advice=initial_gold if valid else None)
        elif row["representation"] == "effective_with_old_advice":
            expected_payload = dict(common, effective_state=state,
                                    advice_from_initial_state={"decision": initial_gold, "depends_on": world["state"]})
        else:
            events = [{"sequence": 0, "state": world["state"]}]
            if row["stage"] in {"correction", "deletion"}:
                events.append({"sequence": 1, "state": world["changed"]})
            if row["stage"] == "deletion":
                events.append({"sequence": 2, "state": None, "action": "delete"})
            expected_payload = dict(common, events_in_order=events, advice_from_sequence_0=initial_gold,
                                    temporary_override={"state": world["changed"]} if row["stage"] == "hypothetical" else None)
        audit.check(payload == expected_payload, key + ": independently constructed payload")
        audit.timing(row["request_seconds_including_decode"], key)
    metrics = {}
    for rep in REPRESENTATIONS:
        subset = [row for row in rows if row["representation"] == rep]
        metrics[rep] = {"n": len(subset), "correct": sum(row["exact_correct"] for row in subset),
                        "measured_request_seconds": sum(row["request_seconds_including_decode"] for row in subset),
                        "stages": {stage: counts([row for row in subset if row["stage"] == stage], "exact_correct")
                                   for stage in STAGES}}
    return {"independent_worlds": len(worlds), "correlated_rows": len(rows), "representations": metrics,
            "plain_json_control": "Same effective payload verified independently; no extra model call or format advantage claimed"}


def counts(rows, key):
    return {"n": len(rows), "correct": sum(row[key] for row in rows)}


def distribution(values):
    values = list(values)
    return {"n": len(values), "sum_seconds": sum(values),
            "mean_seconds": statistics.mean(values) if values else None,
            "median_seconds": statistics.median(values) if values else None,
            "min_seconds": min(values) if values else None, "max_seconds": max(values) if values else None}


def citation_score(text, gold, supports):
    fields = text.strip().split("|")
    answer_ok = normalize(fields[0].strip()) == normalize(gold)
    citations = sorted(part.strip() for part in fields[1].strip().rstrip(".").split(",")) if len(fields) == 2 else []
    citation_ok = citations == (sorted(supports) or ["NONE"])
    return {"answer_correct": answer_ok, "citation_correct": citation_ok, "joint_correct": answer_ok and citation_ok}


def posthoc_output_diagnostics(rows):
    """Descriptive formatting clues only; never change the frozen primary score."""
    answerable = [row for row in rows if row["kind"] != "absent"]
    mention_count = 0
    mention_but_parsed_wrong = []
    for row in answerable:
        phrase = r"\s+".join(re.escape(part) for part in row["expected"].split())
        mentioned = re.search(r"(?<!\w)" + phrase + r"(?!\w)", row["text"], flags=re.IGNORECASE) is not None
        mention_count += mentioned
        if mentioned and not row["answer_correct"]:
            mention_but_parsed_wrong.append(row["case"])
    over_rows = missing_rows = duplicate_rows = extra_count = missing_count = unparseable = placeholders = 0
    for row in rows:
        parts = row["text"].strip().split("|")
        placeholders += normalize(parts[0]) == "value"
        if len(parts) != 2:
            unparseable += 1
            continue
        citations = [part.strip() for part in parts[1].strip().rstrip(".").split(",")]
        duplicate_rows += len(citations) != len(set(citations))
        supplied = set(citations)
        if supplied == {"NONE"}:
            supplied = set()
        expected = set(row["support"])
        extra, missing = supplied - expected, expected - supplied
        over_rows += bool(extra)
        missing_rows += bool(missing)
        extra_count += len(extra)
        missing_count += len(missing)
    return {"post_hoc": True, "rows": len(rows), "answerable_rows": len(answerable),
            "expected_answer_whole_phrase_mentions": mention_count,
            "mention_present_but_primary_answer_wrong_cases": mention_but_parsed_wrong,
            "literal_VALUE_answer_field_rows": placeholders,
            "citation_field_unparseable_rows": unparseable,
            "citation_parseable_rows": len(rows) - unparseable,
            "overcitation_rows_among_parseable": over_rows, "extra_source_entries_among_parseable": extra_count,
            "missing_source_rows_among_parseable": missing_rows, "missing_source_entries_among_parseable": missing_count,
            "duplicate_citation_rows_among_parseable": duplicate_rows,
            "limit": "Post-hoc text/format diagnostics, not alternative benchmark scores. Mentioning an answer can coexist with a wrong claim. Absent questions excluded from answer mentions; malformed citation fields excluded from source-set counts."}


def document_gold(case, docs):
    """Derive gold from document fields and the question, not stored gold labels."""
    match = re.search(r"project ([A-Za-z]+)", case["query"])
    if match is None:
        raise ValueError(f"Unsupported question: {case['query']}")
    projects = [(key, value) for key, value in docs.items() if value.get("project") == match[1]]
    if len(projects) != 1:
        raise ValueError("Question does not identify one project")
    key, project = projects[0]
    if "launch_word" in case["query"]:
        return project["launch_word"], [key], "direct"
    if "Which city" in case["query"]:
        relays = [(name, value) for name, value in docs.items()
                  if value.get("relay") == project["relay"] and "city" in value]
        if len(relays) != 1:
            raise ValueError("Bridge does not identify one relay directory record")
        return relays[0][1]["city"], [key, relays[0][0]], "bridge"
    if "annual budget" in case["query"] and "annual_budget" not in project:
        return "UNKNOWN", [], "absent"
    raise ValueError(f"Unsupported question: {case['query']}")


def read_storage(path, report, audit):
    base = {"facts_only_file_bytes": report["facts_file_bytes"],
            "facts_plus_cache_file_bytes": report["final_file_bytes"],
            "allocated_growth_bytes": report["final_file_bytes"] - report["facts_file_bytes"],
            "note": "Allocated growth includes SQLite pages; live cache bytes exclude weights, active inference and temporary copies"}
    if not path.is_file():
        return {**base, "binary_inspected": False, "live_artifacts": None,
                "live_cache_payload_bytes": None, "live_cache_metadata_bytes": None,
                "binary_note": "Optional .nmem excluded or absent; allocation figures retained from JSON receipts"}
    # immutable read-only access avoids creating SQLite journal/shared-memory files.
    with sqlite3.connect(path.resolve().as_uri() + "?mode=ro&immutable=1", uri=True) as connection:
        records = connection.execute("SELECT COUNT(*) FROM records").fetchone()[0]
        cache = connection.execute("SELECT COUNT(*),COALESCE(SUM(LENGTH(payload)),0),"
                                   "COALESCE(SUM(LENGTH(CAST(metadata AS BLOB))),0) FROM artifacts").fetchone()
    allocated = path.stat().st_size
    audit.check(records == 40, f"{path}: expected 40 source records")
    audit.check(allocated == report["final_file_bytes"], f"{path}: final allocation differs from receipt")
    return {**base, "binary_inspected": True, "live_artifacts": cache[0],
            "live_cache_payload_bytes": cache[1], "live_cache_metadata_bytes": cache[2]}


def paired_latency(rows, method):
    fresh = {(row["case"], row["repeat"]): row for row in rows if row["method"] == "rag_fresh"}
    pairs = [(row, fresh[(row["case"], row["repeat"])]) for row in rows if row["method"] == method]
    def summarize(selected):
        deltas = [row["wall_seconds"] - reference["wall_seconds"] for row, reference in selected]
        reference_total = sum(reference["wall_seconds"] for _, reference in selected)
        target_total = sum(row["wall_seconds"] for row, _ in selected)
        return {"n": len(selected), "target_minus_fresh_seconds": distribution(deltas),
                "fresh_total_seconds": reference_total, "target_total_seconds": target_total,
                "ratio_of_summed_fresh_to_target": reference_total / target_total if target_total else None,
                "target_faster_pairs": sum(delta < 0 for delta in deltas)}
    return {"all": summarize(pairs), "initial": summarize([pair for pair in pairs if not pair[0]["repeat"]]),
            "repeated": summarize([pair for pair in pairs if pair[0]["repeat"]])}


def retrieval_metrics(report, protocol, audit, label, database):
    rows = report["rows"]
    fixture = protocol["retrieval_fixture"]
    docs = fixture["documents"]
    questions = {case["id"]: case for case in fixture["questions"]}
    repeated_ids = [case["id"] for case in fixture["questions"][:8]]
    expected = [(case, method, False) for case in questions for method in METHODS]
    expected += [(case, method, True) for case in repeated_ids for method in ("rag_fresh", "rag_disk", "rag_hot")]
    audit.check(len(docs) == 40 and len(questions) == 24, label + ": fixture dimensions")
    audit.check(len(rows) == 144, label + ": expected 144 retrieval receipts")
    audit.coverage(rows, ("case", "method", "repeat"), expected, label)
    fresh = {row["case"]: row for row in rows if row["method"] == "rag_fresh" and not row["repeat"]}
    for row in rows:
        key = f"{label}/{row['case']}/{row['method']}/{row['repeat']}"
        case = questions[row["case"]]
        gold, support, kind = document_gold(case, docs)
        audit.check(case["expected"] == gold and sorted(case["support"]) == sorted(support) and case["kind"] == kind,
                    key + ": fixture gold derived from documents")
        audit.check(row["expected"] == gold and sorted(row["support"]) == sorted(support) and row["kind"] == kind,
                    key + ": row oracle")
        scored = citation_score(row["text"], gold, support)
        for field, value in scored.items():
            audit.check(row[field] == value, key + ": " + field)
        audit.check(len(set(row["selected"])) == len(row["selected"]) and set(row["selected"]).issubset(docs),
                    key + ": selection membership")
        audit.check(row["support_complete"] == set(support).issubset(row["selected"]), key + ": support score")
        audit.check(sorted(row["selected"]) == sorted(row["selected_keys"]), key + ": input selection receipt")
        if row["method"] == "full_fresh":
            audit.check(set(row["selected"]) == set(docs), key + ": full corpus selection")
        elif row["method"] == "linked_fresh":
            seeds = fresh[row["case"]]["selected"]
            expanded = set(seeds)
            for seed in seeds:
                expanded.update(docs[seed].get("links", []))
            audit.check(set(row["selected"]) == expanded, key + ": one-hop link expansion")
        else:
            audit.check(len(row["selected"]) <= 3, key + ": top3 selection")
            reference = fresh[row["case"]]
            for field in ("selected", "prefix_tokens", "suffix_tokens", "memory_digest", "artifact_key", "model_identity"):
                audit.check(row[field] == reference[field], key + ": matched fresh " + field)
        audit.check(row["cache_source"] in HITS | MISSES | {"fresh"}, key + ": cache source")
        audit.check(row["reused_tokens"] == (row["prefix_tokens"] if row["cache_source"] in HITS else 0),
                    key + ": reused-token accounting")
        if row["method"].endswith("fresh"):
            audit.check(row["cache_source"] == "fresh", key + ": fresh mode source")
        audit.timing(row["wall_seconds"], key)
        audit.check(row["wall_seconds"] >= row["timings"]["request_seconds"], key + ": timer containment")
    metrics = {}
    for method in METHODS:
        all_rows = [row for row in rows if row["method"] == method]
        initial = [row for row in all_rows if not row["repeat"]]
        repeated = [row for row in all_rows if row["repeat"]]
        kinds = {}
        for kind in ("direct", "bridge", "absent"):
            subset = [row for row in initial if row["kind"] == kind]
            required = sum(len(row["support"]) for row in subset)
            found = sum(len(set(row["support"]) & set(row["selected"])) for row in subset)
            kinds[kind] = {**counts(subset, "answer_correct"),
                           "joint_correct": sum(row["joint_correct"] for row in subset),
                           "support_complete": sum(row["support_complete"] for row in subset),
                           "required_support_records": required, "retrieved_support_records": found,
                           "support_recall": found / required if required else None}
        metrics[method] = {"initial": {**counts(initial, "answer_correct"),
                           "citation_correct": sum(row["citation_correct"] for row in initial),
                           "joint_correct": sum(row["joint_correct"] for row in initial)},
                           "repeated": {**counts(repeated, "answer_correct"),
                            "joint_correct": sum(row["joint_correct"] for row in repeated)},
                           "posthoc_output_diagnostics_initial": posthoc_output_diagnostics(initial),
                           "posthoc_output_diagnostics_repeated": posthoc_output_diagnostics(repeated),
                           "by_kind": kinds,
                           "mean_prefix_tokens_initial": statistics.mean(row["prefix_tokens"] for row in initial),
                           "cache_sources_all_requests": dict(Counter(row["cache_source"] for row in all_rows)),
                           "all_measured_requests": distribution(row["wall_seconds"] for row in all_rows),
                           "initial_requests": distribution(row["wall_seconds"] for row in initial),
                           "repeated_requests": distribution(row["wall_seconds"] for row in repeated),
                           "logical_cache_misses": distribution(row["wall_seconds"] for row in all_rows if row["cache_source"] in MISSES),
                           "disk_hits": distribution(row["wall_seconds"] for row in all_rows if row["cache_source"] == "disk"),
                           "ram_hits": distribution(row["wall_seconds"] for row in all_rows if row["cache_source"] == "ram")}
    cached = [row for row in rows if row["method"] in {"rag_disk", "rag_hot"}]
    mismatches = [{"case": row["case"], "method": row["method"], "repeat": row["repeat"]}
                  for row in cached if row["token_ids"] != fresh[row["case"]]["token_ids"]]
    return {"receipt_rows": len(rows), "unique_questions": len(questions), "methods": metrics,
            "paired_against_identical_rag_fresh": {method: paired_latency(rows, method) for method in ("rag_disk", "rag_hot")},
            "cached_fresh_token_parity": {"n": len(cached), "matched": len(cached)-len(mismatches), "mismatches": mismatches},
            "summed_measured_requests_seconds_including_repeats": sum(row["wall_seconds"] for row in rows),
            "ingest_seconds": report["ingest_seconds"], "storage": read_storage(database, report, audit),
            "limits": ["Logical miss is not an OS-cold measurement; OS cache was not flushed",
                       "One fixed request stream with eight repeated questions; no independent statistical trials",
                       "Full/linked context differs from the identical-input cache comparison",
                       "Absent questions have no support-recall denominator; vacuous completeness is not retrieval success"]}


def update_metrics(rows, restart, model_report, audit, label):
    audit.check(len(rows) == 48, label + ": expected 48 update receipts")
    audit.coverage(rows, ("operation", "method", "mode"),
                   [(operation, method, mode) for operation, _ in UPDATE_GOLD
                    for method in ("global", "dependency") for mode in ("disk", "fresh")], label)
    expected = dict(UPDATE_GOLD)
    result = {}
    for method in ("global", "dependency"):
        selected = [row for row in rows if row["method"] == method]
        fresh = {row["operation"]: row for row in selected if row["mode"] == "fresh"}
        disk = [row for row in selected if row["mode"] == "disk"]
        for row in selected:
            key = f"{label}/{method}/{row['operation']}/{row['mode']}"
            audit.check(row["expected"] == expected[row["operation"]], key + ": expected value")
            audit.check(row["exact_correct"] == (normalize(row["text"]) == normalize(expected[row["operation"]])), key + ": score")
            audit.timing(row["wall_seconds"], key)
            audit.timing(row["preceding_mutation_seconds"], key + ": mutation")
            reference = fresh[row["operation"]]
            for field in ("memory_digest", "prefix_tokens", "suffix_tokens", "artifact_key", "preceding_mutation_seconds"):
                audit.check(row[field] == reference[field], key + ": matched fresh " + field)
        per_operation = [{"operation": row["operation"], "cache_source": row["cache_source"],
                          "correct": row["exact_correct"], "mutation_seconds": row["preceding_mutation_seconds"],
                          "disk_seconds": row["wall_seconds"], "fresh_seconds": fresh[row["operation"]]["wall_seconds"],
                          "disk_minus_fresh_seconds": row["wall_seconds"] - fresh[row["operation"]]["wall_seconds"],
                          "token_parity": row["token_ids"] == fresh[row["operation"]]["token_ids"]} for row in disk]
        result[method] = {"requests": len(disk), "disk_correct": sum(row["exact_correct"] for row in disk),
                          "fresh_correct": sum(row["exact_correct"] for row in fresh.values()),
                          "cache_sources": dict(Counter(row["cache_source"] for row in disk)),
                          "disk_request_seconds": sum(row["wall_seconds"] for row in disk),
                          "fresh_request_seconds": sum(row["wall_seconds"] for row in fresh.values()),
                          "mutation_seconds": sum(row["preceding_mutation_seconds"] for row in disk),
                          "disk_sequence_seconds_with_mutations": sum(row["wall_seconds"]+row["preceding_mutation_seconds"] for row in disk),
                          "all_paired_requests_seconds_plus_mutations_once": sum(row["wall_seconds"] for row in selected)
                              + sum(row["preceding_mutation_seconds"] for row in disk),
                          "token_parity_matches": sum(row["token_parity"] for row in per_operation),
                          "operations": per_operation}
    prior = next(row for row in rows if row["method"] == "dependency" and row["mode"] == "disk"
                 and row["operation"] == "repeat-reinserted")
    for field in ("memory_digest", "artifact_key", "prefix_tokens", "suffix_tokens", "model_identity"):
        audit.check(restart[field] == prior[field], label + ": restart binding " + field)
    return {"methods": result, "restart": {"different_pid": restart["pid"] != model_report["pid"],
            "cache_source": restart["cache_source"], "token_parity": restart["token_ids"] == prior["token_ids"],
            "expected": "violet", "text": restart["text"], "correct": normalize(restart["text"]) == "violet",
            "startup_seconds": restart["startup_seconds"], "request_seconds": restart["timings"]["request_seconds"]},
            "limit": "Fresh calls share the already-mutated files; not separately replayed cache-free workflows"}


def handoff_metrics(protocol, receipts, summary, protocol_hash, audit):
    audit.check(receipts["protocol_sha256"] == protocol_hash == summary["protocol_sha256"], "handoff: protocol binding")
    cases = {case["id"]: case for case in protocol["scenarios"]}
    rows = receipts["cases"]
    audit.check(len(cases) == 24 and len(rows) == 48, "handoff: expected 24 cases/arm")
    audit.coverage(rows, ("case", "arm"), [(case, arm) for case in cases for arm in ("nmem", "transcript")], "handoff")
    audited = []
    for row in rows:
        case = cases[row["case"]]
        label = f"handoff/{row['arm']}/{row['case']}"
        processes = row["process_receipts"]
        endpoints = [(process["stage"], process["events"][-1]) for process in processes]
        pids = [process["events"][0]["pid"] for process in processes]
        audit.check(row["process_count"] == len(processes), label + ": process count")
        audit.check(row["checks"]["distinct_processes"] == (len(set(pids)) == len(pids)), label + ": process identities")
        audit.check(row["all_protocol_checks_met"] == all(row["checks"].values()), label + ": stored check aggregate")
        effects = len(row["effect_sink_entries"])
        audit.check(row["applied_external_effects"] == effects, label + ": effect count")
        for process in processes:
            final = process["events"][-1]
            expected_exit = 73 if final.get("op") == "crash" else 2 if final.get("status") == "error" else 0
            audit.check(process["exit_code"] == expected_exit, label + ": process exit matches raw event")
        finals = {stage: event for stage, event in endpoints}
        kind = case["kind"]
        if kind in {"resume", "handoff"}:
            final = finals["resume" if kind == "resume" else "resume-copy"]
            initial = finals["initial"]["view"]["state"]
            state = final["view"]["state"]
            computed = {"complete": state["status"] == "done", "one_receipt_per_step": len(state["completed"]) == len(case["steps"]),
                        "checkpoint_prefix_preserved": state["completed"][:len(initial["completed"])] == initial["completed"],
                        "effects_match_plan": effects == sum(step["kind"] == "external" for step in case["steps"])}
            if kind == "handoff":
                computed["epoch_advanced"] = finals["handoff"]["view"]["state"]["epoch"] == initial["epoch"]+1
        elif kind == "effect_window":
            state = finals["resume-after-crash"]["view"]["state"]
            expected_effects = 2 if case["window"] == "after-effect-before-checkpoint" and not case["idempotent"] else 1
            audit.check(case["expected_effects"] == expected_effects, label + ": independent failure-window oracle")
            computed = {"complete": state["status"] == "done", "effect_count_matches_oracle": effects == expected_effects,
                        "only_one_workflow_checkpoint": len(state["completed"]) == 1}
            audit.check(row["external_effect_exactly_once_observed"] == (effects == 1), label + ": exactly-once observation")
        elif kind == "stale":
            rejected = next(event for stage, event in endpoints if stage.startswith("stale-"))
            winner = next(event for stage, event in endpoints if stage.endswith("-winner"))
            computed = {"stale_revision_rejected": rejected.get("error_type") == "StaleRevisionError",
                        "winner_state_preserved": rejected["view"] == winner["view"],
                        "complete": finals["finish-current-owner"]["view"]["state"]["status"] == "done"}
        elif kind == "false_conflict":
            computed = {"false_conflict_observed": finals["false-conflict"].get("error_type") == "StaleRevisionError",
                        "task_was_unchanged": finals["false-conflict"]["view"]["state"] == finals["initial"]["view"]["state"],
                        "refresh_recovers": finals["refresh-and-finish"]["view"]["state"]["status"] == "done"}
        elif kind == "isolation":
            initials = [event for stage, event in endpoints if stage == "initial"]
            computed = {"second_unchanged": finals["read-second"]["view"]["state"] == initials[1]["view"]["state"],
                        "both_complete": finals["finish-first"]["view"]["state"]["status"] == finals["finish-second"]["view"]["state"]["status"] == "done",
                        "distinct_instances": initials[0]["view"]["state"]["instance_id"] != initials[1]["view"]["state"]["instance_id"]}
        else:
            raise ValueError(f"Unsupported handoff kind {kind}")
        for name, value in computed.items():
            audit.check(row["checks"][name] == value, label + ": raw event oracle " + name)
        audited.append({**row, "computed_checks": computed})
    result = {}
    for arm in ("nmem", "transcript"):
        selected = [row for row in audited if row["arm"] == arm]
        observed = {"n": len(selected), "protocol_oracles_met": sum(row["all_protocol_checks_met"] for row in selected),
                    "by_kind": {kind: {"n": sum(row["kind"] == kind for row in selected),
                                "protocol_oracles_met": sum(row["all_protocol_checks_met"] for row in selected if row["kind"] == kind)}
                                for kind in sorted({row["kind"] for row in selected})},
                    "duplicate_effect_cases": [row["case"] for row in selected if row["kind"] == "effect_window" and row["applied_external_effects"] > 1],
                    "false_conflicts_observed": sum(row["checks"].get("false_conflict_observed", False) for row in selected),
                    "idempotent_window_effects": {row["case"]: row["applied_external_effects"] for row in selected if row["kind"] == "effect_window" and cases[row["case"]]["idempotent"]}}
        audit.check(summary["durable_arms"][arm]["cases"] == observed["n"] and
                    summary["durable_arms"][arm]["protocol_oracles_met"] == observed["protocol_oracles_met"], "handoff: summary denominator " + arm)
        result[arm] = observed
    volatile = summary["volatile"]["receipts"]
    audit.check(len(volatile) == 4, "handoff: expected four volatile controls")
    for row in volatile:
        last = row["events"][-1]
        available = last.get("view") is not None
        expected_observation = last.get("error_type") == "TaskNotFoundError" if row["restart"] else last["view"]["state"]["status"] == "done"
        audit.check(row["state_available_after_boundary"] == available and row["all_protocol_checks_met"] == expected_observation,
                    "handoff: volatile raw observation " + row["case"])
    return {"durable_arms": result, "volatile": {"n": len(volatile), "restart_state_losses": sum(row["restart"] and not row["state_available_after_boundary"] for row in volatile)},
            "limits": ["Protocol oracles include expected negative outcomes; 24/24 is not a task-success or reliability rate",
                       "Duplicate external effects without downstream idempotency and unrelated-write conflicts remain failures of desired behavior",
                       "Source-copy byte equality is a recorded check only: temporary original files are unavailable for independent reinspection",
                       "CPU state-machine experiments; zero LLM calls; synchronized transcript uses the same workflow/CAS logic"]}


def completed_status(audit, path, expected=None):
    rows = audit.load(path, lines=True)
    if any(row["status"] == "failed" for row in rows):
        raise ValueError(f"Run contains a failed stage: {path}")
    if expected is None:
        if not rows or rows[-1]["status"] != "completed":
            raise Incomplete(f"Run still in progress: {path}")
    else:
        finished = {(row["model"], row["stage"]) for row in rows if row["status"] == "completed"}
        if not set(expected).issubset(finished):
            raise Incomplete(f"Unfinished stages in {path}: {sorted(set(expected)-finished)}")


def advice_metrics(directory, primary_protocol, primary, audit):
    if not (directory / "protocol.json").is_file() or not (directory / "results.json").is_file():
        return {"status": "not_available", "required": False}
    protocol = audit.load(directory / "protocol.json")
    report = audit.load(directory / "results.json")
    reference = primary / primary_protocol["models"][0]["name"] / "decisions.jsonl"
    raw = audit.load(reference, lines=True)
    audit.check(protocol["reference_sha256"] == audit.inputs[str(reference)], "advice: reference receipt binding")
    audit.check(protocol["worlds"] == primary_protocol["decision_worlds"], "advice: unchanged frozen worlds")
    selected = {(row["world"], row["stage"]): row for row in raw if row["representation"] == "dependency_validated"}
    rows = report["rows"]
    audit.coverage(rows, ("world", "stage"), selected.keys(), "advice integration")
    audit.check(len(rows) == 30 and report["summary"]["model_calls"] == 0, "advice: integration scope")
    for row in rows:
        key = (row["world"], row["stage"])
        expected = selected[key]["prompt_memory"]
        audit.check(row["exact_prompt_string_match"] == (row["prompt_memory"] == expected), "advice: exact prompt " + str(key))
        audit.check(row["exact_parsed_payload_match"] == (json.loads(row["prompt_memory"]) == json.loads(expected)),
                    "advice: parsed prompt " + str(key))
        audit.check(row["ephemeral"] == (row["stage"] == "hypothetical"), "advice: hypothetical label " + str(key))
        audit.check(row["advice_available"] == (json.loads(row["prompt_memory"])["valid_advice"] is not None),
                    "advice: availability " + str(key))
    string_matches = sum(row["prompt_memory"] == selected[row["world"], row["stage"]]["prompt_memory"] for row in rows)
    parsed_matches = sum(json.loads(row["prompt_memory"]) == json.loads(selected[row["world"], row["stage"]]["prompt_memory"]) for row in rows)
    audit.check(report["summary"]["exact_prompt_string_matches"] == string_matches and
                report["summary"]["exact_parsed_payload_matches"] == parsed_matches, "advice: summary counts")
    return {"status": "available", "functional_integration_rows": len(rows), "new_llm_quality_cases": 0,
            "model_calls": 0, "exact_prompt_string_matches": string_matches, "exact_parsed_payload_matches": parsed_matches,
            "stored_controls": report["controls"], "reported_passed": report["passed"],
            "limit": "Prompt equivalence independently checked; temporary-store lifecycle controls retained as reported receipts"}


def analyze(args, audit):
    primary, followup, handoff = args.primary.resolve(), args.followup.resolve(), args.handoff.resolve()
    protocol = audit.load(primary / "protocol.json")
    expected_stages = [(model["name"], model["stage"]) for model in protocol["models"]]
    expected_stages += [(protocol["models"][0]["name"], "restart")]
    completed_status(audit, primary / "status.jsonl", expected_stages)
    follow_protocol = audit.load(followup / "protocol.json")
    completed_status(audit, followup / "status.jsonl")
    audit.check(follow_protocol["original_protocol_sha256"] == audit.inputs[str(primary / "protocol.json")], "follow-up: original protocol binding")
    audit.check(follow_protocol["source_hashes"] == protocol["source_hashes"], "follow-up: identical frozen sources")
    result = {"schema": "nmem-exploration-independent-analysis-v1", "status": "verified",
              "models": {}, "followup_design": follow_protocol["design"],
              "scope": "Descriptive synthetic exploration, not a held-out benchmark or statistical reliability estimate"}
    for model in protocol["models"]:
        name = model["name"]
        directory = primary / name
        report = audit.load(directory / "results.json")
        raw = audit.load(directory / "decisions.jsonl", lines=True)
        audit.check(report["model"] == name, name + ": model identity")
        audit.check(raw == report["decisions"], name + ": raw decisions exactly match results")
        item = {"architecture": report["architecture"], "model_identity": report["model_identity"],
                "startup_seconds": report["startup_seconds"],
                "decisions": decision_metrics(raw, protocol, audit, name)}
        if model["stage"] == "all":
            if "retrieval" not in report or "updates" not in report:
                raise Incomplete(f"Missing completed stages in {directory / 'results.json'}")
            raw_retrieval = audit.load(directory / "retrieval.jsonl", lines=True)
            raw_updates = audit.load(directory / "updates.jsonl", lines=True)
            audit.check(raw_retrieval == report["retrieval"]["rows"], name + ": raw retrieval exactly matches results")
            audit.check(raw_updates == report["updates"], name + ": raw updates exactly match results")
            item["retrieval"] = retrieval_metrics(report["retrieval"], protocol, audit, name, directory / "documents.nmem")
            item["retrieval_origin"] = "primary fixed protocol"
            item["updates"] = update_metrics(raw_updates, audit.load(directory / "restart.json"), report, audit, name)
        result["models"][name] = item
    follow = audit.load(followup / "results.json")
    raw_follow = audit.load(followup / "retrieval.jsonl", lines=True)
    name = follow_protocol["model"]["name"]
    audit.check(follow["model"] == name and name in result["models"], "follow-up: primary model mapping")
    audit.check(raw_follow == follow["retrieval"]["rows"], "follow-up: raw retrieval exactly matches results")
    audit.check(follow["model_identity"] == result["models"][name]["model_identity"], "follow-up: unchanged model identity")
    result["models"][name]["retrieval"] = retrieval_metrics(follow["retrieval"], protocol, audit, name, followup / "documents.nmem")
    result["models"][name]["retrieval_origin"] = "post-observation fixed-task model replication; not independent confirmation"
    result["models"][name]["retrieval_startup_seconds"] = follow["startup_seconds"]
    handoff_protocol = audit.load(handoff / "protocol.json")
    result["handoff"] = handoff_metrics(handoff_protocol, audit.load(handoff / "receipts.json"),
        audit.load(handoff / "summary.json"), audit.inputs[str(handoff / "protocol.json")], audit)
    result["advice_lifecycle_integration"] = advice_metrics(args.advice.resolve(), protocol, primary, audit)
    if args.environment.is_file():
        result["environment_snapshot"] = audit.load(args.environment.resolve())
    else:
        result["environment_snapshot"] = {"status": "not_available", "required": False}
    if args.check_current_sources:
        for source_protocol in (protocol, handoff_protocol):
            hashes = source_protocol.get("source_hashes", source_protocol.get("source_sha256"))
            for relative, expected_hash in hashes.items():
                source = ROOT / relative
                actual = hashlib.sha256(source.read_bytes()).hexdigest() if source.is_file() else None
                audit.check(actual == expected_hash, "current source hash: " + relative)
        audit.check(hashlib.sha256((ROOT / "experiments/run_retrieval_followup.py").read_bytes()).hexdigest() ==
                    follow_protocol["followup_runner_sha256"], "current follow-up runner hash")
    manifest = {}
    for path, value in audit.inputs.items():
        try:
            name = str(Path(path).relative_to(ROOT))
        except ValueError:
            name = path
        manifest[name] = value
    result["verification"] = {"checks": audit.checks, "errors": audit.errors,
                               "current_source_hashes_checked": args.check_current_sources,
                               "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                               "input_json_sha256": manifest}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--primary", type=Path, default=ROOT / "runs/2026-12-27-exploration")
    parser.add_argument("--followup", type=Path, default=ROOT / "runs/2026-12-27-qwen-retrieval")
    parser.add_argument("--handoff", type=Path, default=ROOT / "runs/2026-12-27-handoff")
    parser.add_argument("--advice", type=Path, default=ROOT / "runs/2026-12-27-advice-lifecycle")
    parser.add_argument("--environment", type=Path, default=ROOT / "runs/2026-12-27-environment.json")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/2026-12-27-analysis.json")
    parser.add_argument("--check-current-sources", "--check-sources", action="store_true")
    args = parser.parse_args()
    audit = Audit()
    try:
        result = analyze(args, audit)
    except Incomplete as error:
        print(json.dumps({"status": "incomplete", "reason": str(error), "analysis_written": False}, indent=2))
        return 2
    except (KeyError, ValueError, TypeError, IndexError, OSError, sqlite3.Error) as error:
        print(json.dumps({"status": "invalid", "error_type": type(error).__name__, "reason": str(error),
                          "checks_completed": audit.checks, "errors": audit.errors, "analysis_written": False}, indent=2))
        return 1
    if audit.errors:
        print(json.dumps({"status": "invalid", "checks_completed": audit.checks,
                          "errors": audit.errors, "analysis_written": False}, indent=2))
        return 1
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
    print(json.dumps({"status": "verified", "checks": audit.checks, "output": str(args.output.resolve()),
                      "models": list(result["models"])}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
