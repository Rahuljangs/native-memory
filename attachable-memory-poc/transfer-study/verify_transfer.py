"""Offline receipt audit. Stdlib only; never imports model or memory packages.

This replays the frozen simulator, not model inference. Token decoding, actual
model execution, and wall-clock measurements cannot be proved by JSON receipts.
Equal backend candidates share a trace, not independent trials.
"""
from __future__ import annotations

import argparse
import ast
from collections import Counter, defaultdict
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random

from fixtures import (MAX_ACTIONS, available_calls, build_memories, calibration_tasks,
                      canonical, execute, oracle, public_manifest, public_task,
                      reset_task, tasks)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
POLICIES = ("none", "raw", "whole", "components")


def digest(value, *, unicode=False):
    text = (json.dumps(value, sort_keys=True, separators=(",", ":"),
                       ensure_ascii=False, allow_nan=False) if unicode else canonical(value))
    return hashlib.sha256(text.encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def exact(left, right):
    return canonical(left) == canonical(right)


def parsed_action(text):
    """Independent implementation of the declared complete-object parser."""
    stripped = text.strip()
    lines = stripped.split("\n")
    fence = chr(96) * 3
    if len(lines) >= 3 and lines[0] in (fence, fence + "json") and lines[-1] == fence:
        stripped = "\n".join(lines[1:-1])
    try:
        result = json.loads(stripped)
    except (ValueError, TypeError):
        return {"tool": "__invalid_json__"}
    return result if isinstance(result, dict) else {"tool": "__invalid_json_type__"}


class Audit:
    def __init__(self):
        self.checks = 0
        self.errors = []
        self.warnings = []

    def check(self, condition, message):
        self.checks += 1
        if not condition:
            self.errors.append(message)

    def result(self, **fields):
        return {"passed": not self.errors, "checks": self.checks,
                "errors": self.errors, "warnings": self.warnings, **fields}


def expected_memory(task, policy):
    if policy == "none":
        return None
    note = next(n for n in build_memories() if n["family"] == task["family"])
    manifest = public_manifest(task)
    eligible = {name for name, component in note["components"].items()
                if all(exact(manifest.get(key), binding)
                       for key, binding in component["depends_on"].items())}
    names = set(note["components"]) if policy == "raw" else eligible
    if policy == "whole" and eligible != set(note["components"]):
        names = set()
    if not names:
        return None
    return {**{key: deepcopy(note[key]) for key in ("id", "family", "text")},
            "components": {name: deepcopy(value) for name, value in note["components"].items()
                           if name in names}}


def expected_messages(task, memory, system):
    return [{"role": "system", "content": system}, {"role": "user", "content": canonical({
        "task": public_task(task), "source_manifest": public_manifest(task),
        "available_calls": available_calls(), "saved_memory": memory})}]


def source_checks(audit, hashes, base):
    for relative, expected in hashes.items():
        path = base / relative
        audit.check(path.is_file() and file_hash(path) == expected,
                    "Source hash differs or is missing: " + relative)


def runner_constants():
    """Read literal protocol constants without importing a model-capable module."""
    tree = ast.parse((HERE / "run_transfer.py").read_text())
    names = {"SYSTEM", "MAX_TOKENS", "SEED"}
    return {node.targets[0].id: ast.literal_eval(node.value) for node in tree.body
            if isinstance(node, ast.Assign) and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name) and node.targets[0].id in names}


def verify_candidates(native_path, external_path=None, sepm_path=None, *, allow_partial=False):
    audit = Audit()
    all_tasks = calibration_tasks() + tasks()
    by_id = {t["id"]: t for t in all_tasks}
    counts = Counter()
    refs = {}
    native = json.loads(Path(native_path).read_text())
    audit.check(exact(native["notes"], build_memories()), "Native seed notes differ from build fixtures")
    public = [{"id": t["id"], "public_task": public_task(t), "manifest": public_manifest(t)} for t in all_tasks]
    audit.check(exact(native["tasks"], public), "Candidate public task/manifest payload differs")

    def candidate_rows(rows, systems, label, complete=True):
        seen = set()
        for row in rows:
            key = (row["id"], row["system"], row["policy"])
            audit.check(key not in seen, label + ": duplicate candidate " + str(key))
            seen.add(key)
            task = by_id.get(row["id"])
            audit.check(task is not None, label + ": unknown task")
            audit.check(row["system"] in systems and row["policy"] in POLICIES[1:],
                        label + ": unexpected system/policy")
            if task is None or row["policy"] not in POLICIES[1:]:
                continue
            audit.check(row["public_id"] == task["public_id"] and row["split"] == task["split"],
                        label + ": wrong public ID/split " + row["id"])
            audit.check(exact(row["memory"], expected_memory(task, row["policy"])),
                        label + ": candidate payload mismatch " + str(key))
            for claim in ("json_exact_payload_parity", "json_reference_equal"):
                if claim in row:
                    audit.check(row[claim] is True, label + ": reported parity failure")
            counts[row["system"]] += 1
            if row["system"] == "json":
                refs[(row["id"], row["policy"])] = row["memory"]
        expected = {(t["id"], s, p) for t in all_tasks for s in systems for p in POLICIES[1:]}
        audit.check(seen == expected if complete else seen <= expected, label + ": candidate coverage mismatch")

    candidate_rows(native["rows"], ("json", "nmem"), "native")
    if external_path is not None:
        external = json.loads(Path(external_path).read_text())
        complete = external.get("status") == "complete"
        audit.check(complete or allow_partial, "External store replay is incomplete")
        if not complete:
            audit.warnings.append("External store replay incomplete; existing rows only checked")
        audit.check(external.get("network_attempts") == [], "External replay recorded network attempts")
        audit.check(external.get("checks", {}).get("passed") is True, "External policy self-check failed")
        source_checks(audit, external["protocol"]["source_sha256"], HERE)
        candidate_rows(external["rows"], ("mem0", "langgraph"), "external", complete)
        case_keys = set()
        bases = {t["family"]: public_manifest(t) for t in calibration_tasks()}
        for row in external.get("case_receipts", []):
            key = (row["id"], row["system"])
            audit.check(key not in case_keys, "Duplicate external case receipt")
            case_keys.add(key)
            task = by_id[row["id"]]
            events = []
            for source, binding in public_manifest(task).items():
                if binding["status"] == "missing":
                    events.append({"operation": "delete", "key": source, "existed": True})
                elif not exact(binding, bases[task["family"]].get(source)):
                    events.append({"operation": "put", "key": source, "binding": binding})
            audit.check(exact(row["events"], events), "External update events differ: " + str(key))
            audit.check(row["stored_bindings_equal_target"] is True and row["stored_note_unchanged"] is True,
                        "External storage verification failed")
        if complete:
            audit.check(case_keys == {(t["id"], s) for t in all_tasks for s in ("mem0", "langgraph")},
                        "External case receipt coverage differs")
        diagnostic_keys = set()
        diagnostic = defaultdict(lambda: {"cases": 0, "top1_hits": 0, "top3_hits": 0})
        for row in external.get("retrieval_diagnostics", []):
            task = by_id[row["id"]]
            key = (row["id"], row["system"])
            audit.check(key not in diagnostic_keys and task["split"] == "heldout", "Duplicate/nonheldout retrieval diagnostic")
            diagnostic_keys.add(key)
            pub = public_task(task)
            audit.check(row["query"] == pub["family"] + "\n" + pub["request"], "Retrieval query is not public-only")
            keys = [hit["key"] for hit in row["hits"]]
            note_id = expected_memory(task, "raw")["id"]
            top1, top3 = bool(keys) and keys[0] == note_id, note_id in keys
            audit.check(len(keys) <= 3 and row["routed_note_key"] == note_id and row["top1_hit"] == top1
                        and row["top3_hit"] == top3, "Retrieval diagnostic count/key differs")
            for metric, value in (("cases", 1), ("top1_hits", top1), ("top3_hits", top3)):
                diagnostic[row["system"]][metric] += value
        if complete:
            audit.check(diagnostic_keys == {(t["id"], s) for t in tasks() for s in ("mem0", "langgraph")},
                        "External retrieval coverage differs")
            summary = external["summary"]
            audit.check(summary["candidate_rows"] == len(external["rows"])
                        and summary["exact_json_matches"] == len(external["rows"])
                        and summary["case_replays"] == len(case_keys)
                        and summary["semantic_diagnostic_rows"] == len(diagnostic_keys)
                        and summary["model_calls"] == 0, "External summary denominator differs")
            audit.check(exact(summary["native_retrieval"], dict(diagnostic)), "External retrieval summary differs")
    if sepm_path is not None:
        sepm = json.loads(Path(sepm_path).read_text())
        audit.check(sepm["input_sha256"] == digest(native, unicode=True),
                    "SEPM input hash differs from public candidate fixture")
        source_checks(audit, {"sepm_baseline.py": sepm["provenance"]["adapter_sha256"]}, HERE)
        seen = set()
        for row in sepm["rows"]:
            key = (row["id"], row["mode"])
            audit.check(key not in seen, "SEPM duplicate candidate")
            seen.add(key)
            task = by_id[row["id"]]
            selected = row["selected_notes"]
            audit.check(len(selected) <= 1, "SEPM selected multiple task-family notes")
            memory = None if not selected else {k: selected[0][k] for k in ("id", "family", "text", "components")}
            audit.check(row["mode"] in ("whole", "components"), "Unknown SEPM mode")
            audit.check(exact(memory, expected_memory(task, row["mode"])), "SEPM candidate differs: " + str(key))
            audit.check(row["payload_sha256"] == digest(selected, unicode=True), "SEPM payload hash differs")
            components = sorted(n["id"] + "/" + name for n in selected for name in n["components"])
            audit.check(row["selected_component_ids"] == components, "SEPM component IDs differ")
            context = {"task-family:" + digest(task["family"], unicode=True)} | {
                "source-binding:" + digest([k, v], unicode=True)
                for k, v in public_manifest(task).items() if v["status"] == "present"}
            audit.check(row["context_facts"] == sorted(context), "SEPM context differs from shared public manifest")
            counts["sepm"] += 1
        audit.check(seen == {(t["id"], mode) for t in all_tasks for mode in ("whole", "components")},
                    "SEPM coverage differs")
        if "smoke" in sepm:
            smoke = sepm["smoke"]
            audit.check(smoke["failures"] == 0 and smoke["check_count"] == len(smoke["checks"])
                        and all(row["passed"] for row in smoke["checks"]), "SEPM lifecycle smoke failed")
    return audit.result(candidate_rows_by_system=dict(counts), task_cases=len(all_tasks),
                        heldout_independent_instances=6), refs


def verify_run(directory, candidates_path, refs, *, allow_partial=False):
    directory = Path(directory)
    audit = Audit()
    protocol = json.loads((directory / "protocol.json").read_text())
    chosen = calibration_tasks() if protocol["split"] == "build" else tasks()
    by_id = {task["id"]: task for task in chosen}
    audit.check(protocol["split"] in ("build", "heldout"), "Unknown split")
    audit.check(protocol["max_actions"] == MAX_ACTIONS, "Action budget differs")
    constants = runner_constants()
    audit.check(protocol["system_prompt"] == constants["SYSTEM"], "System prompt differs from frozen runner")
    audit.check(protocol["max_new_tokens"] == constants["MAX_TOKENS"]
                and protocol["order_seed"] == constants["SEED"], "Token budget/order seed differs")
    audit.check(protocol["candidate_sha256"] == file_hash(candidates_path), "Candidate file hash differs")
    audit.check(set(protocol["source_hashes"]) == {"transfer-study/run_transfer.py", "transfer-study/fixtures.py",
                "transfer-study/materialize.py", "src/attachable_memory/store.py"}, "Required frozen source hashes differ")
    source_checks(audit, protocol["source_hashes"], ROOT)
    jobs = []
    for task in chosen:
        groups = {}
        for policy in POLICIES:
            memory = None if policy == "none" else refs[(task["id"], policy)]
            key = digest(expected_messages(task, memory, protocol["system_prompt"]))
            groups.setdefault(key, []).append(policy)
        jobs.extend({"task_id": task["id"], "policies": aliases, "episode_id": key}
                    for key, aliases in groups.items())
    random.Random(protocol["order_seed"]).shuffle(jobs)
    audit.check(exact(protocol["job_order"], jobs), "Declared jobs/aliases/shuffle differ")
    audit.check(protocol["unique_episodes"] == len(jobs) and protocol["policy_cases"] == 4 * len(chosen),
                "Declared episode/policy denominator differs")
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines() if line.strip()]
    complete = (directory / "summary.json").is_file()
    audit.check(complete or allow_partial, "Run incomplete: summary.json missing")
    audit.check(len(rows) == len(jobs) if complete else len(rows) <= len(jobs), "Episode coverage differs")
    if not complete:
        audit.warnings.append("Partial run: no final success rate; only recorded prefix verified")
    seen_ids, seen_aliases = set(), set()
    aggregates = {p: {"correct": 0, "cases": 0, "calls": 0} for p in POLICIES}
    by_condition, by_family = {}, {}
    outcomes = {}
    parser_failures = invalid_calls = silent_errors = 0
    for index, row in enumerate(rows):
        label = row.get("public_id", str(index)) + "/" + ",".join(row["policies"])
        task = by_id.get(row["task_id"])
        audit.check(task is not None, label + ": unknown task")
        if task is None:
            continue
        job = {k: row[k] for k in ("task_id", "policies", "episode_id")}
        audit.check(index < len(jobs) and exact(job, jobs[index]), label + ": unexpected job order or aliases")
        audit.check(row["episode_id"] not in seen_ids, label + ": duplicate episode")
        seen_ids.add(row["episode_id"])
        for key in ("public_id", "family", "condition", "split"):
            audit.check(row[key] == task[key], label + ": incorrect " + key)
        audit.check(row["independent_instance"] == task.get("independent_instance", task["id"]),
                    label + ": independent instance differs")
        audit.check(exact(row["expected"], oracle(task)), label + ": stored oracle differs")
        audit.check(digest(row["initial_messages"]) == row["episode_id"], label + ": initial prompt digest differs")
        for policy in row["policies"]:
            key = (task["id"], policy)
            audit.check(policy in POLICIES and key not in seen_aliases, label + ": duplicate/invalid policy alias")
            seen_aliases.add(key)
            memory = None if policy == "none" else refs[(task["id"], policy)]
            audit.check(exact(row["initial_messages"], expected_messages(task, memory, protocol["system_prompt"])),
                        label + ": public prompt or aliased memory differs")
        session = reset_task(task)
        turns = row["turns"]
        audit.check(1 <= len(turns) <= MAX_ACTIONS and row["call_count"] == len(turns), label + ": call budget/count differs")
        last = None
        seconds = 0.0
        diagnostics = {"parse_errors": 0, "schema_errors": 0, "invalid_calls": 0,
                       "accepted_wrong": 0, "get_contract_calls": 0, "read_facts_calls": 0,
                       "valid_get_contract_calls": 0, "valid_read_facts_calls": 0}
        for turn_index, turn in enumerate(turns):
            audit.check(not last or not last["terminal"], label + ": turn follows terminal result")
            action = parsed_action(turn["text"])
            audit.check(exact(turn["action"], action), label + ": parsed action differs")
            result = execute(session, action)
            audit.check(exact(turn["result"], result), label + ": simulator result differs at turn " + str(turn_index + 1))
            parse_failure = action.get("tool") in ("__invalid_json__", "__invalid_json_type__")
            parser_failures += parse_failure
            invalid_calls += not result["valid"]
            accepted_wrong = result["valid"] and action.get("tool") == "run" and not result["success"]
            silent_errors += accepted_wrong
            diagnostics["parse_errors"] += parse_failure
            diagnostics["schema_errors"] += (not parse_failure and result["observation"].get("error")
                in ("invalid_call_schema", "arguments_do_not_match_current_contract"))
            diagnostics["invalid_calls"] += not result["valid"]
            diagnostics["accepted_wrong"] += accepted_wrong
            if action.get("tool") in ("get_contract", "read_facts"):
                diagnostics[action["tool"] + "_calls"] += 1
                diagnostics["valid_" + action["tool"] + "_calls"] += result["valid"]
            audit.check(isinstance(turn["input_tokens"], int) and turn["input_tokens"] > 0,
                        label + ": invalid input token count")
            audit.check(isinstance(turn["token_ids"], list) and len(turn["token_ids"]) <= protocol["max_new_tokens"]
                        and all(type(t) is int and t >= 0 for t in turn["token_ids"]), label + ": invalid generated token IDs/budget")
            audit.check(type(turn["seconds"]) in (int, float) and math.isfinite(turn["seconds"])
                        and turn["seconds"] >= 0, label + ": invalid generation timing")
            seconds += turn["seconds"]
            last = result
        success = bool(last and last["success"])
        audit.check(last is not None and last["terminal"], label + ": episode is not terminal")
        audit.check(row["success"] is success, label + ": stored success differs")
        audit.check(math.isclose(row["model_seconds"], seconds, rel_tol=1e-9, abs_tol=1e-9), label + ": model timing sum differs")
        for policy in row["policies"]:
            outcomes[(task["id"], policy)] = {"success": success, "calls": len(turns), **diagnostics}
            for bucket in (aggregates, by_condition.setdefault(task["condition"], {}), by_family.setdefault(task["family"], {})):
                counter = bucket.setdefault(policy, {"correct": 0, "cases": 0, "calls": 0})
                counter["correct"] += success
                counter["cases"] += 1
                counter["calls"] += len(turns)
    if complete:
        audit.check(seen_aliases == {(t["id"], p) for t in chosen for p in POLICIES}, "Full task-policy coverage differs")
        summary = json.loads((directory / "summary.json").read_text())
        expected = {"completed": True, "unique_episodes": len(rows),
                    "model_calls": sum(len(row["turns"]) for row in rows), "policies": aggregates}
        audit.check(exact(summary, expected), "Final summary differs from replayed episodes")

    def details(selected_ids, policy):
        found = [outcomes[(key, policy)] for key in selected_ids if (key, policy) in outcomes]
        count = len(found)
        calls = sum(value["calls"] for value in found)
        return {"n": count, "cases": count, "correct": sum(v["success"] for v in found),
                "calls": calls, "total_calls": calls, "mean_calls": calls / count if count else None,
                **{key: sum(v[key] for v in found) for key in (
                    "parse_errors", "schema_errors", "invalid_calls", "accepted_wrong",
                    "get_contract_calls", "read_facts_calls", "valid_get_contract_calls", "valid_read_facts_calls")}}

    def paired(selected_ids, policy, baseline):
        found = [(outcomes[(key, policy)], outcomes[(key, baseline)]) for key in selected_ids
                 if (key, policy) in outcomes and (key, baseline) in outcomes]
        count = len(found)
        return {"n": count,
                "benefit": sum(a["success"] and not b["success"] for a, b in found),
                "harm": sum(b["success"] and not a["success"] for a, b in found),
                "both_correct": sum(a["success"] and b["success"] for a, b in found),
                "both_wrong": sum(not a["success"] and not b["success"] for a, b in found),
                "total_call_delta": sum(a["calls"] - b["calls"] for a, b in found),
                "mean_call_delta": sum(a["calls"] - b["calls"] for a, b in found) / count if count else None,
                "call_delta_both_correct": sum(a["calls"] - b["calls"] for a, b in found
                                             if a["success"] and b["success"])}

    policies = {p: details(by_id, p) for p in POLICIES}
    condition_ids = {c: [t["id"] for t in chosen if t["condition"] == c] for c in by_condition}
    family_ids = {f: [t["id"] for t in chosen if t["family"] == f] for f in by_family}
    by_condition = {c: {p: details(ids, p) for p in POLICIES} for c, ids in condition_ids.items()}
    by_family = {f: {p: details(ids, p) for p in POLICIES} for f, ids in family_ids.items()}
    comparisons = {p + "_vs_" + baseline: {"overall": paired(by_id, p, baseline),
                   "by_condition": {c: paired(ids, p, baseline) for c, ids in condition_ids.items()}}
                   for baseline in ("none", "raw") for p in POLICIES if p != baseline}
    return audit.result(run=directory.name, split=protocol["split"], completed=complete,
        unique_episodes=len(rows), expected_unique_episodes=len(jobs), policy_cases=len(seen_aliases),
        actual_model_calls=sum(len(row["turns"]) for row in rows),
        independent_instances=len({t.get("independent_instance", t["id"]) for t in chosen}),
        policies=policies, by_condition=by_condition, by_family=by_family, paired_comparisons=comparisons,
        unique_trace_diagnostics={"parse_failures": parser_failures, "invalid_calls": invalid_calls,
                                  "accepted_incorrect_runs": silent_errors})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", default=[])
    parser.add_argument("--candidates", type=Path, default=HERE / "evidence/native-json-candidates.json")
    parser.add_argument("--external", type=Path, default=HERE / "evidence/external-candidates.json")
    parser.add_argument("--sepm", type=Path, default=HERE / "evidence/sepm-candidates.json")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    candidates, refs = verify_candidates(args.candidates, args.external, args.sepm, allow_partial=args.allow_partial)
    runs = [verify_run(path, args.candidates, refs, allow_partial=args.allow_partial) for path in args.run]
    result = {"schema_version": 1, "passed": candidates["passed"] and all(r["passed"] for r in runs),
              "candidate_audit": candidates, "runs": runs,
              "limits": ["Replays frozen simulator and validates receipts; does not rerun model inference or decode tokens.",
                         "Checks initial prompts exactly; later observation-only prompts are supported by frozen runner source review, not separately logged prompts.",
                         "Backend candidate parity is shared-trace equivalence, not independent model trials or automatic memory learning.",
                         "Heldout task conditions are paired: six independent payload instances, not 36 independent samples."]}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    else:
        print(text, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
