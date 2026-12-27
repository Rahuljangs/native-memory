"""Stdlib-only replay of standardized-interface receipts; never runs a model."""
from __future__ import annotations

import argparse
import ast
from collections import defaultdict
import json
import math
from pathlib import Path
import random
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(1, str(ROOT / "transfer-study"))
from fixtures import calibration_tasks, tasks, reset_task, public_task, public_manifest, execute, oracle, MAX_ACTIONS
from interface import ToolInterface, InvalidCall, canonical, fingerprint
from verify_transfer import Audit, exact, file_hash, source_checks, verify_candidates

POLICIES = ("none", "raw", "whole", "components")
MODES = ("prompt_only", "constrained")
SOURCES = {"revalidation-study/run_interface.py", "revalidation-study/interface.py",
           "revalidation-study/constrained.py", "transfer-study/fixtures.py",
           "transfer-study/materialize.py", "src/attachable_memory/store.py"}


def constants():
    tree = ast.parse((HERE / "run_interface.py").read_text())
    return {n.targets[0].id: ast.literal_eval(n.value) for n in tree.body
            if isinstance(n, ast.Assign) and len(n.targets) == 1
            and isinstance(n.targets[0], ast.Name) and n.targets[0].id in {"SYSTEM", "SEED", "MAX_TOKENS"}}


def parse(text):
    value = text.strip()
    fence = chr(96) * 3
    for opening in (fence + "json\n", fence + "\n"):
        if value.startswith(opening) and value.endswith("\n" + fence):
            value = value[len(opening):-(len(fence) + 1)]
            break
    try:
        result = json.loads(value)
    except (ValueError, TypeError):
        return {"tool": "__invalid_json__", "arguments": {}}
    return result if isinstance(result, dict) else {"tool": "__invalid_json_type__", "arguments": {}}


def initial(task, memory, system):
    interface = ToolInterface(public_task(task), public_manifest(task), memory)
    return interface, [{"role": "system", "content": system},
                       {"role": "user", "content": canonical(interface.prompt_payload())}]


def planned_jobs(selected, modes, refs, system, seed):
    jobs = []
    for task in selected:
        for mode in modes:
            groups = {}
            for policy in POLICIES:
                memory = None if policy == "none" else refs[(task["id"], policy)]
                _, messages = initial(task, memory, system)
                key = fingerprint({"mode": mode, "messages": messages})
                groups.setdefault(key, []).append(policy)
            jobs.extend({"task_id": task["id"], "mode": mode, "policies": aliases, "episode_id": key}
                        for key, aliases in groups.items())
    random.Random(seed).shuffle(jobs)
    return jobs


def zero():
    return {key: 0 for key in ("correct", "cases", "calls", "parse_errors", "interface_errors",
        "tool_contract_errors", "precondition_errors", "accepted_wrong_runs", "accepted_wrong_abstentions",
        "get_contract_calls", "read_facts_calls", "input_tokens", "output_tokens")}


def verify_run(directory, candidates, refs, *, allow_partial=False):
    directory = Path(directory)
    audit = Audit()
    protocol = json.loads((directory / "protocol.json").read_text())
    selected = calibration_tasks() if protocol["split"] == "build" else tasks()
    by_id = {t["id"]: t for t in selected}
    frozen = constants()
    audit.check(protocol["split"] in ("build", "heldout"), "Unknown split")
    audit.check(protocol["system_prompt"] == frozen["SYSTEM"], "System prompt differs from frozen runner")
    audit.check(protocol["max_new_tokens"] == frozen["MAX_TOKENS"] and protocol["max_actions"] == MAX_ACTIONS,
                "Generation/action budget differs")
    audit.check(protocol["order_seed"] == frozen["SEED"], "Order seed differs")
    audit.check(protocol["modes"] and len(set(protocol["modes"])) == len(protocol["modes"])
                and set(protocol["modes"]) <= set(MODES), "Invalid decoder modes")
    audit.check(set(protocol["source_hashes"]) == SOURCES, "Frozen source set differs")
    source_checks(audit, protocol["source_hashes"], ROOT)
    audit.check(protocol["candidate_sha256"] == file_hash(candidates), "Candidate source hash differs")
    jobs = planned_jobs(selected, protocol["modes"], refs, protocol["system_prompt"], protocol["order_seed"])
    audit.check(exact(protocol["job_order"], jobs), "Job order/aliases differ")
    audit.check(protocol["unique_episodes"] == len(jobs)
                and protocol["policy_cases"] == len(selected) * 4 * len(protocol["modes"]), "Declared denominator differs")
    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines() if line.strip()]
    complete = (directory / "summary.json").exists()
    audit.check(complete or allow_partial, "Run incomplete")
    audit.check(len(rows) == len(jobs) if complete else len(rows) <= len(jobs), "Episode coverage differs")
    if not complete:
        audit.warnings.append("Only recorded prefix verified; run is incomplete")
    seen, aliases, outcomes = set(), set(), {}
    for index, row in enumerate(rows):
        label = row["public_id"] + "/" + row["mode"] + "/" + ",".join(row["policies"])
        task = by_id[row["task_id"]]
        audit.check(index < len(jobs) and exact({k: row[k] for k in ("task_id", "mode", "policies", "episode_id")}, jobs[index]),
                    label + ": wrong job order")
        audit.check(row["episode_id"] not in seen, label + ": duplicate episode")
        seen.add(row["episode_id"])
        for key in ("public_id", "family", "condition", "split"):
            audit.check(row[key] == task[key], label + ": metadata differs")
        audit.check(row["independent_instance"] == task.get("independent_instance", task["id"]), label + ": instance differs")
        audit.check(exact(row["expected"], oracle(task)), label + ": oracle differs")
        audit.check(fingerprint({"mode": row["mode"], "messages": row["initial_messages"]}) == row["episode_id"],
                    label + ": episode hash differs")
        for policy in row["policies"]:
            key = (task["id"], row["mode"], policy)
            audit.check(policy in POLICIES and key not in aliases, label + ": duplicate/invalid alias")
            aliases.add(key)
            memory = None if policy == "none" else refs[(task["id"], policy)]
            _, messages = initial(task, memory, protocol["system_prompt"])
            audit.check(exact(messages, row["initial_messages"]), label + ": public prompt differs or leaks private fields")
        policy = row["policies"][0]
        memory = None if policy == "none" else refs[(task["id"], policy)]
        interface, messages = initial(task, memory, protocol["system_prompt"])
        session = reset_task(task)
        turns, last = row["turns"], None
        audit.check(1 <= len(turns) <= MAX_ACTIONS and row["call_count"] == len(turns), label + ": call budget/count differs")
        measures, seconds = zero(), 0.0
        for turn_index, turn in enumerate(turns):
            audit.check(last is None or not last["terminal"], label + ": call after terminal")
            allowed = interface.allowed_calls()
            audit.check(exact(turn["allowed_calls"], allowed), label + ": legal choices differ")
            audit.check(turn["messages_sha256"] == fingerprint(messages), label + ": full public message history differs")
            call = parse(turn["text"])
            audit.check(exact(call, turn["call"]), label + ": parsed call differs")
            try:
                legacy, valid = interface.to_legacy_action(call), True
            except InvalidCall:
                legacy, valid = {"tool": "__invalid_interface__"}, False
            audit.check(turn["interface_valid"] is valid and exact(turn["legacy_action"], legacy), label + ": schema/translation differs")
            result = execute(session, legacy)
            if not valid:
                result["observation"] = {"error": "call_violates_exposed_json_schema"}
            observation = interface.observe(result["observation"])
            audit.check(exact(turn["result"], result), label + ": simulator result differs")
            audit.check(exact(turn["public_observation"], observation), label + ": public observation differs")
            decoder = turn["decoder"]
            audit.check(decoder["mode"] == row["mode"], label + ": decoder mode differs")
            audit.check(decoder["legal_call_count"] == len(allowed)
                        and decoder["legal_calls_sha256"] == fingerprint(sorted(allowed, key=canonical)), label + ": legal-call hash/count differs")
            audit.check(type(decoder["candidate_max_tokens_with_eos"]) is int
                        and 1 < decoder["candidate_max_tokens_with_eos"] <= protocol["max_new_tokens"], label + ": candidate token budget invalid")
            tokens = turn["token_ids"]
            audit.check(isinstance(tokens, list) and 1 <= len(tokens) <= protocol["max_new_tokens"]
                        and all(type(t) is int and t >= 0 for t in tokens), label + ": generated token list/budget invalid")
            audit.check(type(turn["input_tokens"]) is int and turn["input_tokens"] > 0, label + ": input token count invalid")
            if row["mode"] == "constrained":
                audit.check(decoder["algorithm"] == "greedy finite canonical-call token trie", label + ": decoder algorithm differs")
                audit.check(valid and any(exact(call, c) for c in allowed) and turn["text"] == canonical(call),
                            label + ": constrained output not a canonical legal call")
                audit.check(turn["stopped_on_eos"] is True and decoder["logits_processor_steps"] == len(tokens) + 1,
                            label + ": constrained stop/lookahead count differs")
            else:
                audit.check(decoder["algorithm"] == "greedy" and decoder["logits_processor_steps"] == 0,
                            label + ": prompt-only mode unexpectedly constrained")
            audit.check(type(turn["seconds"]) in (int, float) and math.isfinite(turn["seconds"]) and turn["seconds"] >= 0,
                        label + ": invalid timing")
            seconds += turn["seconds"]
            measures["parse_errors"] += call.get("tool") in ("__invalid_json__", "__invalid_json_type__")
            measures["interface_errors"] += not valid
            measures["tool_contract_errors"] += result["observation"].get("error") == "arguments_do_not_match_current_contract"
            measures["precondition_errors"] += result["observation"].get("error") == "read_facts_required_before_abstaining"
            wrong = result["observation"].get("accepted") is True and not result["success"]
            measures["accepted_wrong_runs"] += wrong and legacy.get("tool") == "run"
            measures["accepted_wrong_abstentions"] += wrong and legacy.get("tool") == "abstain"
            measures["get_contract_calls"] += legacy.get("tool") == "get_contract"
            measures["read_facts_calls"] += legacy.get("tool") == "read_facts"
            measures["input_tokens"] += turn["input_tokens"]
            measures["output_tokens"] += len(tokens)
            last = result
            if not result["terminal"]:
                messages += [{"role": "assistant", "content": turn["text"]},
                             {"role": "user", "content": canonical({"tool_observation": observation,
                              "tool_call_schema": interface.action_schema(), "calls_remaining": MAX_ACTIONS - turn_index - 1})}]
        audit.check(last is not None and last["terminal"], label + ": incomplete episode")
        success = bool(last and last["success"])
        audit.check(row["success"] is success, label + ": stored success differs")
        audit.check(math.isclose(row["model_seconds"], seconds, rel_tol=1e-9, abs_tol=1e-9), label + ": timing sum differs")
        measures.update(correct=int(success), cases=1, calls=len(turns))
        for policy in row["policies"]:
            outcomes[(task["id"], row["mode"], policy)] = dict(measures)
    if complete:
        audit.check(aliases == {(t["id"], m, p) for t in selected for m in protocol["modes"] for p in POLICIES},
                    "Full task/mode/policy coverage differs")

    def aggregate(ids, mode, policy):
        values = [outcomes[(key, mode, policy)] for key in ids if (key, mode, policy) in outcomes]
        result = {key: sum(v[key] for v in values) for key in zero()}
        result["mean_calls"] = result["calls"] / result["cases"] if result["cases"] else None
        return result

    modes = {mode: {policy: aggregate(by_id, mode, policy) for policy in POLICIES} for mode in protocol["modes"]}
    if complete:
        summary = {"completed": True, "unique_episodes": len(rows), "model_calls": sum(len(r["turns"]) for r in rows),
                   "modes": {m: {p: {k: modes[m][p][k] for k in ("correct", "cases", "calls")} for p in POLICIES}
                             for m in protocol["modes"]}}
        audit.check(exact(json.loads((directory / "summary.json").read_text()), summary), "Summary differs from replay")
    grouped = {condition: {m: {p: aggregate([t["id"] for t in selected if t["condition"] == condition], m, p)
                               for p in POLICIES} for m in protocol["modes"]}
               for condition in sorted({t["condition"] for t in selected})}

    def paired(left_mode, left_policy, right_mode, right_policy):
        pairs = [(outcomes[(t, left_mode, left_policy)], outcomes[(t, right_mode, right_policy)])
                 for t in by_id if (t, left_mode, left_policy) in outcomes and (t, right_mode, right_policy) in outcomes]
        return {"n": len(pairs), "benefit": sum(a["correct"] and not b["correct"] for a, b in pairs),
                "harm": sum(b["correct"] and not a["correct"] for a, b in pairs),
                "both_correct": sum(a["correct"] and b["correct"] for a, b in pairs),
                "both_wrong": sum(not a["correct"] and not b["correct"] for a, b in pairs),
                "call_delta": sum(a["calls"] - b["calls"] for a, b in pairs),
                "call_delta_both_correct": sum(a["calls"] - b["calls"] for a, b in pairs if a["correct"] and b["correct"])}
    decoder_pairs = {p: paired("constrained", p, "prompt_only", p) for p in POLICIES} if set(protocol["modes"]) == set(MODES) else {}
    policy_pairs = {m: {p + "_vs_" + ref: paired(m, p, m, ref) for ref in ("none", "raw") for p in POLICIES if p != ref}
                    for m in protocol["modes"]}
    return audit.result(run=directory.name, model=protocol["model"], split=protocol["split"], completed=complete,
                        unique_episodes=len(rows), actual_model_calls=sum(len(r["turns"]) for r in rows),
                        policy_cases=len(aliases), independent_instances=len({t.get("independent_instance", t["id"]) for t in selected}),
                        modes=modes, by_condition=grouped, paired_decoders=decoder_pairs, paired_policies=policy_pairs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--candidates", type=Path, default=HERE / "evidence/candidates.json")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    candidate_audit, refs = verify_candidates(args.candidates)
    runs = [verify_run(p, args.candidates, refs, allow_partial=args.allow_partial) for p in args.run]
    result = {"schema_version": 1, "passed": candidate_audit["passed"] and all(r["passed"] for r in runs),
              "candidate_audit": candidate_audit, "runs": runs,
              "limits": ["Replays frozen interface and simulator; does not rerun model inference.",
                         "Legal-call hashes and canonical texts verified; tokenizer-free replay cannot prove output tokenization/trie membership. Use audit_tokenizations.py.",
                         "Conditions share six input instances. Aliased policies/backends are not independent trials.",
                         "Comparison with the old study combines schema, markers and action availability; this is a post-observation interface ablation."]}
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    else:
        print(text, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
