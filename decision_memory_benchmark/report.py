"""CPU-only audit and empirical scoring. This is the only worker reading labels."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import statistics

from .protocol import (CONDITIONS, MODEL, REVISION, accuracy_plan, answer_signature, canonical_probabilities,
                       probability_metrics, timing_plan)
from .run import digest, guard, write_json


def require(condition, message):
    if not condition:
        raise ValueError(message)


def validate_answer(raw, case, rotation, condition, inspect):
    p = canonical_probabilities(raw, rotation)
    options = [case["options"][i] for i in rotation]
    require(raw["options"] == options and raw["labels"] == list("ABCD"), "Prompt options/labels changed")
    require(len(raw["label_token_ids"]) == len(set(raw["label_token_ids"])) == 4,
            "Label tokens are not four distinct singletons")
    logits = raw["label_logits"]
    require(len(logits) == 4 and all(math.isfinite(x) for x in logits), "Invalid logits")
    maximum = max(logits)
    z = sum(math.exp(x - maximum) for x in logits)
    require(all(abs(a - math.exp(b - maximum) / z) < 1e-12
                for a, b in zip(raw["probabilities"], logits)), "Probabilities disagree with label logits")
    index = max(range(4), key=logits.__getitem__)
    require(raw["index"] == index and raw["answer"] == options[index], "Wrong argmax/answer")
    require(math.isfinite(raw["label_mass"]) and 0 <= raw["label_mass"] <= 1, "Invalid label mass")
    require(raw["generated_tokens"] == 0, "A typed decision generated tokens")
    mid = "empty/v1" if condition == "no_memory" else (
        case["swapped_memory_id"] if condition == "disk_swapped" else case["memory_id"])
    saved = inspect[mid]
    m = len(saved["token_ids"])
    require(raw["snapshot_id"] == saved["snapshot_id"] and raw["memory_tokens"] == m,
            "Answer used wrong persisted state")
    q = raw["input_suffix_tokens"]
    require(type(q) is int and 0 < q <= 512 and raw["state_offset"] == m + q, "Invalid input/state token accounting")
    expected_mode = {"fresh_full": "full", "fresh_replay": "replay", "no_memory": "full"}.get(condition, "disk")
    require(raw["mode"] == expected_mode, "Wrong execution mode")
    require(raw["processed_tokens"] == (m + q if expected_mode != "disk" else q), "Wrong processed-token count")
    return p


def stats(values):
    require(bool(values) and all(math.isfinite(x) and x >= 0 for x in values), "Invalid measurements")
    ordered = sorted(values)
    return {"n": len(values), "mean": statistics.fmean(values), "median": statistics.median(values),
            "p95_nearest_rank": ordered[math.ceil(len(values) * .95) - 1], "min": ordered[0], "max": ordered[-1]}


def validate_execution(value, inspected):
    raw, audit = value["answer"], value["execution_audit"]
    mode, m, q = raw["mode"], raw["memory_tokens"], raw["input_suffix_tokens"]
    require(audit["loads"] == int(mode == "disk") and audit["generate_calls"] == 0, "Unexpected load/generation count")
    expected_ops = inspected["operation_lengths"] if mode == "replay" else []
    require(audit["prefill_lengths"] == expected_ops, "Unexpected prefix recomputation")
    require(audit["readouts"] == [{"start_offset": 0 if mode == "full" else m,
        "input_tokens": m + q if mode == "full" else q, "label_token_ids": raw["label_token_ids"],
        "capture": raw["full_probability_sha256"] is not None}], "Expected exactly one native decision forward")


def summarize(root):
    protocol = guard(root)
    dataset = json.loads((root / "dataset.json").read_text())
    oracle = json.loads((root / "oracle.json").read_text())
    prep, evaluated, timed = [json.loads((root / (mode + ".json")).read_text())
                             for mode in ("prepare", "evaluate", "timing")]
    pinned = json.loads((root / "model_record.json").read_text())
    require(prep["record"] == pinned and pinned["model"] == MODEL and pinned["revision"] == REVISION,
            "Results do not identify the frozen Tacit checkpoint")
    identity = prep["identity"]
    expected_files = sorted([{k: f[k] for k in ("name", "bytes", "sha256")} for f in pinned["files"]],
                            key=lambda f: f["name"])
    require(identity["model_files"] == expected_files, "Runtime did not load the pinned model files")
    encoded = json.dumps(expected_files, sort_keys=True, separators=(",", ":"), allow_nan=False)
    require(identity["model_files_sha256"] == hashlib.sha256(encoded.encode()).hexdigest(), "Model digest mismatch")
    require(identity["backend_source_sha256"] == protocol["source_sha256"]["storage_bridge/mlx_backend.py"]
            and identity["dtype_policy"] == "native" and identity["prefill_chunk_size"] == 512
            and identity["parameter_dtypes"] == ["mlx.core.bfloat16"] and identity["kv_quantization"] is None,
            "Unexpected runtime/dtype/numerical policy")
    cases = {case["id"]: case for case in dataset["cases"]}
    require(len(cases) == 48 and set(cases) == set(oracle["cases"]), "Wrong fixed case set")
    require(len({value["pid"] for value in (prep, evaluated, timed)}) == 3, "Phases were not separate processes")
    for result, mode in ((prep, "prepare"), (evaluated, "evaluate"), (timed, "timing")):
        require(result["mode"] == mode and result["protocol_sha256"] == digest(root / "protocol.json"), "Protocol mismatch")
        require(result["source_sha256"] == protocol["source_sha256"], "Source mismatch")
        require(result["dataset_sha256"] == protocol["frozen_files"]["dataset.json"], "Dataset mismatch")
        require(result["record"] == prep["record"] and result["identity"] == prep["identity"], "Model/runtime changed")
    for result in (evaluated, timed):
        require(result["prepare_sha256"] == digest(root / "prepare.json") and result["prepare_pid"] == prep["pid"], "Preparation lineage mismatch")
        require(result["process_reopen_verified"] is True, "Missing reopen check")
        integrity = result["payload_integrity"]
        require(integrity["unchanged"] is True and integrity["before"] == integrity["after"], "Payload changed")
    require(timed["evaluate_pid"] == evaluated["pid"] and timed["evaluate_sha256"] == digest(root / "evaluate.json"), "Timing reference mismatch")
    expected_memories = {m["id"] for m in dataset["memories"]} | {"empty/v1"}
    memory_specs = {m["id"]: m for m in dataset["memories"]}
    memory_specs["empty/v1"] = {"state_text": "", "tenant_id": "empty", "version": "v1"}
    prepared = {m["memory_id"]: m for m in prep["memories"]}
    require(set(prepared) == expected_memories, "Incomplete prepared states")
    for mid, item in prepared.items():
        spec, info = memory_specs[mid], item["inspect"]
        require(info["state_text"] == spec["state_text"] and info["inactive_tensor_bytes"] == 0,
                "Prepared content differs from frozen SOP")
        manifest = info["manifest"]
        require(manifest["tenant_id"] == spec["tenant_id"] and manifest["version"] == spec["version"]
                and manifest["base_identity"] == identity, "Prepared state identity differs")
        require(manifest["execution_policy"]["sources"] == {
            name: protocol["source_sha256"]["decision_memory/" + name]
            for name in ("core.py", "prompt.py", "readout.py")}, "Reader policy source binding differs")
        require(manifest["readout_identity"]["source_sha256"] == protocol["source_sha256"]["decision_memory/readout.py"],
                "Native readout source differs")
        prompt_identity = manifest["prompt_identity"]
        require(prompt_identity["prompt_source_model"] == MODEL and prompt_identity["prompt_source_revision"] == REVISION
                and prompt_identity["upstream_prompt_sha256"] == protocol["source_sha256"]["decision_models/reference/tacit_decision.py"],
                "Trained prompt provenance differs")
        require(item["payloads"] and sum(item["inspect"]["operation_lengths"]) == len(item["inspect"]["token_ids"]), "Missing prefix/snapshot evidence")
        for path, receipt in item["payloads"].items():
            require(digest(root / path) == receipt["sha256"] and (root / path).stat().st_size == receipt["bytes"], "Current payload differs")
        for result in (evaluated, timed):
            require(result["payload_integrity"]["before"][mid] == item["payloads"], "Payload lineage differs")
            reopened = result["inspect"][mid]
            require(all(reopened[k] == item["inspect"][k] for k in
                        ("snapshot_id", "token_ids", "operation_lengths", "state_text", "manifest")), "Reopened state differs")
    checks = {row["kind"]: row for row in evaluated["protections"]}
    require(set(checks) == {"tenant", "version", "tamper"}, "Protection coverage incomplete")
    for kind, check in checks.items():
        require(check["rejected"] is True and check["exception"]["type"] == (
            "DecisionStateUnavailable" if kind == "tamper" else "DecisionIdentityMismatch"), "Wrong protection failure")
    plan = accuracy_plan(dataset)
    require(protocol["accuracy_plan"] == plan and len(evaluated["rows"]) == len(plan), "Accuracy plan incomplete")
    metrics = {rotation: {condition: [] for condition in CONDITIONS} for rotation in range(4)}
    answers, selected, parity_rows = {}, {}, []
    for row, step in zip(evaluated["rows"], plan):
        require(all(row[key] == value for key, value in step.items()), "Accuracy execution order changed")
        require(list(row["answers"]) == step["order"], "Actual call order differs")
        case, rotation = cases[row["case_id"]], dataset["rotations"][row["rotation"]]
        for condition, value in row["answers"].items():
            raw = value["answer"]
            p = validate_answer(raw, case, rotation, condition, evaluated["inspect"])
            mid = "empty/v1" if condition == "no_memory" else (
                case["swapped_memory_id"] if condition == "disk_swapped" else case["memory_id"])
            validate_execution(value, evaluated["inspect"][mid])
            require(value["memory_metrics"] is None, "Accuracy peak is not fair timing evidence")
            audit = row["prompt_audits"][condition]
            require(audit["compiled_prefix_equals_native_prompt_prefix"] is True and
                    audit["native_prompt_tokens"] == raw["state_offset"]
                    and re.fullmatch(r"[0-9a-f]{64}", audit["native_prompt_tokens_sha256"]) is not None,
                    "Prompt parity failed")
            if row["rotation"] > 0 or condition not in ("fresh_full", "disk_correct"):
                require(all(raw[k] is None for k in ("full_probability_sha256", "full_probability_dtype", "full_probability_shape")),
                        "Unplanned probability capture")
            target = oracle["cases"][case["id"]]["expected_index"]
            metrics[row["rotation"]][condition].append({"probabilities": p, "expected_index": target,
                                                       "predicted_index": rotation[raw["index"]],
                                                       "case_id": case["id"], "category": case["category"]})
            answers[case["id"], row["rotation"], condition] = p
            selected[case["id"], row["rotation"], condition] = rotation[raw["index"]]
        if row["rotation"] == 0:
            parity = row["parity"]
            replay = parity["fresh_replay"]["answer"]
            validate_answer(replay, case, rotation, "fresh_replay", evaluated["inspect"])
            validate_execution(parity["fresh_replay"], evaluated["inspect"][case["memory_id"]])
            correct, fresh = [row["answers"][key]["answer"] for key in ("disk_correct", "fresh_full")]
            for raw in (correct, fresh, replay):
                require(isinstance(raw["full_probability_sha256"], str)
                        and re.fullmatch(r"[0-9a-f]{64}", raw["full_probability_sha256"]) is not None
                        and raw["full_probability_dtype"] == "float32-little-endian"
                        and raw["full_probability_shape"] == [pinned["config"]["vocab_size"]],
                        "Missing full vocabulary capture")
            require(correct["full_probability_sha256"] == replay["full_probability_sha256"]
                    and correct["full_probability_shape"] == replay["full_probability_shape"]
                    and correct["full_probability_dtype"] == replay["full_probability_dtype"]
                    and parity["disk_replay_full_vocabulary_equal"] is True
                    and parity["replay_max_abs_logprob_difference"] == 0, "Replay equivalence failed")
            require(parity["full_once_equal"] == (correct["full_probability_sha256"] == fresh["full_probability_sha256"]), "Full-forward parity claim unsupported")
            parity_rows.append(parity)
        else:
            require(row["parity"] is None, "Unexpected diagnostic parity selection")

    main_metrics = {condition: probability_metrics(rows) for condition, rows in metrics[0].items()}
    by_category = {condition: {category: probability_metrics([r for r in rows if r["category"] == category])
                               for category in sorted({r["category"] for r in rows})}
                   for condition, rows in metrics[0].items()}
    swapped = [{"probabilities": row["probabilities"],
                "predicted_index": row["predicted_index"],
                "expected_index": oracle["cases"][row["case_id"]]["swapped_expected_index"]}
               for row in metrics[0]["disk_swapped"]]
    sensitivity = {}
    for condition in CONDITIONS:
        variations, changes = [], 0
        for cid in cases:
            base = answers[cid, 0, condition]
            for rotation in range(1, 4):
                other = answers[cid, rotation, condition]
                variations.append(sum(abs(a-b) for a, b in zip(base, other)) / 2)
                changes += selected[cid, 0, condition] != selected[cid, rotation, condition]
        sensitivity[condition] = {"comparisons": 144, "argmax_changes": changes,
                                  "total_variation": stats(variations),
                                  "by_rotation": {str(r): probability_metrics(metrics[r][condition]) for r in range(4)}}
    updates = {}
    for condition in CONDITIONS:
        pairs = []
        for case in dataset["cases"]:
            if case["version"] != "v1" or case["category"] not in ("rule_update", "dependent_update", "relationship_update"):
                continue
            other_id = case["id"].replace("-v1-", "-v2-")
            require(case["question"] == cases[other_id]["question"], "Update question changed")
            before, after = answers[case["id"], 0, condition], answers[other_id, 0, condition]
            y0, y1 = [oracle["cases"][cid]["expected_index"] for cid in (case["id"], other_id)]
            require(y0 != y1, "Update intervention does not change target")
            pick = lambda p: max(range(4), key=p.__getitem__)
            pairs.append({"before_case": case["id"], "after_case": other_id,
                          "before_correct": pick(before) == y0, "after_correct": pick(after) == y1,
                          "both_correct": pick(before) == y0 and pick(after) == y1,
                          "prediction_changed": pick(before) != pick(after),
                          "distribution_unchanged": before == after})
        updates[condition] = {"pairs": len(pairs), "both_correct": sum(p["both_correct"] for p in pairs), "details": pairs}

    tplan = timing_plan(dataset)
    require(protocol["timing_plan"] == tplan and len(timed["rows"]) == len(tplan), "Timing plan incomplete")
    require(len(timed["warmups"]) == 18, "Unequal/missing excluded warmups")
    require({(r["memory_id"], r["condition"]) for r in timed["warmups"]} ==
            {(mid, condition) for mid in expected_memories - {"empty/v1"}
             for condition in ("fresh_full", "disk_correct", "no_memory")}, "Warmup coverage differs")
    for warmup in timed["warmups"]:
        case = {"memory_id": warmup["memory_id"], "options": dataset["options"]}
        validate_answer(warmup["answer"], case, dataset["rotations"][0], warmup["condition"], timed["inspect"])
        require(warmup["memory_metrics"] is None and warmup["execution_audit"] is None, "Warmup contaminated timing scope")
    samples = {condition: [] for condition in ("fresh_full", "disk_correct", "no_memory")}
    peaks = {condition: [] for condition in samples}
    reference = {row["case_id"]: row for row in evaluated["rows"] if row["rotation"] == 0}
    mismatches = []
    for row, step in zip(timed["rows"], tplan):
        require(all(row[k] == v for k, v in step.items()) and list(row["answers"]) == step["order"], "Timing order changed")
        for condition, value in row["answers"].items():
            validate_answer(value["answer"], cases[row["case_id"]], dataset["rotations"][0], condition, timed["inspect"])
            expected = reference[row["case_id"]]["answers"][condition]["answer"]
            match = answer_signature(value["answer"]) == answer_signature(expected)
            require(value["matches_evaluation"] == match, "Timing output match flag false")
            if not match:
                mismatches.append({"case_id": row["case_id"], "repetition": row["repetition"], "condition": condition})
            memory = value["memory_metrics"]
            require(value["execution_audit"] is None, "Instrumentation contaminated timing")
            require(memory["reset_peak"] is True and memory["peak_bytes"] >= max(memory["active_before_bytes"], memory["active_after_bytes"]), "Invalid allocation peak")
            require(value["answer"]["full_probability_sha256"] is None, "Probability capture contaminated timing")
            samples[condition].append(value["seconds_api"]); peaks[condition].append(memory["peak_bytes"])
    return {"schema": "decision-memory-summary-v1", "audit_passed": True,
            "counts": {"cases": 48, "accuracy_calls": 768, "same_schedule_parity_calls": 48, "timing_calls": 432},
            "main_order": main_metrics, "by_category": by_category,
            "swapped_scored_against_swapped_policy": probability_metrics(swapped),
            "label_order_diagnostics": sensitivity, "version_interventions": updates,
            "same_schedule_exact_full_vocabulary": len(parity_rows),
            "one_forward_exact_full_vocabulary": sum(p["full_once_equal"] for p in parity_rows),
            "one_forward_max_abs_logprob_difference": max(p["full_once_max_abs_logprob_difference"] for p in parity_rows),
            "timing_seconds": {c: stats(v) for c, v in samples.items()},
            "mlx_peak_bytes": {c: stats(v) for c, v in peaks.items()},
            "fresh_over_disk_total_time_ratio": (sum(samples["fresh_full"]) / sum(samples["disk_correct"])) if not mismatches else None,
            "ratio_valid": not mismatches,
            "timing_output_mismatches": mismatches, "timing_equivalence_passed": not mismatches,
            "compile_seconds": {mid: item["compile_and_save_seconds"] for mid, item in prepared.items()},
            "payload_bytes": {mid: sum(p["bytes"] for p in item["payloads"].values()) for mid, item in prepared.items()},
            "limits": ["Synthetic routing facts, not a public industrial benchmark or safety validation.",
                       "ECE is descriptive on 48 correlated cases; probabilities are not proven calibrated.",
                       "No held-out tuning or favorable option-order selection; all rotations retained.",
                       "Native context remains bounded; disk saves prefill but restored KV consumes live memory.",
                       "Fresh controls reuse pretokenized prefix IDs; only the explicit prompt audit retokenizes full history.",
                       "MLX allocation measurements are not OS RAM; disk reads may hit the filesystem cache.",
                       "Unrecorded fact tests omission only, not an implemented remember-disabled API."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    result = summarize(args.root.resolve(strict=True))
    write_json(args.root / "summary.json", result)
    print(json.dumps({"audit_passed": result["audit_passed"], "main_order": result["main_order"],
                      "timing_seconds": result["timing_seconds"], "timing_equivalence_passed": result["timing_equivalence_passed"]}))


if __name__ == "__main__":
    main()
