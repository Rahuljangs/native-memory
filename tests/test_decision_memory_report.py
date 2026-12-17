"""Exercise the complete CPU auditor with constructed evidence and corruptions.

Synthetic evidence here tests the auditor, never stands in for model results.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision_memory_benchmark.fixtures import build_dataset
from decision_memory_benchmark.protocol import MODEL, REVISION, accuracy_plan, timing_plan
from decision_memory_benchmark.report import summarize
from decision_memory_benchmark.run import digest, sources, write_json


def fake_run(root):
    dataset, oracle = build_dataset()
    hashes = sources()
    record = {"model": MODEL, "revision": REVISION, "config": {"vocab_size": 100},
              "files": [{"name": "model.safetensors", "bytes": 1, "sha256": "a" * 64}]}
    identity = {"model_files": record["files"],
                "model_files_sha256": hashlib.sha256(json.dumps(record["files"], sort_keys=True, separators=(",", ":")).encode()).hexdigest(),
                "backend_source_sha256": hashes["storage_bridge/mlx_backend.py"],
                "dtype_policy": "native", "prefill_chunk_size": 512,
                "parameter_dtypes": ["mlx.core.bfloat16"], "kv_quantization": None}
    for name, value in (("dataset", dataset), ("oracle", oracle), ("model_record", record)):
        write_json(root / (name + ".json"), value)
    protocol = {"source_sha256": hashes, "frozen_files": {"dataset.json": digest(root / "dataset.json")},
                "accuracy_plan": accuracy_plan(dataset), "timing_plan": timing_plan(dataset)}
    write_json(root / "protocol.json", protocol)
    common = {"record": record, "identity": identity, "source_sha256": hashes,
              "dataset_sha256": digest(root / "dataset.json"), "protocol_sha256": digest(root / "protocol.json")}
    specs = dataset["memories"] + [{"id": "empty/v1", "state_text": "", "tenant_id": "empty", "version": "v1"}]
    inspected, prepared, payloads = {}, [], {}
    for spec in specs:
        mid = spec["id"]
        file = root / "stores" / mid / "fake.safetensors"
        file.parent.mkdir(parents=True); file.write_bytes(mid.encode())
        payloads[mid] = {str(file.relative_to(root)): {"sha256": digest(file), "bytes": file.stat().st_size}}
        info = {"snapshot_id": mid, "state_text": spec["state_text"], "token_ids": [1, 2],
                "operation_lengths": [2], "inactive_tensor_bytes": 0,
                "manifest": {"tenant_id": spec["tenant_id"], "version": spec["version"], "base_identity": identity,
                             "execution_policy": {"sources": {n: hashes["decision_memory/" + n] for n in ("core.py", "prompt.py", "readout.py")}},
                             "readout_identity": {"source_sha256": hashes["decision_memory/readout.py"]},
                             "prompt_identity": {"prompt_source_model": MODEL, "prompt_source_revision": REVISION,
                                                 "upstream_prompt_sha256": hashes["decision_models/reference/tacit_decision.py"]}}}
        inspected[mid] = info
        prepared.append({"memory_id": mid, "inspect": info, "payloads": payloads[mid], "compile_and_save_seconds": 1})
    prep = {**common, "mode": "prepare", "pid": 101, "memories": prepared}
    write_json(root / "prepare.json", prep)
    reopened = {**common, "prepare_pid": 101, "prepare_sha256": digest(root / "prepare.json"),
                "process_reopen_verified": True, "inspect": inspected,
                "payload_integrity": {"before": payloads, "after": payloads, "unchanged": True}}
    cases = {c["id"]: c for c in dataset["cases"]}

    def answer(case, condition, rotation, capture=False, timed=False, warmup=False):
        mode = "replay" if condition == "fresh_replay" else ("full" if condition in ("fresh_full", "no_memory") else "disk")
        mid = "empty/v1" if condition == "no_memory" else (case["swapped_memory_id"] if condition == "disk_swapped" else case["memory_id"])
        target = 3 if condition == "no_memory" or warmup else oracle["cases"][case["id"]]["swapped_expected_index" if condition == "disk_swapped" else "expected_index"]
        logits = [2. if semantic == target else 0. for semantic in rotation]
        total = sum(math.exp(x) for x in logits)
        index = rotation.index(target)
        opts = [case["options"][i] for i in rotation]
        raw = {"answer": opts[index], "index": index, "options": opts, "labels": list("ABCD"),
               "label_token_ids": [10, 11, 12, 13], "label_logits": logits,
               "probabilities": [math.exp(x) / total for x in logits], "label_mass": .8,
               "snapshot_id": mid, "memory_tokens": 2, "input_suffix_tokens": 3,
               "processed_tokens": 3 if mode == "disk" else 5, "state_offset": 5,
               "generated_tokens": 0, "mode": mode, "full_probability_sha256": "a" * 64 if capture else None,
               "full_probability_dtype": "float32-little-endian" if capture else None,
               "full_probability_shape": [100] if capture else None}
        audit = {"loads": int(mode == "disk"), "prefill_lengths": [2] if mode == "replay" else [], "generate_calls": 0,
                 "readouts": [{"start_offset": 0 if mode == "full" else 2,
                               "input_tokens": 5 if mode == "full" else 3,
                               "label_token_ids": [10, 11, 12, 13], "capture": capture}]}
        return {"answer": raw, "seconds_api": .1, "execution_audit": None if timed or warmup else audit,
                "memory_metrics": {"active_before_bytes": 100, "active_after_bytes": 100, "peak_bytes": 120,
                                   "reset_peak": True} if timed else None}

    rows = []
    for step in protocol["accuracy_plan"]:
        case, rot = cases[step["case_id"]], dataset["rotations"][step["rotation"]]
        values = {c: answer(case, c, rot, step["rotation"] == 0 and c in ("disk_correct", "fresh_full")) for c in step["order"]}
        parity = {"fresh_replay": answer(case, "fresh_replay", rot, True),
                  "disk_replay_full_vocabulary_equal": True, "full_once_equal": True,
                  "full_once_max_abs_logprob_difference": 0, "replay_max_abs_logprob_difference": 0} if step["rotation"] == 0 else None
        rows.append({**step, "answers": values, "parity": parity,
                     "prompt_audits": {c: {"compiled_prefix_equals_native_prompt_prefix": True,
                                            "native_prompt_tokens": 5, "native_prompt_tokens_sha256": "b" * 64} for c in step["order"]}})
    protections = [{"kind": k, "rejected": True, "exception": {"type": "DecisionStateUnavailable" if k == "tamper" else "DecisionIdentityMismatch"}}
                   for k in ("tenant", "version", "tamper")]
    evaluated = {**reopened, "mode": "evaluate", "pid": 102, "rows": rows, "protections": protections}
    write_json(root / "evaluate.json", evaluated)
    timing_rows = []
    for step in protocol["timing_plan"]:
        values = {c: {**answer(cases[step["case_id"]], c, [0, 1, 2, 3], timed=True), "matches_evaluation": True} for c in step["order"]}
        timing_rows.append({**step, "answers": values})
    warmups = []
    for spec in dataset["memories"]:
        for condition in ("fresh_full", "disk_correct", "no_memory"):
            case = {"memory_id": spec["id"], "options": dataset["options"]}
            warmups.append({"memory_id": spec["id"], "condition": condition,
                            **answer(case, condition, [0, 1, 2, 3], warmup=True)})
    timed = {**reopened, "mode": "timing", "pid": 103, "rows": timing_rows, "warmups": warmups,
             "evaluate_pid": 102, "evaluate_sha256": digest(root / "evaluate.json")}
    write_json(root / "timing.json", timed)
    return protocol


class CompleteReportAudit(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.protocol = fake_run(self.root)
        self.patch = patch("decision_memory_benchmark.report.guard", return_value=self.protocol)
        self.patch.start(); self.addCleanup(self.patch.stop)

    def test_complete_evidence_scores_without_gpu(self):
        result = summarize(self.root)
        self.assertTrue(result["audit_passed"])
        self.assertEqual(result["main_order"]["disk_correct"]["correct"], 48)
        self.assertEqual(result["main_order"]["no_memory"]["correct"], 12)
        self.assertEqual(result["main_order"]["disk_swapped"]["correct"], 12)
        self.assertEqual(result["swapped_scored_against_swapped_policy"]["correct"], 48)
        self.assertEqual(result["version_interventions"]["disk_correct"]["both_correct"], 9)
        self.assertEqual(result["same_schedule_exact_full_vocabulary"], 48)
        self.assertTrue(result["ratio_valid"])

    def test_bad_provenance_missing_rows_and_false_parity_rejected(self):
        original = json.loads((self.root / "evaluate.json").read_text())
        mutations = [lambda d: d["rows"].pop(),
                     lambda d: d["record"].update(revision="wrong"),
                     lambda d: d["rows"][0]["parity"].update(disk_replay_full_vocabulary_equal=False),
                     lambda d: d["rows"][0]["answers"]["disk_correct"]["execution_audit"].update(loads=0),
                     lambda d: d["inspect"]["factory_amber/v1"].update(state_text="substituted")]
        for mutate in mutations:
            changed = copy.deepcopy(original); mutate(changed)
            write_json(self.root / "evaluate.json", changed)
            timing = json.loads((self.root / "timing.json").read_text())
            timing["evaluate_sha256"] = digest(self.root / "evaluate.json")
            write_json(self.root / "timing.json", timing)
            with self.assertRaises(ValueError):
                summarize(self.root)

    def test_timing_mismatch_is_retained_but_cannot_support_ratio(self):
        timing = json.loads((self.root / "timing.json").read_text())
        value = timing["rows"][0]["answers"]["disk_correct"]
        value["answer"]["label_mass"] = .7
        value["matches_evaluation"] = False
        write_json(self.root / "timing.json", timing)
        result = summarize(self.root)
        self.assertFalse(result["timing_equivalence_passed"])
        self.assertFalse(result["ratio_valid"])
        self.assertIsNone(result["fresh_over_disk_total_time_ratio"])
        self.assertEqual(len(result["timing_output_mismatches"]), 1)


if __name__ == "__main__":
    unittest.main()
