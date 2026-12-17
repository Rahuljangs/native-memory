"""CPU-only plans, true tokenizer lengths, and complete-auditor tamper tests.

Synthetic report evidence is never model evidence. The existing CPU factory is
adapted to this experiment's exact coverage to exercise the independent report.
"""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from .fixtures import build_dataset, TARGETS
from .protocol import CONDITIONS, accuracy_plan, timing_plan
from .report import summarize
from .run import ROOT, digest, sources, write_json


def cpu_dataset():
    from decision_memory.prompt import MODEL_REVISION
    local = ROOT / "decision_models/.hf-cache/hub/models--morriszjm--Tacit-4B/snapshots" / MODEL_REVISION
    if not (local / "tokenizer.json").is_file():
        raise unittest.SkipTest("Length audit requires the pinned Tacit-4B tokenizer")
    try:
        from transformers import AutoTokenizer
    except ImportError:
        raise unittest.SkipTest("Length audit requires transformers")
    tok = AutoTokenizer.from_pretrained(str(local), local_files_only=True, trust_remote_code=False)
    return build_dataset(tok)


def fake_run(root, dataset, oracle):
    spec = importlib.util.spec_from_file_location("cpu_factory", ROOT / "tests/test_decision_memory_report.py")
    factory = importlib.util.module_from_spec(spec); spec.loader.exec_module(factory)
    with patch.object(factory, "build_dataset", return_value=(dataset, oracle)), \
         patch.object(factory, "accuracy_plan", accuracy_plan), patch.object(factory, "timing_plan", timing_plan), \
         patch.object(factory, "sources", sources):
        protocol = factory.fake_run(root)
    protocol["schema"] = "decision-length-protocol-v1"
    write_json(root / "protocol.json", protocol)
    prep, evaluated, timed = [json.loads((root / (name + ".json")).read_text()) for name in ("prepare", "evaluate", "timing")]
    lengths = {m["id"]: m["prefix_tokens"] for m in dataset["memories"]}; lengths["empty/v1"] = 53
    def update_info(mid, info):
        m = lengths[mid]
        info["token_ids"] = [1] * m
        info["operation_lengths"] = [512] * (m // 512) + ([m % 512] if m % 512 else [])
    for item in prep["memories"]:
        mid = item["memory_id"]; update_info(mid, item["inspect"])
        item.update(construction_seconds=.1, compile_peak_mlx_bytes=200)
        item["receipt"] = {"compiled": True, "snapshot_id": mid, "memory_tokens": lengths[mid],
                           "operation_lengths": item["inspect"]["operation_lengths"]}
    for result in (evaluated, timed):
        for mid, info in result["inspect"].items():
            update_info(mid, info)
    def answer(value):
        raw = value["answer"]; m = lengths[raw["snapshot_id"]]; q = raw["input_suffix_tokens"]
        raw.update(memory_tokens=m, state_offset=m+q, processed_tokens=q if raw["mode"] == "disk" else m+q)
        if value["execution_audit"] is not None:
            a = value["execution_audit"]
            a["prefill_lengths"] = evaluated["inspect"][raw["snapshot_id"]]["operation_lengths"] if raw["mode"] == "replay" else []
            a["readouts"][0].update(start_offset=0 if raw["mode"] == "full" else m,
                                     input_tokens=m+q if raw["mode"] == "full" else q)
    for row in evaluated["rows"]:
        for condition, value in row["answers"].items():
            answer(value); row["prompt_audits"][condition]["native_prompt_tokens"] = value["answer"]["state_offset"]
        answer(row["parity"]["fresh_replay"])
    for row in timed["rows"]:
        for value in row["answers"].values():
            answer(value)
    for w in timed["warmups"]:
        answer(w)
    for result in (prep, evaluated, timed):
        result.update(schema="decision-memory-scaling-results-v1", disk_budget_per_store=2*1024**3,
                      protocol_sha256=digest(root / "protocol.json"))
    write_json(root / "prepare.json", prep)
    for result in (evaluated, timed):
        result["prepare_sha256"] = digest(root / "prepare.json")
    write_json(root / "evaluate.json", evaluated)
    timed["evaluate_sha256"] = digest(root / "evaluate.json")
    write_json(root / "timing.json", timed)
    return protocol


class ScalingAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.dataset, cls.oracle = cpu_dataset()

    def test_actual_tokenizer_lengths_and_balanced_plans(self):
        self.assertEqual([m["target_prefix_tokens"] for m in self.dataset["memories"]], list(TARGETS))
        for m in self.dataset["memories"]:
            self.assertLessEqual(m["prefix_tokens"], m["target_prefix_tokens"])
            self.assertGreaterEqual(m["prefix_tokens"], m["target_prefix_tokens"] - 32)
        self.assertEqual(len(accuracy_plan(self.dataset)), 12)
        timing = timing_plan(self.dataset); self.assertEqual(len(timing), 36)
        for case in self.dataset["cases"]:
            orders = [r["order"] for r in timing if r["case_id"] == case["id"]]
            for c in CONDITIONS:
                self.assertEqual(sorted(o.index(c) for o in orders), [0, 1, 2])
        for q in range(4):
            self.assertEqual(len({self.dataset["cases"][i+q]["question"] for i in (0, 4, 8)}), 1)

    def make_run(self):
        temp = tempfile.TemporaryDirectory(); self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        protocol = fake_run(root, copy.deepcopy(self.dataset), copy.deepcopy(self.oracle))
        self.enterContext(patch("decision_memory_scaling.report.guard", return_value=protocol))
        return root

    def test_complete_report(self):
        result = summarize(self.make_run())
        self.assertTrue(result["audit_passed"])
        self.assertEqual(result["counts"]["timing_calls"], 108)
        for length in result["by_length"].values():
            self.assertEqual(length["accuracy"]["disk_correct"]["correct"], 4)
            self.assertEqual(length["timing_seconds"]["disk_correct"]["n"], 12)

    def mutate(self, path, fn):
        value = json.loads(path.read_text()); fn(value); write_json(path, value)

    def test_rejects_timing_output_substitution(self):
        root = self.make_run()
        self.mutate(root / "timing.json", lambda d: d["rows"][0]["answers"]["disk_correct"]["answer"].update(label_mass=.5))
        with self.assertRaisesRegex(ValueError, "Timed output"):
            summarize(root)

    def test_rejects_different_prefill_and_missing_case(self):
        root = self.make_run()
        self.mutate(root / "evaluate.json", lambda d: d["rows"][0]["parity"]["fresh_replay"]["execution_audit"].update(prefill_lengths=[1]))
        self.mutate(root / "timing.json", lambda d: d.update(evaluate_sha256=digest(root / "evaluate.json")))
        with self.assertRaisesRegex(ValueError, "prefix recomputation"):
            summarize(root)

    def test_rejects_changed_payload_and_model(self):
        root = self.make_run()
        payload = next((root / "stores").rglob("*.safetensors")); payload.write_bytes(b"wrong")
        with self.assertRaisesRegex(ValueError, "Payload hash"):
            summarize(root)

    def test_rejects_nonfinite_timing(self):
        root = self.make_run()
        self.mutate(root / "timing.json", lambda d: d["rows"][0]["answers"]["disk_correct"].update(seconds_api=-1))
        with self.assertRaisesRegex(ValueError, "Invalid measurements"):
            summarize(root)


if __name__ == "__main__":
    unittest.main()
