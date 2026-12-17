"""CPU checks for the opt-in label-only result and inherited state contract."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision_memory import (DecisionMemory, DecisionIdentityMismatch,
                             DecisionStateUnavailable, DecisionFinalizationError,
                             DecisionCapacityError)
from decision_memory_fast import SelectedLabelMemory, SelectedReadout
from tests.test_decision_memory import Backend, Reader


class SelectedReader(Reader):
    def forward(self, backend, state, token_ids, labels, capture_logprobs=False):
        assert capture_logprobs is False
        result = super().forward(backend, state, token_ids, labels, False)
        return SelectedReadout(result.label_logits)


class SelectedLabelMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.backend = Backend()
        self.reader = SelectedReader()
        self.memory = self.open()
        self.question = "Which action applies?"
        self.options = ["release", "hold", "retest", "UNKNOWN"]

    def open(self, **kwargs):
        return SelectedLabelMemory(kwargs.pop("backend", self.backend), self.tmp.name,
                                   kwargs.pop("budget", 2_000_000), tenant_id=kwargs.pop("tenant", "factory"),
                                   version=kwargs.pop("version", "v1"), readout=kwargs.pop("reader", self.reader), **kwargs)

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def seed(self):
        self.memory.compile("UNIQUE_SOP: Missing inspection means hold.\n" * 20)

    def entry(self):
        return self.memory.store.find_session(self.memory.identity, self.memory.session_id)

    def test_optional_mass_and_no_full_capture_are_explicit(self):
        self.seed()
        result = self.memory.decide(self.question, self.options)
        self.assertIsNone(result.label_mass)
        self.assertIsNone(result.full_logprobs)
        self.assertFalse(result.label_mass_available)
        self.assertEqual(result.vocabulary_projection, "selected_rows")
        self.assertEqual(result.generated_tokens, 0)
        self.assertAlmostEqual(sum(result.probabilities), 1)
        json.dumps(asdict(result), allow_nan=False)
        loads = self.backend.loads
        with self.assertRaises(ValueError):
            self.memory.decide(self.question, self.options, capture_logprobs=True)
        with self.assertRaises(ValueError):
            self.memory.decide_fresh(self.question, self.options, capture_logprobs=True)
        with self.assertRaises(TypeError):
            self.memory.decide(self.question, self.options, capture_logprobs=1)
        self.assertEqual(self.backend.loads, loads)

    def test_same_operation_replay_and_fresh_control_preserve_contract(self):
        self.seed()
        disk = self.memory.decide(self.question, self.options)
        replay = self.memory.decide_fresh(self.question, self.options, mode="replay")
        self.assertEqual(disk.label_logits, replay.label_logits)
        self.assertEqual(disk.probabilities, replay.probabilities)
        self.assertEqual(disk.state_offset, disk.memory_tokens + disk.input_suffix_tokens)
        self.assertEqual(disk.processed_tokens, disk.input_suffix_tokens)
        self.assertEqual(replay.processed_tokens, replay.state_offset)
        self.backend.calls.clear()
        full = self.memory.decide_fresh(self.question, self.options, mode="full")
        self.assertEqual([c[0] for c in self.backend.calls], ["readout"])
        self.assertEqual(full.processed_tokens, full.state_offset)
        self.assertNotEqual(full.label_logits, disk.label_logits)  # operation-sensitive oracle

    def test_same_oracle_logits_give_same_probabilities_as_full_head_reference(self):
        self.seed()
        fast = self.memory.decide(self.question, self.options)
        with tempfile.TemporaryDirectory() as other:
            with DecisionMemory(self.backend, other, 2_000_000, tenant_id="factory", version="v1", readout=Reader()) as baseline:
                baseline.compile(self.memory.inspect()["state_text"])
                self.assertEqual(baseline.inspect()["token_ids"], self.memory.inspect()["token_ids"])
                full = baseline.decide(self.question, self.options)
        self.assertEqual(fast.label_logits, full.label_logits)
        self.assertEqual(fast.probabilities, full.probabilities)
        self.assertEqual(fast.answer, full.answer)
        self.assertIsNone(fast.label_mass)
        self.assertIsNotNone(full.label_mass)

    def test_query_only_one_restore_and_no_snapshot_mutation(self):
        self.seed()
        entry = self.entry(); original = entry.path.read_bytes()
        self.backend.tokenizer.encoded.clear()
        self.backend.calls.clear()
        before = self.memory.inspect()
        self.memory.decide(self.question, self.options)
        self.assertEqual(self.backend.loads, 1)
        self.assertEqual(self.reader.calls, 1)
        self.assertEqual([c[0] for c in self.backend.calls], ["readout"])
        self.assertTrue(all("UNIQUE_SOP" not in text for text in self.backend.tokenizer.encoded))
        self.assertEqual(entry.path.read_bytes(), original)
        self.assertEqual(before["snapshot_id"], self.memory.inspect()["snapshot_id"])
        self.assertEqual(self.memory.inspect()["inactive_tensor_bytes"], 0)

    def test_reopen_and_distinct_old_reader_identity(self):
        self.seed()
        expected = self.memory.decide(self.question, self.options)
        path = self.entry().path; original = path.read_bytes()
        self.memory.close()
        with self.assertRaises(DecisionIdentityMismatch):
            DecisionMemory(self.backend, self.tmp.name, 0, tenant_id="factory", version="v1", readout=Reader())
        self.assertEqual(path.read_bytes(), original)
        self.backend, self.reader = Backend(), SelectedReader()
        self.memory = self.open()
        self.assertEqual(self.memory.decide(self.question, self.options), expected)
        identity = self.memory.inspect()["manifest"]["readout_identity"]
        self.assertEqual(identity["schema"], "selected-label-memory-reader-v1")
        self.assertEqual(set(identity["execution_policy"]["sources"]), {"core.py", "readout.py", "cleanup.py"})

    def test_tenant_version_and_smaller_budget_preserve_payload(self):
        self.seed()
        path = self.entry().path; original = path.read_bytes()
        self.memory.close()
        for kw in ({"tenant": "other", "budget": 0}, {"version": "v2"}):
            with self.assertRaises(DecisionIdentityMismatch):
                self.open(**kw)
            self.assertEqual(path.read_bytes(), original)
        with self.assertRaises(DecisionCapacityError):
            self.open(budget=0)
        self.assertEqual(path.read_bytes(), original)
        self.memory = self.open()

    def test_corrupt_payload_never_skips_verification(self):
        self.seed()
        self.entry().path.write_bytes(b"broken")
        with self.assertRaises(DecisionStateUnavailable):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.reader.calls, 0)

    def test_new_implementation_source_guard_and_delegate_drift(self):
        self.seed()
        with patch("decision_memory_fast.readout.execution_policy", return_value={"changed": True}):
            with self.assertRaises(DecisionIdentityMismatch):
                self.memory.decide(self.question, self.options)
        self.reader.identity["reader"] = "changed"
        with self.assertRaises(DecisionIdentityMismatch):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.backend.loads, 0)

    def test_failure_misalignment_nan_and_identity_drift_discard_branch(self):
        self.seed()
        path = self.entry().path; original = path.read_bytes()
        for attr in ("fail", "bad_offset", "nonfinite"):
            setattr(self.reader, attr, True)
            with self.assertRaises((RuntimeError, ValueError)):
                self.memory.decide(self.question, self.options)
            setattr(self.reader, attr, False)
            self.assertEqual(path.read_bytes(), original)
        self.reader.drift = True
        with self.assertRaises(DecisionIdentityMismatch):
            self.memory.decide(self.question, self.options)
        self.assertEqual(path.read_bytes(), original)

    def test_cleanup_failure_keeps_original_semantics(self):
        self.backend.cleanup_error = True
        with self.assertRaises(DecisionFinalizationError) as caught:
            self.memory.compile("policy")
        self.assertEqual(caught.exception.committed_snapshot_id, self.memory.inspect()["snapshot_id"])
        with self.assertRaises(DecisionFinalizationError) as caught:
            self.memory.decide(self.question, self.options)
        self.assertIsNone(caught.exception.committed_snapshot_id)

    def test_empty_memory_and_limit_preflight(self):
        self.memory.compile("")
        result = self.memory.decide(self.question, self.options)
        self.assertEqual(result.generated_tokens, 0)
        loads = self.backend.loads
        with self.assertRaises(DecisionCapacityError):
            self.memory.decide("X" * 600, self.options)
        self.assertEqual(self.backend.loads, loads)

    def test_refcount_policy_is_explicit_identity_and_preserves_answers(self):
        self.seed()
        expected = self.memory.decide(self.question, self.options)
        self.memory.close()
        with self.assertRaises(DecisionIdentityMismatch):
            self.open(cleanup_policy="refcount")
        with tempfile.TemporaryDirectory() as directory:
            with patch("decision_memory_fast.core.release_refcount") as cleanup:
                with SelectedLabelMemory(self.backend, directory, 2_000_000, tenant_id="factory", version="v1",
                                         readout=SelectedReader(), cleanup_policy="refcount") as memory:
                    memory.compile("UNIQUE_SOP: Missing inspection means hold.\n" * 20)
                    actual = memory.decide(self.question, self.options)
                    self.assertEqual(actual.label_logits, expected.label_logits)
                    self.assertEqual(actual.probabilities, expected.probabilities)
                    self.assertEqual(memory.inspect()["manifest"]["readout_identity"]["cleanup_policy"], "refcount")
                    self.assertEqual(cleanup.call_count, 2)
        self.memory = self.open()

    def test_refcount_cleanup_error_exposes_compile_receipt(self):
        self.memory.close()
        with tempfile.TemporaryDirectory() as directory:
            with patch("decision_memory_fast.core.release_refcount", side_effect=RuntimeError("cleanup failed")):
                with SelectedLabelMemory(self.backend, directory, 2_000_000, tenant_id="factory", version="v1",
                                         readout=SelectedReader(), cleanup_policy="refcount") as memory:
                    with self.assertRaises(DecisionFinalizationError) as caught:
                        memory.compile("policy")
                    self.assertEqual(caught.exception.committed_snapshot_id, memory.inspect()["snapshot_id"])
        self.memory = self.open()


if __name__ == "__main__":
    unittest.main()
