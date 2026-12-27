"""Malformed-probe parity regressions for actual persisted JSON and .nmem."""
from copy import deepcopy
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attachable_memory import MemoryFile
from attachable_memory.revalidation import ProcedureMemory
from json_memory import JsonProcedureMemory


class ProbeParityTests(unittest.TestCase):
    def test_both_backends_reject_malformed_probes_without_replacing_good_receipt(self):
        with tempfile.TemporaryDirectory() as directory, MemoryFile(Path(directory) / "p.nmem") as memory:
            stores = [ProcedureMemory(memory), JsonProcedureMemory(Path(directory) / "p.json")]
            valid = {"id": "p", "input": {}, "expected": None,
                     "observation": {"accepted": True, "result": None}}
            malformed = [[], [valid, valid], [{**valid, "observation": {"accepted": True}}],
                         [{**valid, "observation": {"accepted": 1, "result": None}}],
                         [{**valid, "id": ""}], [{**valid, "extra": "unrecognized"}]]
            for store in stores:
                store.set_environment("library", {"version": "1"})
                store.install("null-returning", {"source": "null-result"}, ["library"])
                ticket = store.capture("null-returning", input_scope={"query": 1}, validator="v1")
                original = store.record(ticket, [deepcopy(valid)])
                self.assertTrue(original["reuse"])
                for probes in malformed:
                    with self.subTest(store=type(store).__name__, probes=probes), self.assertRaises(ValueError):
                        store.record(ticket, deepcopy(probes))
                    self.assertEqual(store.lookup(ticket), original)

    def test_explicit_null_and_failed_observations_have_identical_persisted_receipts(self):
        with tempfile.TemporaryDirectory() as directory, MemoryFile(Path(directory) / "p.nmem") as memory:
            stores = [ProcedureMemory(memory), JsonProcedureMemory(Path(directory) / "p.json")]
            for store in stores:
                store.set_environment("library", {"version": "1"})
                store.install("null-returning", {"source": "null-result"}, ["library"])
            for observation, reuse in [({"accepted": True, "result": None}, True),
                                        ({"accepted": False, "error": {"type": "ValueError"}}, False)]:
                receipts = []
                for store in stores:
                    ticket = store.capture("null-returning", input_scope={"query": 1}, validator="v1")
                    receipt = store.record(ticket, [{"id": "p", "input": {}, "expected": None, "observation": observation}])
                    self.assertIs(receipt["reuse"], reuse)
                    self.assertEqual(store.lookup(ticket), receipt)
                    receipts.append(receipt)
                self.assertEqual(*receipts)


if __name__ == "__main__":
    unittest.main()
