import tempfile
from pathlib import Path
import unittest

from attachable_memory import MemoryFile, StaleRevisionError
from attachable_memory.revalidation import ProcedureMemory


class ProcedureMemoryTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.path = Path(self.temp.name)/"procedures.nmem"
        self.file = MemoryFile(self.path)
        self.host = ProcedureMemory(self.file)
        self.host.set_environment("numpy", {"version": "1.26.4"})
        self.host.install("add", {"source": "catalog:add", "old_checks": [3]}, ["numpy"])

    def tearDown(self):
        self.file.close()
        self.temp.cleanup()

    def ticket(self, **changes):
        return self.host.capture("add", input_scope=changes.get("scope", {"kind": "small-int"}),
                                 validator=changes.get("validator", "nearest-probe-v1"))

    def probes(self, result=3):
        return [{"id": "p1", "input": [1,2], "expected": 3,
                 "observation": {"accepted": True, "result": result, "warnings": []}}]

    def test_receipt_survives_restart_and_unrelated_environment_change(self):
        self.host.record(self.ticket(), self.probes())
        self.host.set_environment("pandas", {"version": "2.0.3"})
        self.assertTrue(self.host.lookup(self.ticket())["reuse"])
        self.file.close()
        self.file = MemoryFile(self.path)
        self.host = ProcedureMemory(self.file)
        self.assertTrue(self.host.lookup(self.ticket())["reuse"])

    def test_relevant_change_and_aba_expire_old_receipt(self):
        self.host.record(self.ticket(), self.probes())
        self.host.set_environment("numpy", {"version": "2.0.2"})
        self.assertIsNone(self.host.lookup(self.ticket()))
        self.host.set_environment("numpy", {"version": "1.26.4"})
        self.assertIsNone(self.host.lookup(self.ticket()))

    def test_stale_validation_cannot_publish_after_mutation(self):
        ticket = self.ticket()
        self.host.set_environment("numpy", {"version": "2.0.2"})
        with self.assertRaises(StaleRevisionError):
            self.host.record(ticket, self.probes())

    def test_scope_and_policy_cannot_borrow_a_receipt(self):
        self.host.record(self.ticket(), self.probes())
        self.assertIsNone(self.host.lookup(self.ticket(scope={"kind": "large-int"})))
        self.assertIsNone(self.host.lookup(self.ticket(validator="different")))

    def test_failed_probes_remain_failed_and_do_not_change_procedure(self):
        before = self.ticket()["procedure"]
        receipt = self.host.record(self.ticket(), self.probes(-253))
        self.assertFalse(receipt["reuse"])
        self.assertEqual(before, self.ticket()["procedure"])
        self.assertEqual(-253, self.host.lookup(self.ticket())["probes"][0]["observation"]["result"])

    def test_empty_or_duplicate_probes_cannot_claim_validation(self):
        with self.assertRaises(ValueError):
            self.host.record(self.ticket(), [])
        with self.assertRaises(ValueError):
            self.host.record(self.ticket(), self.probes()*2)

    def test_reinstall_or_missing_environment_expires_or_blocks(self):
        self.host.record(self.ticket(), self.probes())
        self.host.install("add", {"source": "catalog:updated-add"}, ["numpy"])
        self.assertIsNone(self.host.lookup(self.ticket()))
        self.host.install("new", {"source": "catalog:new"}, ["unobserved"])
        with self.assertRaises(ValueError):
            self.host.capture("new", input_scope={"all": True}, validator="v1")

    def test_missing_result_cannot_validate_null_or_replace_existing_receipt(self):
        ticket = self.ticket()
        before = self.host.record(ticket, self.probes())
        malformed = [{"id": "null", "input": {}, "expected": None, "observation": {"accepted": True}}]
        with self.assertRaisesRegex(ValueError, "explicit result"):
            self.host.record(ticket, malformed)
        self.assertEqual(self.host.lookup(ticket), before)

    def test_explicit_null_result_is_valid_but_rejected_probe_stays_failed(self):
        probe = {"id": "null", "input": {}, "expected": None,
                 "observation": {"accepted": True, "result": None}}
        self.assertTrue(self.host.record(self.ticket(), [probe])["reuse"])
        probe["observation"] = {"accepted": False, "error": {"type": "ValueError"}}
        self.assertFalse(self.host.record(self.ticket(), [probe])["reuse"])

    def test_probe_acceptance_requires_boolean_not_truthy_value(self):
        probe = self.probes()[0]
        probe["observation"]["accepted"] = 1
        with self.assertRaisesRegex(ValueError, "accepted boolean"):
            self.host.record(self.ticket(), [probe])


if __name__ == "__main__":
    unittest.main()
