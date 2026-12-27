import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

from attachable_memory import MemoryFile, StaleRevisionError
from attachable_memory.retirement import RetiringProcedureMemory
from attachable_memory.revalidation import ProcedureMemory, digest


def probes(result=3):
    return [{"id": "check", "input": [1, 2], "expected": 3,
             "observation": {"accepted": True, "result": result}}]


class RetirementTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / "tools.nmem"
        self.open()
        self.host.set_environment("calc", {"version": 1})
        self.host.install("add", {"source": "add-v1"}, ["calc"])
        self.ticket = self.capture()

    def open(self):
        self.file = MemoryFile(self.path)
        self.addCleanup(self.file.close)
        self.host = RetiringProcedureMemory(self.file)

    def capture(self, scope="a", validator="v1", host=None):
        return (host or self.host).capture("add", input_scope={"input": scope},
                                           validator=validator)

    def test_rejection_survives_reopen_artifact_free_copy_and_new_probes(self):
        receipt = self.host.record(self.ticket, probes())
        refusal = {"accepted": False, "error": {"type": "ValidationError"}}
        self.assertIs(self.host.execute(self.ticket, lambda: refusal), refusal)
        marker = self.host.lookup(self.ticket)
        self.assertTrue(marker["retired"])
        self.assertFalse(marker["reuse"])
        self.assertEqual(marker["reason"], "rejected")
        self.assertEqual(marker["retired_receipt_sha256"], digest(receipt))
        self.file.close()
        self.open()
        self.assertIsNone(self.host.execute(self.capture(), self.fail))
        self.assertEqual(self.host.record(self.capture(), probes()), marker)
        copy = self.file.export(self.path.with_name("data.nmem"), include_artifacts=False)
        with MemoryFile(copy) as exported:
            host = RetiringProcedureMemory(exported)
            self.assertEqual(host.lookup(self.capture(host=host)), marker)

    def test_callback_requires_a_positive_receipt(self):
        self.assertIsNone(self.host.execute(self.ticket, self.fail))
        self.host.record(self.ticket, probes(-1))
        self.assertIsNone(self.host.execute(self.ticket, self.fail))
        with self.assertRaises(ValueError):
            self.host.retire(self.ticket, "nothing ran")

    def test_accepted_wrong_result_is_invisible_until_host_reports_failure(self):
        receipt = self.host.record(self.ticket, probes())
        bad = {"accepted": True, "result": 99}
        self.assertIs(self.host.execute(self.ticket, lambda: bad), bad)
        self.assertEqual(self.host.lookup(self.ticket), receipt)
        marker = self.host.retire(self.ticket, "postcondition")
        self.assertEqual(marker["reason"], "postcondition")
        self.assertEqual(self.host.retire(self.ticket, "another_failure"), marker)
        self.assertIsNone(self.host.execute(self.ticket, self.fail))

    def test_exception_rethrows_and_does_not_persist_its_message(self):
        self.host.record(self.ticket, probes())
        error = ZeroDivisionError("sensitive callback detail")

        def broken():
            raise error

        with self.assertRaises(ZeroDivisionError) as caught:
            self.host.execute(self.ticket, broken)
        self.assertIs(caught.exception, error)
        marker = self.host.lookup(self.ticket)
        self.assertEqual(marker["reason"], "exception")
        self.assertNotIn(str(error), str(marker))
        self.assertIsNone(self.host.execute(self.ticket, self.fail))

    def test_invalid_observation_retires_but_explicit_null_is_valid(self):
        self.host.record(self.ticket, probes())
        success = {"accepted": True, "result": None}
        self.assertEqual(self.host.execute(self.ticket, lambda: success), success)
        for i, response in enumerate((None, {"accepted": 1}, {"accepted": True})):
            with self.subTest(response=response):
                ticket = self.capture(scope=i)
                self.host.record(ticket, probes())
                with self.assertRaises(ValueError):
                    self.host.execute(ticket, lambda: response)
                self.assertEqual(self.host.lookup(ticket)["reason"], "malformed_observation")

    def test_retirement_leaves_other_inputs_validators_and_plain_hosts_alone(self):
        other = [self.capture(scope="b"), self.capture(validator="v2")]
        plain = ProcedureMemory(self.file)
        plain_ticket = self.capture(host=plain)
        plain_receipt = plain.record(plain_ticket, probes())
        for ticket in [self.ticket, *other]:
            self.host.record(ticket, probes())
        self.host.retire(self.ticket, "mismatch")
        self.host.set_environment("other", {"version": 2})
        self.assertTrue(self.host.lookup(self.ticket)["retired"])
        for ticket in other:
            self.assertTrue(self.host.lookup(ticket)["reuse"])
        self.assertEqual(plain.lookup(plain_ticket), plain_receipt)

    def test_new_generation_may_revalidate_even_after_environment_aba(self):
        self.host.record(self.ticket, probes())
        self.host.retire(self.ticket, "rejected")
        self.host.set_environment("calc", {"version": 2})
        self.host.set_environment("calc", {"version": 1})
        with self.assertRaises(StaleRevisionError):
            self.host.lookup(self.ticket)
        self.assertIsNone(self.host.lookup(self.capture()))
        self.assertTrue(self.host.record(self.capture(), probes())["reuse"])
        self.host.retire(self.capture(), "rejected")
        self.host.install("add", {"source": "add-v2"}, ["calc"])
        self.assertIsNone(self.host.lookup(self.capture()))

    def test_in_flight_rejection_cannot_retire_changed_and_restored_source(self):
        self.host.record(self.ticket, probes())

        def race():
            with MemoryFile(self.path) as other:
                writer = RetiringProcedureMemory(other)
                writer.install("add", {"source": "add-v2"}, ["calc"])
                writer.install("add", {"source": "add-v1"}, ["calc"])
                writer.record(self.capture(host=writer), probes())
            return {"accepted": False}

        with self.assertRaises(StaleRevisionError):
            self.host.execute(self.ticket, race)
        self.assertTrue(self.host.lookup(self.capture())["reuse"])

    def test_failure_between_snapshot_and_probe_write_rejects_stale_writer(self):
        self.host.record(self.ticket, probes())
        publish = self.file.put_view_artifact

        def race(*args, **kwargs):
            with MemoryFile(self.path) as other:
                RetiringProcedureMemory(other).retire(self.ticket, "rejected")
            return publish(*args, **kwargs)

        with patch.object(self.file, "put_view_artifact", race):
            with self.assertRaises(StaleRevisionError):
                self.host.record(self.ticket, probes())
        self.assertTrue(self.host.lookup(self.ticket)["retired"])

    def test_cas_retries_unrelated_write_even_after_in_flight_eviction(self):
        self.host.record(self.ticket, probes())
        publish = self.file.compare_and_put
        writes = []

        def race(*args, **kwargs):
            if not writes:
                writes.append(self.file.put("unrelated", 1))
            return publish(*args, **kwargs)

        def evict():
            _, view = self.file.view_snapshot(keys=["other"])
            self.file.put_view_artifact("new", b"data", {}, view, max_entries=1)
            self.assertIsNone(self.host.lookup(self.ticket))
            return {"accepted": False}

        with patch.object(self.file, "compare_and_put", race):
            self.host.execute(self.ticket, evict)
        self.assertTrue(self.host.lookup(self.ticket)["retired"])


if __name__ == "__main__":
    unittest.main()
