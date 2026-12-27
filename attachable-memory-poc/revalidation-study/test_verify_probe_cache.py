"""Tamper checks on copies in memory; never edits frozen receipts or runs tools."""
from copy import deepcopy
from pathlib import Path
import unittest
from unittest.mock import patch

import verify_probe_cache as verifier


ROOT = Path(__file__).resolve().parent


class ProbeCacheAuditTests(unittest.TestCase):
    def setUp(self):
        self.path = ROOT / "evidence/probe-cache/results.json"
        if not self.path.is_file():
            self.skipTest("Completed cache-control receipts are required")
        self.result = verifier.read(self.path)

    def audit_tamper(self, mutate):
        copied = deepcopy(self.result)
        mutate(copied)
        real_read = verifier.read
        with patch.object(verifier, "read", side_effect=lambda p: copied if Path(p) == self.path else real_read(p)):
            result = verifier.verify(ROOT, True)
        self.assertFalse(result["passed"])
        self.assertTrue(result["errors"])

    def first(self, data):
        return data["datasets"]["main"]["strategies"]["nearest_1"]["rows"][0]

    def test_complete_evidence(self):
        result = verifier.verify(ROOT, True)
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual(result["rows_verified"], 916)
        self.assertEqual(result["lifecycle_ledgers_verified"], 144)

    def test_false_free_first_observation(self):
        self.audit_tamper(lambda data: self.first(data).__setitem__("new_probe_calls", 0))

    def test_wrong_exact_probe_binding(self):
        self.audit_tamper(lambda data: self.first(data)["used_probes"][0].__setitem__("key", "different-input"))

    def test_fabricated_cache_hit(self):
        self.audit_tamper(lambda data: self.first(data)["cache_reads"][0].__setitem__("hit", True))

    def test_fabricated_native_parity(self):
        self.audit_tamper(lambda data: self.first(data).__setitem__("native_receipt_sha256", "0" * 64))

    def test_unfrozen_query_order(self):
        def swap(data):
            rows = data["datasets"]["main"]["strategies"]["nearest_1"]["rows"]
            rows[0], rows[1] = rows[1], rows[0]
        self.audit_tamper(swap)

    def test_stale_environment_hits(self):
        def alter(data):
            records = data["datasets"]["main"]["strategies"]["full_nearest"]["lifecycle"]
            record = next(r for r in records if r["scenario"] == "restored_environment")
            record["probe_hits"] = 1
        self.audit_tamper(alter)

    def test_hidden_lookup_cost(self):
        def alter(data):
            summary = data["datasets"]["stress"]["strategies"]["full_nearest"]["summary"]
            summary["cache_lookup_calls"] -= 1
        self.audit_tamper(alter)

    def test_changed_logical_decision(self):
        self.audit_tamper(lambda data: self.first(data).__setitem__("reuse", not self.first(data)["reuse"]))


if __name__ == "__main__":
    unittest.main()
