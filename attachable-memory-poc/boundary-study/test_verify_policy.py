"""Tamper checks on miniature paired runs with no scientific dependencies."""
from copy import deepcopy
import unittest
from unittest.mock import patch

import experiment
from verify_policy import audit


class AuditTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        good = {"observation": {"accepted": True, "result": 4}}
        error = {"observation": {"accepted": False, "error": "ValueError"}}
        wrong = {"observation": {"accepted": True, "result": 5}}
        target = [good] * 6 + [error, wrong, good]
        cls.unit = {
            "id": "demo/v1/v2/run", "family": "demo", "env": {"version": "2"},
            "proc": {"source": "fixture", "queries": [3, 4, 5]},
            "bank": [{"id": str(i), "input": i + 1, "expected": 4} for i in range(2)],
            "affected": [True, False], "eligible": [6, 7, 8],
            "original": [good] * 9, "target": target, "repeat": target,
        }
        cls.chosen = {"boundary": 1, "nearest": 1, "random": 2}
        with patch.object(experiment, "units", return_value=[cls.unit]):
            rows, cls.controls, storage, shocks = experiment.run_eval({}, cls.chosen)
        cls.results = {"rows": rows, "storage": storage, "transient": shocks}
        counts = audit([cls.unit], cls.chosen, cls.results, cls.controls)
        assert counts["queries"] == 3 and counts["transient_pairs"] == 1

    def test_wrong_answer_and_visible_failure_are_separate(self):
        for index, field, value in ((6, "auto", "rejection"), (7, "first", "correct"),
                                    (7, "auto", "appropriate"), (8, "new", [1])):
            with self.subTest(index=index, field=field):
                data = deepcopy(self.results)
                row = next(r for r in data["rows"] if r["index"] == index and r["arm"] == "boundary")
                row[field] = value
                with self.assertRaisesRegex(ValueError, "Decision"):
                    audit([self.unit], self.chosen, data, self.controls)

    def test_tampered_reopened_or_control_binding(self):
        data = deepcopy(self.results)
        row = next(r for r in data["rows"] if "guarded" in r)
        row["guarded"]["reopened_sha256"] = row["plain"]["receipt_sha256"]
        with self.assertRaisesRegex(ValueError, "Decision"):
            audit([self.unit], self.chosen, data, self.controls)
        controls = deepcopy(self.controls)
        controls[0]["payload"]["retired_receipt_sha256"] = "0" * 64
        with self.assertRaisesRegex(ValueError, "Control"):
            audit([self.unit], self.chosen, self.results, controls)

    def test_cost_and_shock_ledgers(self):
        for key in ("cache_lookups", "cache_puts", "json_bytes", "nmem_bytes"):
            with self.subTest(key=key):
                data = deepcopy(self.results)
                data["storage"][0][key] += 1
                with self.assertRaises(ValueError):
                    audit([self.unit], self.chosen, data, self.controls)
        data = deepcopy(self.results)
        data["transient"][1]["recovered"] = True
        with self.assertRaisesRegex(ValueError, "Transient"):
            audit([self.unit], self.chosen, data, self.controls)
