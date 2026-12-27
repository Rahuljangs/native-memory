from pathlib import Path
import tempfile
import unittest

from paired_host import run_host
from attachable_memory.revalidation import digest


OK = {"accepted": True, "result": 2}
BAD = {"accepted": False, "error": "ValueError"}
WRONG = {"accepted": True, "result": 999}
PROBE = {"id": "p", "input": 1, "expected": 2, "observation": OK}


class PairedHostTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.directory = Path(temp.name)

    def run_cases(self, cases, auto=True):
        return run_host(self.directory, family="example", procedure_id="double",
                        environment={"version": "2.0"}, document={"old": "double-v1"},
                        validator="nearest", cases=cases, auto=auto)

    def test_reopened_marker_prevents_repeat_and_cache_avoids_duplicate_probe(self):
        # Missing fields make any unauthorized reads fail immediately.
        cached = {k: v for k, v in PROBE.items() if k != "observation"}
        rows, controls, stats = self.run_cases([
            {"query": 2, "probes": [PROBE], "first": BAD},
            {"query": 3, "probes": [cached], "first": WRONG, "repeat": OK},
            {"query": 4, "probes": [{**PROBE, "input": -1, "observation": BAD}]},
            {"query": 5, "probes": [cached], "first": OK, "repeat": BAD},
        ])
        self.assertEqual([r["first"] for r in rows], [BAD, WRONG, None, OK])
        self.assertEqual([r["repeat"] for r in rows], [None, OK, None, BAD])
        self.assertEqual([r["retired"] for r in rows], [True, False, False, False])
        self.assertEqual([r["final_retired"] for r in rows], [True, False, False, True])
        self.assertEqual([r["acquisitions"] for r in rows], [1, 0, 1, 0])
        self.assertEqual(stats["cache_lookups"], 4)
        self.assertEqual(stats["cache_puts"], 2)
        self.assertEqual(stats["nmem_bytes"], (self.directory / "memory.nmem").stat().st_size)
        self.assertEqual(stats["json_bytes"], (self.directory / "control.json").stat().st_size)
        self.assertEqual(len({c["id"] for c in controls}), 4)
        for row, control in zip(rows, controls, strict=True):
            self.assertTrue(row["json_match"])
            self.assertEqual(row["reopened_sha256"], digest(control["payload"]))
        self.assertEqual(controls[0]["payload"]["retired_receipt_sha256"], rows[0]["receipt_sha256"])
        self.assertEqual(controls[0]["payload"]["dependencies_sha256"], controls[0]["dependencies_sha256"])

    def test_retention_executes_the_same_failure_twice(self):
        cases = [{"query": 2, "probes": [PROBE], "first": BAD, "repeat": BAD}]
        rows, controls, _ = self.run_cases(cases, auto=False)
        self.assertFalse(rows[0]["final_retired"])
        self.assertEqual(rows[0]["repeat"], BAD)
        self.assertTrue(controls[0]["payload"]["reuse"])
        self.assertEqual(rows[0]["receipt_sha256"], rows[0]["reopened_sha256"])
        with self.assertRaises(FileExistsError):
            self.run_cases(cases)

    def test_distinct_input_scopes_required(self):
        with self.assertRaisesRegex(ValueError, "distinct queries"):
            self.run_cases([{"query": {"a": 3}}, {"query": {"a": 3}}])


if __name__ == "__main__":
    unittest.main()
