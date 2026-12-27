"""Tamper tests on temporary copies of real completed evidence; no target calls."""
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import verify_selection as verifier


HERE = Path(__file__).resolve().parent


@contextmanager
def copied_evidence():
    with tempfile.TemporaryDirectory(prefix="selection-verifier-test-") as temporary:
        root = Path(temporary) / "revalidation-study"
        evidence = root / "evidence"
        evidence.mkdir(parents=True)
        shutil.copy2(HERE / "library_manifest.json", root / "library_manifest.json")
        for name in ("selection-freeze.json", "selection-run-protocol.json", "selection.json"):
            shutil.copy2(HERE / "evidence" / name, evidence / name)
        for name in ("old-grid", "target-grid"):
            shutil.copytree(HERE / "evidence" / name, evidence / name)
        yield root


def alter(path, mutation):
    value = json.loads(path.read_text())
    mutation(value)
    path.write_text(json.dumps(value, indent=2) + "\n")


class ReceiptTamperTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not (HERE / "evidence" / "selection.json").is_file():
            raise unittest.SkipTest("Real completed selection evidence is not available")

    def assertRejected(self, mutation, expected_message):
        with copied_evidence() as root:
            alter(root / "evidence" / "selection.json", mutation)
            result = verifier.verify(root)
            self.assertFalse(result["passed"])
            self.assertTrue(any(expected_message in message for message in result["errors"]), result["errors"])

    def test_actual_completed_evidence_passes(self):
        result = verifier.verify(HERE)
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual((result["raw_operations_verified"], result["curve_rows_verified"], result["primary_rows_verified"]),
                         (960, 480, 360))

    def test_summary_tampering_rejected(self):
        def change(value):
            value["summary"]["selective"]["unsafe_reuse"] += 1
        self.assertRejected(change, "Primary aggregate differs")

    def test_missing_budget_curve_row_rejected(self):
        self.assertRejected(lambda value: value["curves"].pop(), "All-budget curve coverage differs")

    def test_fold_family_leakage_rejected(self):
        def change(value):
            fold = value["folds"][0]
            fold["tuning"]["nearest"]["training_libraries"].append(fold["held_out_library"])
        self.assertRejected(change, "Fold training families/losses/choices differ")

    def test_chosen_budget_tampering_rejected(self):
        def change(value):
            current = value["folds"][0]["tuning"]["nearest"]["chosen_budget"]
            value["folds"][0]["tuning"]["nearest"]["chosen_budget"] = 6 if current != 6 else 1
        self.assertRejected(change, "Fold training families/losses/choices differ")

    def test_exact_scope_tampering_rejected(self):
        def change(value):
            row = next(r for r in value["primary"] if r["policy"] == "selective")
            row["input_scope"]["input_sha256"] = "0" * 64
        self.assertRejected(change, "Primary selection/receipt/metric differs")

    def test_uncharged_probe_tampering_rejected(self):
        def change(value):
            row = next(r for r in value["primary"] if r["policy"] == "selective")
            row["probe_calls"] = 0
        self.assertRejected(change, "Primary selection/receipt/metric differs")

    def test_json_parity_hash_tampering_rejected(self):
        def change(value):
            value["curves"][0]["json_receipt_sha256"] = "f" * 64
        self.assertRejected(change, "Curve selection/receipt/metric differs")

    def test_duplicate_primary_row_rejected(self):
        self.assertRejected(lambda value: value["primary"].append(value["primary"][0]), "Duplicate result key")

    def test_raw_evaluator_score_independently_recomputed(self):
        with copied_evidence() as root:
            def change(value):
                row = value["rows"][0]
                row["evaluation"]["correct"] = not row["evaluation"]["correct"]
            alter(root / "evidence" / "target-grid" / "pandas.json", change)
            result = verifier.verify(root)
            self.assertFalse(result["passed"])
            self.assertTrue(any("Raw scoring differs" in message for message in result["errors"]), result["errors"])

    def test_missing_result_field_rejected_even_for_failed_observation(self):
        with copied_evidence() as root:
            def change(value):
                row = next(r for r in value["rows"] if not r["observation"]["accepted"])
                row["observation"].pop("result")
            alter(root / "evidence" / "target-grid" / "pandas.json", change)
            result = verifier.verify(root)
            self.assertFalse(result["passed"])
            self.assertTrue(any("lacks an explicit result" in message for message in result["errors"]), result["errors"])

    def test_missing_result_file_is_incomplete_not_success(self):
        with copied_evidence() as root:
            (root / "evidence" / "selection.json").unlink()
            result = verifier.verify(root)
            self.assertFalse(result["passed"])
            self.assertEqual(result["status"], "incomplete")
            self.assertIn("evidence/selection.json", result["missing"])


class ArchiveTests(unittest.TestCase):
    @contextmanager
    def archive(self):
        with tempfile.TemporaryDirectory(prefix="source-archive-test-") as temporary:
            root = Path(temporary) / "revalidation-study"
            archive = root / "source-archive"
            archive.mkdir(parents=True)
            old = b"# exact historical bytes\n"
            checksum = hashlib.sha256(old).hexdigest()
            original = "src/attachable_memory/revalidation.py"
            current = root.parent / original
            current.parent.mkdir(parents=True)
            current.write_text("# changed current implementation\n")
            relative = "revalidation-study/source-archive/" + checksum + ".py"
            (root.parent / relative).write_bytes(old)
            index = {"schema": "native-memory-source-archive-v1", "entries": [{"original_path": original,
                     "sha256": checksum, "archive_path": relative, "reason": "Test-only source preservation"}]}
            (archive / "index.json").write_text(json.dumps(index))
            yield root, original, checksum, relative

    def test_explicit_hash_checked_historical_resolution(self):
        with self.archive() as (root, original, checksum, relative):
            result = verifier.resolve_source(root, original, checksum)
            self.assertEqual(result["resolution"], "indexed_archive")
            self.assertEqual(result["archive_path"], relative)

    def test_archive_byte_tampering_rejected(self):
        with self.archive() as (root, original, checksum, relative):
            (root.parent / relative).write_text("# different bytes\n")
            with self.assertRaisesRegex(ValueError, "hash/path differs"):
                verifier.resolve_source(root, original, checksum)

    def test_original_path_mismatch_rejected(self):
        with self.archive() as (root, original, checksum, relative):
            alter(root / "source-archive" / "index.json",
                  lambda value: value["entries"][0].update(original_path="unrelated.py"))
            with self.assertRaisesRegex(ValueError, "No unique indexed archive"):
                verifier.resolve_source(root, original, checksum)

    def test_missing_index_does_not_guess_archive_filename(self):
        with self.archive() as (root, original, checksum, relative):
            (root / "source-archive" / "index.json").unlink()
            with self.assertRaisesRegex(ValueError, "no explicit archive"):
                verifier.resolve_source(root, original, checksum)


if __name__ == "__main__":
    unittest.main()
