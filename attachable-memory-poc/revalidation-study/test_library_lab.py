"""Fast CPU-only tests for fixture and public/evaluator separation."""
from copy import deepcopy
import unittest

from library_lab import load_manifest, public_procedure, validate_manifest
from library_worker import normalize
from verify_library_receipts import verify


class LibraryLabTests(unittest.TestCase):
    def test_frozen_cases_are_disjoint_and_well_formed(self):
        self.assertTrue(validate_manifest(load_manifest()))

    def test_public_projection_has_no_evaluation_or_downstream(self):
        for procedure in load_manifest()["procedures"]:
            public = public_procedure(procedure)
            self.assertEqual(set(public), {"id", "library", "objective", "source", "public_features", "inputs"})
            self.assertEqual(set(public["inputs"]), {"build", "probes"})
            public["inputs"]["build"][0]["_test_mutation"] = True
            self.assertNotIn("_test_mutation", procedure["inputs"]["build"][0])

    def test_input_overlap_fails_validation(self):
        manifest = deepcopy(load_manifest())
        procedure = manifest["procedures"][0]
        procedure["inputs"]["downstream"][0] = procedure["inputs"]["build"][0]
        with self.assertRaises(AssertionError):
            validate_manifest(manifest)

    def test_third_party_oracle_fails_validation(self):
        manifest = deepcopy(load_manifest())
        manifest["procedures"][0]["oracle_source"] = "import numpy\ndef solve(x): return x\n"
        with self.assertRaises(AssertionError):
            validate_manifest(manifest)

    def test_normalization_rejects_implicit_objects(self):
        with self.assertRaises(TypeError):
            normalize(object())
        self.assertEqual(normalize(float("inf")), {"nonfinite_float": "inf"})

    def test_old_grid_receipt_and_oracle_consistency(self):
        summary = verify(__import__("pathlib").Path(__file__).parent / "evidence/old-grid")
        self.assertEqual(summary["rows"], 480)
        self.assertEqual(summary["correct"], 480)

    def test_target_grid_receipt_and_oracle_consistency(self):
        summary = verify(__import__("pathlib").Path(__file__).parent / "evidence/target-grid")
        self.assertEqual(summary["rows"], 480)
        self.assertEqual(summary["correct"] + summary["rejected"] + summary["accepted_wrong"], 480)


if __name__ == "__main__":
    unittest.main()
