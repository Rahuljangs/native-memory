"""CPU plan/selection/remapping checks; never import MLX or execute a model."""
import copy
import itertools
from pathlib import Path
import unittest
from unittest.mock import patch

from .fixtures import build_dataset
from .protocol import (BASELINE, CANDIDATES, RAW_FAST, accuracy_plan, canonical_answer,
                       methods, option_order, parity_ids, select_candidate, store_key, timing_plan)


class ProtocolAudit(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        all_data, cls.oracle = build_dataset()
        cls.parts = {phase: {"cases": [c for c in all_data["cases"] if c["split"] == phase],
                            "memories": [m for m in all_data["memories"] if m["split"] == phase]}
                     for phase in ("development", "holdout")}

    def test_prespecified_counts_and_no_case_selection_from_labels(self):
        d = accuracy_plan(self.parts["development"], "development")
        h = accuracy_plan(self.parts["holdout"], "holdout")
        self.assertEqual(sum(len(r["order"]) for r in d), 480)
        self.assertEqual(sum(len(r["order"]) for r in h), 912)
        self.assertEqual(len(parity_ids(self.parts["holdout"])), 18)
        self.assertEqual(sum(len(r["order"]) for r in timing_plan(self.parts["holdout"])), 1344)
        changed = copy.deepcopy(self.parts["holdout"])
        for c in changed["cases"]:
            c["question"] = "different words"
            c["options"] = ["w", "x", "y", "z"]
        self.assertEqual(accuracy_plan(changed, "holdout"), h)
        self.assertEqual(parity_ids(changed), parity_ids(self.parts["holdout"]))

    def test_mirrored_timing_orders_and_bounded_position_imbalance(self):
        plan = timing_plan(self.parts["holdout"])
        names = list(plan[0]["order"])
        for a, b in zip(plan[::2], plan[1::2]):
            self.assertEqual(a["case_id"], b["case_id"])
            self.assertEqual(a["order"], list(reversed(b["order"])))
            self.assertEqual(set(a["order"]), set(names))
            for name in names:
                self.assertEqual(a["order"].index(name) + b["order"].index(name), 6)
        for name in names:
            counts = [sum(r["order"].index(name) == position for r in plan) for position in range(7)]
            self.assertEqual(sum(counts), 192)
            self.assertEqual(counts, counts[::-1])
            self.assertLessEqual(max(counts) - min(counts), 2)

    def test_parity_samples_default_counterfactual_and_unknown_each_domain(self):
        cases = {c["id"]: c for c in self.parts["holdout"]["cases"]}
        selected = parity_ids(self.parts["holdout"])
        self.assertEqual(len(selected), len(set(selected)))
        for i in range(0, len(selected), 3):
            first, counterfactual, unknown = [cases[cid] for cid in selected[i:i+3]]
            self.assertEqual(len({c["domain"] for c in (first, counterfactual, unknown)}), 1)
            self.assertNotIn("counterfactual", first["category"])
            self.assertIn("counterfactual", counterfactual["category"])
            self.assertTrue(self.oracle["cases"][unknown["id"]]["is_unknown"])

    def test_canonical_order_invariant_across_external_permutations_and_rotations(self):
        options = ["zeta", "UNKNOWN", "alpha", "Beta"]
        cfg = {**RAW_FAST, "ordering": "sorted"}
        expected = sorted(options)
        for permutation in itertools.permutations(options):
            for rotation in range(4):
                order = option_order(permutation, cfg, rotation)
                self.assertEqual([permutation[i] for i in order], expected)
                answer = {"probabilities": [.1, .2, .3, .4], "index": 3}
                canonical = canonical_answer(answer, order)
                self.assertEqual(permutation[canonical["predicted_index"]], expected[3])
                self.assertEqual(dict(zip(permutation, canonical["probabilities"])), dict(zip(expected, answer["probabilities"])))

    def test_input_rotation_preserves_semantics_and_displayed_tie_selection(self):
        options = ["a", "b", "c", "d"]
        for rotation in range(4):
            order = option_order(options, BASELINE, rotation)
            self.assertEqual(canonical_answer({"probabilities":[.25]*4,"index":0}, order)["predicted_index"], rotation)

    def test_candidate_selection_lexicographic_and_baseline_eligible(self):
        metrics = {name: {"correct":10,"nll":1.,"mean_memory_tokens":100} for name in CANDIDATES}
        self.assertEqual(select_candidate(metrics), "baseline")
        metrics["materialized_sorted"]["correct"] = 11
        self.assertEqual(select_candidate(metrics), "materialized_sorted")
        metrics["canonical_sorted"].update(correct=11,nll=.8)
        self.assertEqual(select_candidate(metrics), "canonical_sorted")
        metrics["raw_input"].update(correct=11,nll=.8,mean_memory_tokens=90)
        self.assertEqual(select_candidate(metrics), "raw_input")
        bad = dict(metrics); bad["holdout_winner"] = metrics["raw_input"]
        with self.assertRaises(ValueError): select_candidate(bad)

    def test_choose_reads_development_evidence_only(self):
        from . import report
        metrics = {name:{"correct":10,"nll":1.,"mean_memory_tokens":100} for name in methods("development")}
        visited = []
        def checksum(path):
            visited.append(Path(path).name)
            if "holdout" in str(path): raise AssertionError("Selection touched held-out evidence")
            return "a"*64
        with patch.object(report, "audit_phase", return_value={"metrics":metrics}) as audit, \
             patch.object(report,"digest",side_effect=checksum):
            selected = report.choose(Path("unused_cpu_fixture"))
        audit.assert_called_once_with(Path("unused_cpu_fixture"), "development")
        self.assertEqual(set(visited), {"development_evaluate.json", "development_oracle.json"})
        self.assertFalse(selected["holdout_labels_used"])
        self.assertEqual(selected["selected"], "baseline")

    def test_mode_and_order_do_not_duplicate_the_same_persisted_prefix(self):
        a = {**RAW_FAST, "ordering":"input", "mode":"disk"}
        b = {**RAW_FAST, "ordering":"sorted", "mode":"full"}
        self.assertEqual(store_key(a),store_key(b))
        self.assertNotEqual(store_key(BASELINE),store_key(a))
        self.assertNotEqual(store_key(a),store_key({**a, "integrity":"session"}))

    def test_session_candidate_has_independent_always_rechecked_control(self):
        for candidate in CANDIDATES:
            cfg = methods("holdout", candidate)
            self.assertEqual(cfg["optimized_recheck"], {**cfg["optimized"], "integrity":"always"})
            self.assertEqual(cfg["fresh_optimized"], {**cfg["optimized"], "mode":"full", "integrity":"always"})
            for name in ("baseline", "head_only", "raw_fast"):
                self.assertEqual(cfg[name]["integrity"], "always")
            if candidate != "baseline":
                self.assertEqual(cfg["optimized"]["integrity"], "session")

    def test_capture_auditor_rejects_missing_or_unrequested_vocabulary_evidence(self):
        from .report import validate_capture
        good = {"full_probability_sha256":"a"*64, "full_probability_shape":[151936]}
        validate_capture(good,True,151936)
        for malformed in ({**good,"full_probability_sha256":"bad"},
                          {**good,"full_probability_shape":[4]},
                          {"full_probability_sha256":None,"full_probability_shape":None}):
            with self.assertRaises(ValueError): validate_capture(malformed,True,151936)
        with self.assertRaises(ValueError): validate_capture(good,False,151936)

    def test_prepared_auditor_binds_text_tokens_ledger_and_manifest(self):
        from .report import validate_prepared_store
        info={"snapshot_id":"fixed","state_text":"source","token_ids":[1,2],
              "operation_lengths":[2],"manifest":{"reader":"fixed"},"inactive_tensor_bytes":0}
        row={"inspect":copy.deepcopy(info),"receipt":{"compiled":True,"snapshot_id":"fixed",
             "memory_tokens":2,"operation_lengths":[2]}}
        validate_prepared_store(row,copy.deepcopy(info),"source",[1,2],{"reader":"fixed"})
        for field,value in (("state_text","other"),("token_ids",[1,3]),("operation_lengths",[1,1]),
                            ("manifest",{"reader":"other"}),("inactive_tensor_bytes",1),("snapshot_id","other")):
            altered=copy.deepcopy(info);altered[field]=value
            with self.assertRaises(ValueError):
                validate_prepared_store(row,altered,"source",[1,2],{"reader":"fixed"})


if __name__ == "__main__":
    unittest.main()
