"""CPU-only independent fixture/metric/plan audits; no checkpoint load."""
from __future__ import annotations

from collections import Counter
import copy
import json
import math
from pathlib import Path
import unittest

from decision_memory_benchmark.fixtures import build_dataset
from decision_memory_benchmark.protocol import (accuracy_plan, canonical_probabilities,
    probability_metrics, timing_plan)
from decision_memory_benchmark.report import validate_answer, stats


class FixtureAudit(unittest.TestCase):
    def setUp(self):
        self.dataset, self.oracle = build_dataset()

    def test_deterministic_serializable_and_no_oracle_fields(self):
        self.assertEqual(build_dataset(), (self.dataset, self.oracle))
        self.assertEqual(json.loads(json.dumps(self.dataset)), self.dataset)
        def walk(value):
            if isinstance(value, dict):
                for key, child in value.items():
                    self.assertNotIn(key, {"expected_index", "expected_support_ids", "lookup_key", "swapped_expected_index"})
                    walk(child)
            elif isinstance(value, list):
                for child in value:
                    walk(child)
        walk(self.dataset)
        self.assertEqual(len(self.dataset["cases"]), 48)
        self.assertEqual(Counter(row["expected_index"] == 3 for row in self.oracle["cases"].values()), {False: 36, True: 12})

    def test_independent_event_replay_and_swaps(self):
        memories = {m["id"]: m for m in self.dataset["memories"]}
        cells = {"Lumen": 0, "Nacre": 1, "Vela": 2}
        for case in self.dataset["cases"]:
            record = self.oracle["cases"][case["id"]]
            self.assertIn(record["lookup_key"], case["question"])
            for mid, target_name in ((case["memory_id"], "expected_index"),
                                     (case["swapped_memory_id"], "swapped_expected_index")):
                active = {}
                for event in memories[mid]["events"]:
                    active[event["key"]] = event
                    self.assertIn("[" + event["id"] + "]", memories[mid]["state_text"])
                key, path = record["lookup_key"], []
                for _ in range(4):
                    if key not in active:
                        answer = 3; break
                    event = active[key]; path.append(event["id"])
                    if event["kind"] == "route":
                        answer = cells[event["value"]]; break
                    key = event["value"]
                else:
                    self.fail("Unexpected cycle/depth")
                self.assertEqual(answer, record[target_name])
                if target_name == "expected_index":
                    self.assertEqual(path, record["expected_support_ids"])
            if record["expected_index"] < 3:
                self.assertNotEqual(record["expected_index"], record["swapped_expected_index"])

    def test_update_counterfactuals_and_unrecorded_fact(self):
        cases = {c["id"]: c for c in self.dataset["cases"]}
        changes = []
        for case in cases.values():
            if case["version"] != "v1":
                continue
            other = cases[case["id"].replace("-v1-", "-v2-")]
            self.assertEqual(case["question"], other["question"])
            changed = self.oracle["cases"][case["id"]]["expected_index"] != self.oracle["cases"][other["id"]]["expected_index"]
            self.assertEqual(changed, case["category"] in {"rule_update", "dependent_update", "relationship_update"})
            changes.append(changed)
        self.assertEqual(sum(changes), 9)
        text = self.oracle["unrecorded_event"]["text"]
        self.assertFalse(any(text in m["state_text"] for m in self.dataset["memories"]))
        self.assertEqual(len({m["state_text"] for m in self.dataset["memories"]}), 6)

    def test_frozen_plan_counts_position_and_pair_balance(self):
        plan = accuracy_plan(self.dataset)
        self.assertEqual(len(plan), 192)
        self.assertEqual([r["rotation"] for r in plan[:48]], [0] * 48)
        for rotation in self.dataset["rotations"]:
            self.assertEqual(sorted(rotation), list(range(4)))
        for semantic in range(4):
            self.assertEqual(sorted(p.index(semantic) for p in self.dataset["rotations"]), list(range(4)))
        plan = timing_plan(self.dataset)
        self.assertEqual(len(plan), 144)
        self.assertEqual(sum(r["order"].index("fresh_full") < r["order"].index("disk_correct") for r in plan), 72)
        for case in self.dataset["cases"]:
            rows = [r for r in plan if r["case_id"] == case["id"]]
            for condition in ("fresh_full", "disk_correct", "no_memory"):
                self.assertEqual(sorted(r["order"].index(condition) for r in rows), [0, 1, 2])


class MetricAudit(unittest.TestCase):
    def test_proper_scoring_rules_and_mean_nll(self):
        rows = [{"probabilities": [.25] * 4, "expected_index": y} for y in range(4)]
        got = probability_metrics(rows)
        self.assertAlmostEqual(got["nll"], math.log(4))
        self.assertAlmostEqual(got["brier_unhalved"], .75)
        self.assertEqual(got["accuracy"], .25)
        self.assertEqual(got["ece_10_equal_width"], 0)
        self.assertEqual(got["ece_bins"][2]["count"], 4)
        perfect = probability_metrics([{"probabilities": [1, 0, 0, 0], "expected_index": 0}])
        self.assertEqual((perfect["nll"], perfect["brier_unhalved"], perfect["ece_10_equal_width"]), (0, 0, 0))
        impossible = probability_metrics([{"probabilities": [1, 0, 0, 0], "expected_index": 1}])
        self.assertTrue(impossible["nll_infinite"])
        self.assertIsNone(impossible["nll"])
        self.assertEqual(impossible["brier_unhalved"], 2)

    def test_rejects_malformed_distributions_and_unpermutes(self):
        self.assertEqual(canonical_probabilities({"probabilities": [.1, .2, .3, .4]}, [2, 3, 0, 1]), [.3, .4, .1, .2])
        for values in ([.1] * 4, [float("nan"), 0, 0, 1], [-.1, .1, 0, 1], [1]):
            with self.assertRaises(ValueError):
                probability_metrics([{"probabilities": values, "expected_index": 0}])
        with self.assertRaises(ValueError):
            stats([])
        # The first displayed label wins a tie, not the first semantic option.
        tied = probability_metrics([{"probabilities": [.25] * 4, "expected_index": 2, "predicted_index": 2}])
        self.assertEqual(tied["accuracy"], 1)

    def test_answer_validator_enforces_native_resources_and_no_memory_full(self):
        options = ["one", "two", "three", "unknown"]
        case = {"options": options, "memory_id": "t/v1", "swapped_memory_id": "u/v1"}
        inspected = {mid: {"token_ids": [1, 2], "snapshot_id": mid} for mid in ("t/v1", "u/v1", "empty/v1")}
        raw = {"answer": "one", "index": 0, "options": options, "labels": list("ABCD"),
               "label_token_ids": [10, 11, 12, 13], "label_logits": [0.] * 4,
               "probabilities": [.25] * 4, "label_mass": .5, "generated_tokens": 0,
               "snapshot_id": "empty/v1", "memory_tokens": 2, "input_suffix_tokens": 3,
               "state_offset": 5, "mode": "full", "processed_tokens": 5}
        validate_answer(raw, case, list(range(4)), "no_memory", inspected)
        for key, value in (("mode", "disk"), ("processed_tokens", 3), ("snapshot_id", "t/v1"),
                           ("generated_tokens", 1), ("index", 1), ("label_token_ids", [10] * 4)):
            changed = copy.deepcopy(raw); changed[key] = value
            with self.assertRaises(ValueError, msg=key):
                validate_answer(changed, case, list(range(4)), "no_memory", inspected)


if __name__ == "__main__":
    unittest.main()
