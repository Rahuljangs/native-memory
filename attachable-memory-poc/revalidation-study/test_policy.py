"""Independent CPU tests for the frozen selector; no library target execution."""
from copy import deepcopy
import unittest

import policy


def old_bank():
    return [{"input": {"x": value}, "result": {"value": value * 2}}
            for value in (0, 1, 10, 100, 1000, 10000)]


class SelectionTests(unittest.TestCase):
    def test_nearest_numeric_input(self):
        bank = old_bank()
        ranking = policy.order({"x": 9}, [r["input"] for r in bank], "nearest")
        self.assertEqual(ranking[0], 2)
        self.assertEqual(set(ranking), set(range(6)))

    def test_nearest_is_invariant_to_bank_order_including_distance_ties(self):
        values = [{"value": s} for s in ("ash", "elm", "fir", "oak", "yew", "bay")]
        query = {"value": "gum"}
        first = [values[i] for i in policy.order(query, values, "nearest")]
        reordered = [values[i] for i in (3, 0, 5, 2, 1, 4)]
        second = [reordered[i] for i in policy.order(query, reordered, "nearest")]
        self.assertEqual(first, second)

    def test_random_is_fixed_positional_permutation(self):
        values = [r["input"] for r in old_bank()]
        first = policy.order({"x": 9}, values, "random")
        second = policy.order({"unrelated_query": "text"}, list(reversed(values)), "random")
        self.assertEqual(first, second)
        self.assertEqual(sorted(first), list(range(6)))

    def test_all_preserves_declared_bank_order(self):
        self.assertEqual(policy.order({"x": 9}, [r["input"] for r in old_bank()], "all"), list(range(6)))

    def test_features_distinguish_numeric_sign_null_bool_and_missing(self):
        self.assertNotEqual(policy.features({"x": 3}), policy.features({"x": -3}))
        self.assertNotEqual(policy.features({"x": True}), policy.features({"x": 1}))
        self.assertNotEqual(policy.features({"x": None}), policy.features({}))

    def test_feature_collisions_do_not_share_exact_query_scope(self):
        first, second = {"value": "oak"}, {"value": "elm"}
        self.assertEqual(policy.features(first), policy.features(second))
        self.assertNotEqual(policy.scope(first, "nearest", 2), policy.scope(second, "nearest", 2))

    def test_scope_canonicalizes_key_order_and_binds_method_budget(self):
        first = policy.scope({"a": 1, "b": 2}, "nearest", 2)
        self.assertEqual(first, policy.scope({"b": 2, "a": 1}, "nearest", 2))
        self.assertNotEqual(first, policy.scope({"a": 1, "b": 2}, "random", 2))
        self.assertNotEqual(first, policy.scope({"a": 1, "b": 2}, "nearest", 4))

    def test_invalid_bank_method_or_budget_rejected_before_observation(self):
        bank = old_bank()
        for invalid_bank in (bank[:5], bank + [bank[0]]):
            with self.assertRaises(ValueError):
                policy.validate({"x": 9}, invalid_bank, lambda _: self.fail("Unexpected target access"), method="nearest", budget=2)
        with self.assertRaises(ValueError):
            policy.validate({"x": 9}, bank, lambda _: self.fail("Unexpected target access"), method="unknown", budget=2)
        with self.assertRaises(ValueError):
            policy.validate({"x": 9}, bank, lambda _: self.fail("Unexpected target access"), method="nearest", budget=3)


class ObservationBoundaryTests(unittest.TestCase):
    def test_exactly_budget_selected_capability_calls(self):
        for budget in policy.BUDGETS:
            with self.subTest(budget=budget):
                bank, observed = old_bank(), []
                def observe(index):
                    observed.append(index)
                    self.assertLessEqual(len(observed), budget)
                    return {"accepted": True, "result": deepcopy(bank[index]["result"])}
                result = policy.validate({"x": 9}, bank, observe, method="nearest", budget=budget)
                self.assertTrue(result["reuse"])
                self.assertEqual(len(observed), budget)
                self.assertEqual(observed, result["ranked_indices"][:budget])
                self.assertEqual(len(result["probes"]), budget)

    def test_first_rejection_stops_all_further_access(self):
        calls = []
        def observe(index):
            calls.append(index)
            self.assertEqual(len(calls), 1)
            return {"accepted": False, "result": None, "error": {"type": "RuntimeError"}}
        result = policy.validate({"x": 9}, old_bank(), observe, method="nearest", budget=6)
        self.assertFalse(result["reuse"])
        self.assertEqual(calls, [2])

    def test_accepted_wrong_probe_stops_at_first_difference(self):
        bank, calls = old_bank(), []
        def observe(index):
            calls.append(index)
            value = bank[index]["result"] if len(calls) == 1 else {"value": -999}
            self.assertLessEqual(len(calls), 2)
            return {"accepted": True, "result": deepcopy(value)}
        result = policy.validate({"x": 9}, bank, observe, method="nearest", budget=6)
        self.assertFalse(result["reuse"])
        self.assertEqual(len(calls), 2)

    def test_new_warnings_versions_and_traces_do_not_reject_matching_result(self):
        bank = old_bank()
        def observe(index):
            return {"accepted": True, "result": deepcopy(bank[index]["result"]),
                    "warnings": [{"type": "FutureWarning", "message": "changed warning"}],
                    "package_versions": {"library": "new"}, "callable_trace": ["different.path"]}
        result = policy.validate({"x": 9}, bank, observe, method="nearest", budget=2)
        self.assertTrue(result["reuse"])
        self.assertEqual(result["probes"][0]["observation"]["package_versions"], {"library": "new"})

    def test_input_metadata_outside_the_input_result_contract_is_not_used(self):
        bank, decorated = old_bank(), old_bank()
        for index, row in enumerate(decorated):
            row.update({"procedure_id": "misleading-" + str(5 - index), "change_class": "unused",
                        "oracle": {"wrong": True}, "private": {"label": False}})
        def run(rows):
            return policy.validate({"x": 9}, rows,
                lambda i: {"accepted": True, "result": deepcopy(rows[i]["result"])},
                method="nearest", budget=2)
        self.assertEqual(run(bank), run(decorated))

    def test_result_receipt_is_a_snapshot(self):
        bank = old_bank()
        original = deepcopy(bank)
        observed = {"accepted": True, "result": deepcopy(bank[2]["result"])}
        result = policy.validate({"x": 9}, bank, lambda _: observed, method="nearest", budget=1)
        self.assertEqual(bank, original)
        observed["result"]["value"] = -999
        bank[2]["result"]["value"] = -888
        bank[2]["input"]["x"] = -777
        self.assertEqual(result["probes"][0]["expected"], {"value": 20})
        self.assertEqual(result["probes"][0]["observation"]["result"], {"value": 20})
        self.assertEqual(result["probes"][0]["input"], {"x": 10})

    def test_normalized_json_key_order_is_irrelevant(self):
        bank = old_bank()
        for row in bank:
            row["result"] = {"a": 1, "b": [2, None]}
        result = policy.validate({"x": 9}, bank,
            lambda _: {"accepted": True, "result": {"b": [2, None], "a": 1}}, method="nearest", budget=1)
        self.assertTrue(result["reuse"])


class BudgetTests(unittest.TestCase):
    def test_loss_counts_risk_abstention_and_actual_probe_calls(self):
        rows = [{"unsafe_reuse": True, "unnecessary_abstention": False, "probe_calls": 2},
                {"unsafe_reuse": False, "unnecessary_abstention": True, "probe_calls": 4}]
        self.assertAlmostEqual(policy.loss(rows), 11.3)

    def test_budget_chooses_declared_tradeoff(self):
        rows = [{"budget": 1, "unsafe_reuse": True, "unnecessary_abstention": False, "probe_calls": 1},
                {"budget": 2, "unsafe_reuse": False, "unnecessary_abstention": True, "probe_calls": 2},
                {"budget": 4, "unsafe_reuse": False, "unnecessary_abstention": False, "probe_calls": 4},
                {"budget": 6, "unsafe_reuse": False, "unnecessary_abstention": False, "probe_calls": 6}]
        budget, scores = policy.choose_budget(rows)
        self.assertEqual(budget, 4)
        self.assertAlmostEqual(scores[4], .2)

    def test_loss_ties_choose_lower_budget(self):
        rows = [{"budget": budget, "unsafe_reuse": False, "unnecessary_abstention": True, "probe_calls": 1}
                for budget in policy.BUDGETS]
        self.assertEqual(policy.choose_budget(rows)[0], 1)

    def test_missing_training_budget_is_rejected(self):
        rows = [{"budget": 1, "unsafe_reuse": False, "unnecessary_abstention": False, "probe_calls": 1}]
        with self.assertRaises(ValueError):
            policy.choose_budget(rows)


if __name__ == "__main__":
    unittest.main()
