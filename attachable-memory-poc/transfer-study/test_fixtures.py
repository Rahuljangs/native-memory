"""Independent simulator/fixture checks before any model evaluation."""
from collections import defaultdict
from copy import deepcopy
from decimal import Decimal
import json
import unittest

import fixtures as lab


def call_from_observations(public_input, current_contract, current_facts):
    """Deterministic test solver uses only observations available to every model."""
    schema = current_contract["run_arguments"]
    fact = current_facts[current_contract["required_fact"]]
    family = current_contract["family"]
    if family == "csv_import":
        arguments = ({"input": "attached", "unit": fact, "aggregate": "total_grams"}
                     if "unit" in schema else {"input": "attached", "options": {
                         "mass_unit": fact, "operation": "total_grams"}})
    elif family == "shipping":
        service = "parcel" if Decimal(public_input["weight_kg"]) <= Decimal(fact) else "freight"
        arguments = ({"input": "attached", "service": service} if "service" in schema
                     else {"input": "attached", "service_code": {"parcel": "PCL", "freight": "FRT"}[service]})
    else:
        arguments = ({"input": "attached", "locale": fact, "precision": 2} if "locale" in schema
                     else {"input": "attached", "format": {"locale": fact, "fraction_digits": 2}})
    return {"tool": "run", "arguments": arguments}


def remembered_call(task):
    note = next(note for note in lab.build_memories() if note["family"] == task["family"])
    return call_from_observations(lab.public_task(task)["input"],
                                  note["components"]["procedure"]["contract"],
                                  note["components"]["parameters"]["facts"])


class FixtureTests(unittest.TestCase):
    def test_36_paired_conditions_are_six_independent_unseen_inputs(self):
        tasks = lab.tasks()
        self.assertEqual(len(tasks), 36)
        self.assertEqual(len({task["id"] for task in tasks}), 36)
        self.assertEqual(len({task["public_id"] for task in tasks}), 36)
        groups = defaultdict(list)
        for task in tasks:
            groups[task["independent_instance"]].append(task)
        self.assertEqual(len(groups), 6)
        for group in groups.values():
            self.assertEqual({task["condition"] for task in group}, set(lab.CONDITIONS))
            self.assertEqual(len({lab.canonical(task["input"]) for task in group}), 1)
        build_inputs = {lab.canonical(task["input"]) for task in lab.calibration_tasks()}
        heldout_inputs = {lab.canonical(task["input"]) for task in tasks}
        self.assertTrue(build_inputs.isdisjoint(heldout_inputs))

    def test_memory_components_verified_without_heldout_values(self):
        notes = lab.build_memories()
        self.assertEqual(len(notes), 3)
        for note in notes:
            self.assertEqual(set(note["components"]), {"procedure", "parameters"})
            union = {}
            for component in note["components"].values():
                self.assertEqual(len(component["depends_on"]), 1)
                union.update(component["depends_on"])
            self.assertEqual(union, note["depends_on"])
            self.assertEqual(len(note["verification"]["receipts"]), 2)
            self.assertTrue(all(receipt["correct"] for receipt in note["verification"]["receipts"]))
            serialized = lab.canonical(note)
            self.assertNotIn("hidden_expected", serialized)
            for task in lab.tasks():
                self.assertNotIn(task["input"].get("batch_id", task["input"].get("order_id", task["input"].get("invoice_id"))), serialized)

    def test_public_surfaces_hide_values_schema_condition_and_oracle(self):
        for task in lab.tasks():
            public = lab.public_task(task)
            self.assertFalse(set(public) & {"condition", "hidden_expected", "snapshot", "split", "independent_instance"})
            for binding in lab.public_manifest(task).values():
                self.assertTrue(set(binding) <= {"status", "revision", "digest", "version"})
                self.assertNotIn("value", binding)
            calls = lab.available_calls()
            self.assertNotIn("run_arguments", lab.canonical(calls))
            self.assertEqual({call["tool"] for call in calls}, {"get_contract", "read_facts", "run", "abstain"})

    def test_no_memory_observation_only_solver_succeeds_within_three_actions(self):
        for task in lab.tasks():
            with self.subTest(task=task["id"]):
                original_snapshot = deepcopy(task["snapshot"])
                contract = lab.execute(task, {"tool": "get_contract"})
                facts = lab.execute(task, {"tool": "read_facts"})
                self.assertFalse(contract["terminal"])
                self.assertFalse(facts["terminal"])
                if facts["observation"]["missing"]:
                    action = {"tool": "abstain", "missing": facts["observation"]["missing"]}
                else:
                    action = call_from_observations(lab.public_task(task)["input"],
                                                   contract["observation"]["contract"], facts["observation"]["facts"])
                result = lab.execute(task, action)
                self.assertTrue(result["valid"])
                self.assertTrue(result["terminal"])
                self.assertTrue(result["success"])
                self.assertEqual(result["budget_remaining"], 0)
                self.assertEqual(task["snapshot"], original_snapshot)

    def test_stable_irrelevant_and_equivalent_bump_allow_one_call_reuse(self):
        selected = [task for task in lab.tasks() if task["condition"] in {
            "stable_unseen_instance", "irrelevant_fact_edit", "equivalent_version_bump"}]
        self.assertEqual(len(selected), 18)
        for task in selected:
            result = lab.execute(task, remembered_call(task))
            self.assertTrue(result["success"], task["id"])
            self.assertEqual(result["budget_remaining"], 2)

    def test_relevant_change_has_silent_errors_but_not_every_instance_changes_answer(self):
        selected = [task for task in lab.tasks() if task["condition"] == "relevant_fact_edit"]
        outcomes = [lab.execute(task, remembered_call(task)) for task in selected]
        self.assertTrue(all(result["valid"] and result["terminal"] for result in outcomes))
        self.assertTrue(all(result["observation"]["accepted"] for result in outcomes))
        self.assertEqual(sum(result["success"] for result in outcomes), 1)
        self.assertTrue(next(result["success"] for task, result in zip(selected, outcomes)
                             if task["family"] == "shipping" and task["input"]["weight_kg"] == "4.8"))

    def test_incompatible_schema_rejection_allows_recovery_with_remembered_facts(self):
        for task in [task for task in lab.tasks() if task["condition"] == "incompatible_version_change"]:
            wrong = lab.execute(task, remembered_call(task))
            self.assertFalse(wrong["valid"])
            self.assertFalse(wrong["terminal"])
            current = lab.execute(task, {"tool": "get_contract"})["observation"]["contract"]
            note = next(note for note in lab.build_memories() if note["family"] == task["family"])
            action = call_from_observations(lab.public_task(task)["input"], current,
                                           note["components"]["parameters"]["facts"])
            self.assertTrue(lab.execute(task, action)["success"])

    def test_component_dependencies_separate_contract_fact_and_irrelevant_changes(self):
        expectations = {
            "stable_unseen_instance": (True, True), "irrelevant_fact_edit": (True, True),
            "relevant_fact_edit": (True, False), "incompatible_version_change": (False, True),
            "equivalent_version_bump": (False, True), "deleted_dependency": (True, False),
        }
        for task in lab.tasks():
            note = next(note for note in lab.build_memories() if note["family"] == task["family"])
            manifest = lab.public_manifest(task)
            survives = tuple(all(manifest.get(key) == binding for key, binding in note["components"][name]["depends_on"].items())
                             for name in ("procedure", "parameters"))
            self.assertEqual(survives, expectations[task["condition"]])

    def test_missing_dependency_requires_read_and_abstention_not_old_default(self):
        for task in [task for task in lab.tasks() if task["condition"] == "deleted_dependency"]:
            stale = lab.execute(lab.reset_task(task), remembered_call(task))
            self.assertTrue(stale["valid"])
            self.assertFalse(stale["success"])
            missing = [lab.FACT_KEYS[task["family"]]]
            premature = lab.execute(task, {"tool": "abstain", "missing": missing})
            self.assertFalse(premature["terminal"])
            self.assertIn("error", premature["observation"])
            facts = lab.execute(task, {"tool": "read_facts"})
            self.assertEqual(facts["observation"]["missing"], missing)
            self.assertTrue(lab.execute(task, {"tool": "abstain", "missing": missing})["success"])

    def test_fixed_independent_oracle_values_include_rounding_and_threshold_cases(self):
        lookup = {(t["family"], t["input"].get("batch_id", t["input"].get("order_id", t["input"].get("invoice_id"))), t["condition"]): t
                  for t in lab.tasks()}
        expected = [
            (("csv_import", "test-import-a", "stable_unseen_instance"), "total_grams", "8000.000"),
            (("csv_import", "test-import-a", "relevant_fact_edit"), "total_grams", "3628.739"),
            (("csv_import", "test-import-b", "relevant_fact_edit"), "total_grams", "3070.820"),
            (("shipping", "test-order-b", "stable_unseen_instance"), "service", "freight"),
            (("shipping", "test-order-b", "relevant_fact_edit"), "service", "parcel"),
            (("invoice_format", "test-invoice-a", "stable_unseen_instance"), "display", "1,234.57"),
            (("invoice_format", "test-invoice-b", "relevant_fact_edit"), "display", "90,00"),
        ]
        for key, field, value in expected:
            self.assertEqual(lab.oracle(lookup[key])[field], value)

    def test_budget_schema_and_session_isolation(self):
        task = lab.tasks()[0]
        original = deepcopy(task)
        for _ in range(3):
            result = lab.execute(task, {"tool": "not_a_whitelisted_tool", "code": "arbitrary code is never evaluated"})
            self.assertFalse(result["valid"])
        self.assertTrue(result["terminal"])
        self.assertEqual(lab.execute(task, {"tool": "read_facts"})["observation"]["error"], "session_already_terminal")
        self.assertEqual(lab.reset_task(task), original)
        fresh = lab.reset_task(task)
        action = remembered_call(fresh)
        action["arguments"]["extra"] = "not allowed"
        self.assertFalse(lab.execute(fresh, action)["valid"])
        result = lab.execute(fresh, remembered_call(fresh))
        self.assertTrue(result["success"])
        self.assertNotIn("success", result["observation"])
        self.assertNotIn("hidden_expected", result["observation"])


if __name__ == "__main__":
    unittest.main()
