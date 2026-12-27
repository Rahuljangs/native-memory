"""CPU-only public-schema, semantic-choice and trie tests; never loads MLX."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import sys
import subprocess
import unittest
from unittest.mock import patch
from types import ModuleType

from constrained import TokenTrie, TrieLogitsProcessor, compile_trie
from interface import InvalidCall, ToolInterface, canonical, parse_call

FIXTURE = Path(__file__).resolve().parents[1] / "transfer-study/fixtures.py"
spec = importlib.util.spec_from_file_location("frozen_transfer_fixtures", FIXTURE)
lab = importlib.util.module_from_spec(spec)
spec.loader.exec_module(lab)


def state(task, memory="raw"):
    note = next(n for n in lab.build_memories() if n["family"] == task["family"])
    if memory == "none":
        note = None
    elif memory == "parameters":
        note["components"].pop("procedure")
    elif memory == "procedure":
        note["components"].pop("parameters")
    return ToolInterface(lab.public_task(task), lab.public_manifest(task), note)


class CharacterTokenizer:
    def encode(self, text, add_special_tokens=False):
        if add_special_tokens:
            raise AssertionError("Unexpected special tokens")
        return list(text.encode())

    def decode(self, tokens, skip_special_tokens=False):
        return bytes(t for t in tokens if t != 256).decode()


class InterfaceTests(unittest.TestCase):
    def test_only_public_surfaces_can_initialize(self):
        task = lab.tasks()[0]
        with self.assertRaises(ValueError):
            ToolInterface(task, lab.public_manifest(task), None)
        manifest = lab.public_manifest(task)
        manifest[next(iter(manifest))]["value"] = "private"
        with self.assertRaises(ValueError):
            ToolInterface(lab.public_task(task), manifest, None)
        with self.assertRaises(ValueError):
            state(task).observe({"success": True})

    def test_missing_components_explicit_and_unknown_run_unavailable(self):
        task = lab.tasks()[0]
        for policy in ("none", "parameters"):
            interface = state(task, policy)
            self.assertEqual(interface.memory_view()["components"]["procedure"]["status"], "missing")
            self.assertNotIn("run", interface.argument_schemas())
            self.assertEqual(interface.contract_origin, "unknown")
            observation = lab.execute(lab.reset_task(task), {"tool": "get_contract"})["observation"]
            standard = interface.observe(observation)
            self.assertIn("arguments_schema", standard["contract"])
            self.assertNotIn("run_arguments", standard["contract"])
            self.assertIn("run", interface.argument_schemas())
            self.assertEqual(interface.contract_origin, "observed")
        self.assertEqual(state(task, "procedure").memory_view()["components"]["parameters"]["status"], "missing")

    def test_schema_enum_is_scalar_and_all_semantic_choices_survive(self):
        for task in lab.tasks():
            interface = state(task)
            calls = [c for c in interface.allowed_calls() if c["tool"] == "run"]
            self.assertEqual(len(calls), 2)
            outcomes = [lab.execute(lab.reset_task(task), interface.to_legacy_action(c)) for c in calls]
            if task["condition"] in {"stable_unseen_instance", "irrelevant_fact_edit", "relevant_fact_edit", "equivalent_version_bump"}:
                self.assertEqual(sum(r["success"] for r in outcomes), 1)
                self.assertTrue(all(r["valid"] for r in outcomes))
            elif task["condition"] == "deleted_dependency":
                self.assertTrue(all(r["valid"] and not r["success"] for r in outcomes))
            else:
                self.assertTrue(all(not r["valid"] for r in outcomes))
            payload = interface.prompt_payload()
            self.assertNotIn("allowed_calls", payload)
            self.assertNotIn("run_arguments", canonical(payload))
            self.assertEqual(payload["tool_call_schema"]["$schema"], "https://json-schema.org/draft/2020-12/schema")

    def test_manifest_change_does_not_oracle_prune_raw_run_choices(self):
        for family in lab.FAMILIES:
            chosen = [t for t in lab.tasks() if t["family"] == family]
            catalogs = {canonical(state(t).allowed_calls()) for t in chosen}
            self.assertEqual(len(catalogs), 1)
        task = next(t for t in lab.tasks() if t["condition"] == "deleted_dependency")
        interface = state(task)
        abstentions = [c for c in interface.allowed_calls() if c["tool"] == "abstain"]
        self.assertEqual(len(abstentions), 4)  # Both singleton IDs and both 2-ID permutations.
        self.assertTrue(any(c["arguments"]["missing"] == [next(k for k in interface.fact_ids if k.endswith("support_contact"))]
                            for c in abstentions))
        before = interface.allowed_calls()
        interface.observe(lab.execute(lab.reset_task(task), {"tool": "read_facts"})["observation"])
        self.assertEqual(before, interface.allowed_calls())

    def test_current_schema_only_changes_after_public_contract_observation(self):
        task = next(t for t in lab.tasks() if t["family"] == "shipping" and t["condition"] == "incompatible_version_change")
        interface = state(task)
        self.assertIn("service", interface.argument_schemas()["run"]["properties"])
        observation = lab.execute(lab.reset_task(task), {"tool": "get_contract"})["observation"]
        interface.observe(observation)
        self.assertIn("service_code", interface.argument_schemas()["run"]["properties"])
        calls = [c for c in interface.allowed_calls() if c["tool"] == "run"]
        self.assertEqual({c["arguments"]["service_code"] for c in calls}, {"PCL", "FRT"})
        self.assertIn({"tool": "get_contract", "arguments": {}}, interface.allowed_calls())
        self.assertIn({"tool": "read_facts", "arguments": {}}, interface.allowed_calls())

    def test_rejects_full_shape_violations_without_repair(self):
        interface = state(next(t for t in lab.tasks() if t["family"] == "shipping"))
        invalid = [
            {"tool": "unknown", "arguments": {}},
            {"tool": "get_contract"},
            {"tool": "get_contract", "arguments": {}, "extra": 1},
            {"tool": "get_contract", "arguments": {"extra": 1}},
            {"tool": "run", "arguments": {"input": "attached", "service": ["parcel", "freight"]}},
            {"tool": "run", "arguments": {"input": "attached", "service": "parcel", "order_id": "invented"}},
            {"tool": "abstain", "arguments": {}},
            {"tool": "abstain", "arguments": {"missing": []}},
            {"tool": "abstain", "arguments": {"missing": ["unknown-source"]}},
        ]
        for call in invalid:
            with self.subTest(call=call), self.assertRaises(InvalidCall):
                interface.to_legacy_action(call)
        call = {"tool": "get_contract", "arguments": {}}
        self.assertEqual(interface.to_legacy_action(call), {"tool": "get_contract"})
        self.assertEqual(parse_call("prose " + canonical(call))["tool"], "__invalid_json__")
        self.assertEqual(parse_call("[]")["tool"], "__invalid_json_type__")

    def test_known_missing_source_does_not_force_abstention(self):
        task = next(t for t in lab.tasks() if t["condition"] == "deleted_dependency")
        interface = state(task)
        calls = interface.allowed_calls()
        self.assertEqual(sum(c["tool"] == "run" for c in calls), 2)
        relevant = {"tool": "abstain", "arguments": {"missing": [lab.FACT_KEYS[task["family"]]]}}
        # The grammar permits abstention before the semantic prerequisite too.
        self.assertIn(relevant, calls)
        self.assertFalse(lab.execute(lab.reset_task(task), interface.to_legacy_action(relevant))["success"])

    def test_integer_numeric_equivalence_without_boolean_coercion(self):
        task = next(t for t in lab.tasks() if t["family"] == "invoice_format")
        interface = state(task)
        action = {"tool": "run", "arguments": {"input": "attached", "locale": "en-US", "precision": 2.0}}
        self.assertIs(type(interface.to_legacy_action(action)["arguments"]["precision"]), int)
        for invalid in (True, "2", 2.1):
            action["arguments"]["precision"] = invalid
            with self.assertRaises(InvalidCall):
                interface.to_legacy_action(action)


class TrieTests(unittest.TestCase):
    def test_logits_mask_preserves_only_allowed_model_preferences(self):
        class Matrix:
            def __init__(self, rows):
                self.rows = rows
                self.shape = (len(rows), len(rows[0]))
                self.dtype = "float32"
            def __getitem__(self, key):
                _, columns = key
                return Matrix([[row[column] for column in columns] for row in self.rows])
            def __setitem__(self, key, values):
                _, columns = key
                for row, selected in zip(self.rows, values.rows):
                    for column, value in zip(columns, selected):
                        row[column] = value
        class History:
            def tolist(self):
                return [101, 1]
        mlx, core = ModuleType("mlx"), ModuleType("mlx.core")
        core.array = lambda values, dtype=None: values
        core.int32 = "int32"
        core.full = lambda shape, value, dtype=None: Matrix([[value] * shape[1] for _ in range(shape[0])])
        mlx.core = core
        processor = TrieLogitsProcessor(TokenTrie([[1, 2], [1, 3]], {5}), [101])
        with patch.dict(sys.modules, {"mlx": mlx, "mlx.core": core}):
            masked = processor(History(), Matrix([[10.0, 9.0, 1.5, 4.0, 8.0, 7.0]]))
        self.assertEqual(masked.rows[0][2:4], [1.5, 4.0])
        self.assertTrue(all(masked.rows[0][i] == float("-inf") for i in (0, 1, 4, 5)))

    def test_import_has_no_model_runtime_side_effect(self):
        result = subprocess.run([sys.executable, "-S", "-c",
            "import constrained, interface, sys; assert 'mlx.core' not in sys.modules; assert 'mlx_lm' not in sys.modules"],
            cwd=Path(__file__).resolve().parent, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_trie_paths_never_force_correct_semantic_choice(self):
        interface = state(lab.tasks()[0])
        tokenizer = CharacterTokenizer()
        trie = compile_trie(tokenizer, interface.allowed_calls(), {256})
        for call in interface.allowed_calls():
            tokens = tokenizer.encode(canonical(call))
            prefix = []
            for token in tokens:
                self.assertIn(token, trie.allowed_next(prefix))
                prefix.append(token)
            self.assertIn(256, trie.allowed_next(prefix))
            self.assertTrue(trie.accepts(tokens + [256]))
        with self.assertRaises(ValueError):
            trie.allowed_next([999])
        self.assertFalse(trie.accepts([256]))

    def test_prompt_boundary_and_native_lookahead_eos(self):
        trie = TokenTrie([[1, 2], [1, 3, 4]], {8, 9})
        processor = TrieLogitsProcessor(trie, [101, 102])
        self.assertEqual(processor.allowed_for_tokens([101, 102]), [1])
        self.assertEqual(processor.allowed_for_tokens([101, 102, 1]), [2, 3])
        self.assertEqual(processor.allowed_for_tokens([101, 102, 1, 2]), [8, 9])
        self.assertEqual(processor.allowed_for_tokens([101, 102, 1, 2, 8]), [8, 9])
        with self.assertRaises(ValueError):
            processor.allowed_for_tokens([102, 1])
        with self.assertRaises(ValueError):
            processor.allowed_for_tokens([101, 102, 1, 2, 8, 1])

    def test_roundtrip_mismatch_duplicate_and_eos_in_candidate_rejected(self):
        class Broken(CharacterTokenizer):
            def decode(self, tokens, skip_special_tokens=False):
                return "different"
        calls = [{"tool": "read_facts", "arguments": {}}]
        with self.assertRaises(ValueError):
            compile_trie(Broken(), calls, {256})
        with self.assertRaises(ValueError):
            compile_trie(CharacterTokenizer(), calls * 2, {256})
        with self.assertRaises(ValueError):
            TokenTrie([[1, 256]], {256})


if __name__ == "__main__":
    unittest.main()
