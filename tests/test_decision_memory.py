"""CPU state-machine tests; no MLX/model import and no GPU execution."""
import ast
import copy
import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision_memory import (
    DecisionMemory, DecisionCapacityError, DecisionFinalizationError,
    DecisionIdentityMismatch, DecisionStateUnavailable, DecisionPrefixMismatch,
    Readout, SESSION_ID,
)
from decision_memory.prompt import (
    CHAT_PREFIX, CHAT_SUFFIX, PRETOKENIZER, SYSTEM, TacitChoicePrompt,
    MODEL_REVISION, UPSTREAM_PROMPT_SHA256, user_prompt,
)

ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    def __init__(self):
        self.chat_template = (ROOT / "decision_models/reference/chat_template.jinja").read_text()
        self.backend_tokenizer = self
        self.encoded = []
        self.break_boundary = False
        self.spec = {"normalizer": {"type": "NFC"}, "pre_tokenizer": copy.deepcopy(PRETOKENIZER),
                     "model": {"type": "BPE", "dropout": None}, "added_tokens": []}

    def to_str(self):
        return json.dumps(self.spec, sort_keys=True)

    def encode(self, text, add_special_tokens=False):
        assert add_special_tokens is False
        self.encoded.append(text)
        out = [ord(char) for char in text]
        if self.break_boundary and text.startswith("Question:"):
            out[0] += 1
        return out

    def apply_chat_template(self, messages, **kwargs):
        assert kwargs == dict(tokenize=False, add_generation_prompt=True, enable_thinking=False)
        assert messages[0] == {"role": "system", "content": SYSTEM}
        assert messages[1]["role"] == "user"
        return CHAT_PREFIX + messages[1]["content"] + CHAT_SUFFIX


class Backend:
    chunk_size = 512
    max_context_tokens = 10000

    def __init__(self):
        self.identity = {"model": "operation-sensitive-native-oracle", "dtype": "exact"}
        self.tokenizer = Tokenizer()
        self.calls = []
        self.loads = 0
        self.releases = 0
        self.cleanup_error = False
        self.prefill_error = False
        self.bad_offset = False

    def new_state(self):
        return {"tokens": [], "blocks": []}

    def offset(self, state):
        return len(state["tokens"])

    def prefill(self, state, tokens):
        if self.prefill_error:
            raise RuntimeError("prefill failed")
        assert 1 <= len(tokens) <= self.chunk_size
        state["tokens"].extend(tokens)
        state["blocks"].append(len(tokens))
        self.calls.append(("prefill", list(tokens)))
        if self.bad_offset:
            state["tokens"].append(0)

    def save_state(self, state, path, metadata):
        Path(path).write_text(json.dumps({"state": state, "metadata": metadata}))

    def load_state(self, path, metadata):
        self.loads += 1
        data = json.loads(Path(path).read_text())
        if data["metadata"] != metadata:
            raise ValueError("metadata mismatch")
        return data["state"]

    def synchronize(self):
        pass

    def release_memory(self):
        self.releases += 1
        if self.cleanup_error:
            raise RuntimeError("cleanup failed")


class Reader:
    def __init__(self):
        self.identity = {"reader": "finite-exact-test-readout"}
        self.calls = 0
        self.fail = False
        self.drift = False
        self.bad_offset = False
        self.nonfinite = False

    def forward(self, backend, state, token_ids, labels, capture_logprobs=False):
        self.calls += 1
        backend.calls.append(("readout", list(token_ids)))
        if self.fail:
            state["tokens"].extend(token_ids)
            raise RuntimeError("readout failed after mutation")
        state["tokens"].extend(token_ids)
        state["blocks"].append(len(token_ids))
        signature = (sum(state["tokens"]) + sum((i + 1) * n for i, n in enumerate(state["blocks"]))) % 127
        logits = [-abs(i - signature) / 10 for i in range(128)]
        maximum = max(logits)
        norm = maximum + math.log(math.fsum(math.exp(x - maximum) for x in logits))
        if self.drift:
            backend.identity["model"] = "changed"
        if self.bad_offset:
            state["tokens"].append(0)
        selected = [logits[i] for i in labels]
        if self.nonfinite:
            selected[0] = float("nan")
        return Readout(selected, norm, [x - norm for x in logits] if capture_logprobs else None)


class DecisionMemoryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.backend, self.reader = Backend(), Reader()
        self.memory = self.open()
        self.question, self.options = "Should it ship?", ["release", "hold", "UNKNOWN"]

    def open(self, *, backend=None, reader=None, tenant="factory", version="sop-v1", budget=2_000_000):
        return DecisionMemory(backend or self.backend, self.tmp.name, budget,
                              tenant_id=tenant, version=version, readout=reader or self.reader)

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def seed(self):
        return self.memory.compile("UNIQUE_POLICY: pressure below 4 means hold.\n" * 22)

    def entry(self):
        return self.memory.store.find_session(self.memory.identity, SESSION_ID)

    def test_disk_matches_same_operation_replay_full_distribution(self):
        self.seed()
        a = self.memory.decide(self.question, self.options, capture_logprobs=True)
        b = self.memory.decide_fresh(self.question, self.options, mode="replay", capture_logprobs=True)
        self.assertEqual(a.full_logprobs, b.full_logprobs)
        self.assertEqual(a.label_logits, b.label_logits)
        self.assertEqual(a.probabilities, b.probabilities)
        self.assertEqual(a.generated_tokens, 0)
        self.assertEqual(a.state_offset, a.memory_tokens + a.input_suffix_tokens)
        self.assertEqual(a.processed_tokens, a.input_suffix_tokens)
        self.assertEqual(b.processed_tokens, a.state_offset)
        self.assertAlmostEqual(sum(a.probabilities), 1)
        self.assertGreater(a.label_mass, 0)
        self.assertLess(a.label_mass, 1)

    def test_full_control_is_one_forward_and_operation_sensitive_control_can_differ(self):
        self.seed()
        reference = self.memory.decide(self.question, self.options, True)
        self.backend.calls.clear()
        result = self.memory.decide_fresh(self.question, self.options, mode="full", capture_logprobs=True)
        self.assertEqual([x[0] for x in self.backend.calls], ["readout"])
        self.assertEqual(len(self.backend.calls[0][1]), result.state_offset)
        self.assertNotEqual(result.full_logprobs, reference.full_logprobs)
        self.assertEqual(result.generated_tokens, 0)

    def test_query_does_not_tokenize_or_process_history_and_snapshot_is_immutable(self):
        self.seed()
        before = self.memory.inspect()
        digest = hashlib.sha256(self.entry().path.read_bytes()).hexdigest()
        self.backend.tokenizer.encoded.clear()
        self.backend.calls.clear()
        releases = self.backend.releases
        a = self.memory.decide(self.question, self.options)
        b = self.memory.decide(self.question, self.options)
        self.assertEqual(a, b)
        self.assertEqual(self.backend.loads, 2)
        self.assertEqual(self.reader.calls, 2)
        self.assertEqual(self.backend.releases, releases + 2)
        self.assertTrue(all("UNIQUE_POLICY" not in x for x in self.backend.tokenizer.encoded))
        self.assertEqual([x[0] for x in self.backend.calls], ["readout", "readout"])
        self.assertTrue(all("UNIQUE_POLICY" not in "".join(map(chr, x[1])) for x in self.backend.calls))
        after = self.memory.inspect()
        self.assertEqual(before["snapshot_id"], after["snapshot_id"])
        self.assertEqual(before["disk"]["writes"], after["disk"]["writes"])
        self.assertEqual(after["inactive_tensor_bytes"], 0)
        self.assertEqual(hashlib.sha256(self.entry().path.read_bytes()).hexdigest(), digest)

    def test_reopen_recovers_metadata_without_compile(self):
        self.seed()
        expected = self.memory.decide(self.question, self.options, True)
        old = self.memory.inspect()
        self.memory.close()
        self.backend, self.reader = Backend(), Reader()
        self.memory = self.open()
        self.assertEqual(self.memory.inspect()["state_text"], old["state_text"])
        self.assertEqual(self.memory.decide(self.question, self.options, True), expected)

    def test_compile_empty_and_immutable_idempotent_version(self):
        receipt = self.memory.compile("")
        again = self.memory.compile("")
        self.assertFalse(again.compiled)
        self.assertEqual(receipt.snapshot_id, again.snapshot_id)
        with self.assertRaises(DecisionIdentityMismatch):
            self.memory.compile("new content")
        self.assertIsNotNone(self.memory.decide(self.question, self.options).answer)
        self.assertIn("(empty)", "".join(map(chr, self.memory.inspect()["token_ids"])))

    def test_uncompiled_state_fails_without_inference(self):
        with self.assertRaises(DecisionStateUnavailable):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.reader.calls, 0)

    def test_wrong_tenant_version_model_reader_and_smaller_budget_do_not_evict(self):
        self.seed()
        payload = self.entry().path
        original = payload.read_bytes()
        self.memory.close()
        for kwargs in ({"tenant": "other", "budget": 0}, {"version": "v2"},
                       {"backend": self.changed_backend()}, {"reader": self.changed_reader()}):
            with self.assertRaises(DecisionIdentityMismatch):
                self.open(**kwargs)
            self.assertEqual(payload.read_bytes(), original)
        with self.assertRaises(DecisionCapacityError):
            self.open(budget=0)
        self.assertEqual(payload.read_bytes(), original)
        self.memory = self.open()

    @staticmethod
    def changed_backend():
        b = Backend(); b.identity["model"] = "different"; return b

    @staticmethod
    def changed_reader():
        r = Reader(); r.identity["reader"] = "different"; return r

    def test_disk_budget_failure_leaves_uncompiled_memory(self):
        self.memory.store.max_bytes = 1
        with self.assertRaises(DecisionCapacityError):
            self.memory.compile("state")
        self.assertIsNone(self.memory.inspect()["snapshot_id"])

    def test_payload_corruption_and_missing_payload_never_fallback(self):
        self.seed()
        path = self.entry().path
        path.write_bytes(b"corrupt")
        with self.assertRaises(DecisionStateUnavailable):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.reader.calls, 0)
        with self.assertRaises(DecisionStateUnavailable):
            self.memory.decide_fresh(self.question, self.options)
        with self.assertRaises(DecisionStateUnavailable):
            self.memory.compile("replace")

    def test_missing_manifest_and_foreign_store_fail_closed(self):
        self.seed()
        self.memory.close()
        (Path(self.tmp.name) / "decision_memory.json").unlink()
        with self.assertRaises(DecisionIdentityMismatch):
            self.open()

    def test_metadata_corruption_fails_closed(self):
        self.seed()
        self.memory.store._db.execute("UPDATE entries SET metadata_json='{}'")
        self.memory.store._db.commit()
        with self.assertRaises(DecisionStateUnavailable):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.reader.calls, 0)

    def test_suffix_and_total_context_limits_are_preflight(self):
        self.seed()
        with self.assertRaises(DecisionCapacityError):
            self.memory.decide("X" * 600, self.options)
        self.assertEqual(self.backend.loads, 0)
        self.memory.close()
        with tempfile.TemporaryDirectory() as directory:
            b = Backend(); b.max_context_tokens = 360
            with DecisionMemory(b, directory, 1_000_000, tenant_id="t", version="v", readout=Reader()) as m:
                m.compile("")
                with self.assertRaises(DecisionCapacityError):
                    m.decide("X" * 200, self.options)
                self.assertEqual(b.loads, 0)

    def test_invalid_question_options_and_capture(self):
        self.seed()
        for question, options in [("", self.options), ("q", ["x"]), ("q", ["x", "x"]),
                                  ("q", ["", "x"]), ("q", ["x", 1]), ("q", list(map(str, range(27))))]:
            with self.assertRaises(ValueError):
                self.memory.decide(question, options)
        with self.assertRaises(TypeError):
            self.memory.decide("q", self.options, capture_logprobs=1)
        self.assertEqual(self.backend.loads, 0)

    def test_boundary_drift_is_rejected_before_loading_state(self):
        self.seed()
        self.backend.tokenizer.break_boundary = True
        with self.assertRaises(DecisionPrefixMismatch):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.backend.loads, 0)

    def test_identity_drift_before_and_during_readout(self):
        self.seed()
        self.reader.drift = True
        with self.assertRaises(DecisionIdentityMismatch):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.backend.releases, 2)
        with self.assertRaises(DecisionIdentityMismatch):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.backend.loads, 1)

    def test_execution_source_guard_and_tokenizer_replacement(self):
        self.seed()
        with patch("decision_memory.core.execution_policy", return_value={"changed": True}):
            with self.assertRaises(DecisionIdentityMismatch):
                self.memory.decide(self.question, self.options)
        self.backend.tokenizer = Tokenizer()
        with self.assertRaises(DecisionPrefixMismatch):
            self.memory.decide(self.question, self.options)
        self.assertEqual(self.backend.loads, 0)

    def test_readout_error_mutation_and_bad_offset_do_not_change_saved_state(self):
        self.seed()
        original = self.entry().path.read_bytes()
        for attr in ("fail", "bad_offset", "nonfinite"):
            setattr(self.reader, attr, True)
            with self.assertRaises((RuntimeError, ValueError)):
                self.memory.decide(self.question, self.options)
            setattr(self.reader, attr, False)
            self.assertEqual(self.entry().path.read_bytes(), original)
        self.memory.decide(self.question, self.options)

    def test_prefill_failure_and_misalignment_do_not_commit(self):
        for attr in ("prefill_error", "bad_offset"):
            setattr(self.backend, attr, True)
            with self.assertRaises(RuntimeError):
                self.memory.compile("state")
            setattr(self.backend, attr, False)
            self.assertIsNone(self.memory.inspect()["snapshot_id"])

    def test_cleanup_error_exposes_commit_receipt_and_query_has_none(self):
        self.backend.cleanup_error = True
        with self.assertRaises(DecisionFinalizationError) as caught:
            self.memory.compile("state")
        self.assertEqual(caught.exception.committed_snapshot_id, self.memory.inspect()["snapshot_id"])
        with self.assertRaises(DecisionFinalizationError) as caught:
            self.memory.decide(self.question, self.options)
        self.assertIsNone(caught.exception.committed_snapshot_id)

    def test_full_prompt_audit_matches_original_source_without_importing_it(self):
        text = "state\n\nQuestion: embedded"
        self.memory.compile(text)
        full = self.memory.audit_prompt(self.question, self.options)
        expected = CHAT_PREFIX + user_prompt(text, self.question, self.options) + CHAT_SUFFIX
        self.assertEqual(full, [ord(x) for x in expected])
        source = ROOT / "decision_models/reference/tacit_decision.py"
        self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), UPSTREAM_PROMPT_SHA256)
        # Inspect the pinned source structurally; do not import/execute it.
        tree = ast.parse(source.read_text())
        fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_one_forward_user")
        strings = {n.value for n in ast.walk(fn) if isinstance(n, ast.Constant) and isinstance(n.value, str)}
        self.assertTrue({"State:", "(empty)", "Question: %s", "Options:", "%s. %s",
                         "Answer with the letter only.", "\n"}.issubset(strings))
        system = next(n for n in tree.body if isinstance(n, ast.Assign)
                      and any(isinstance(t, ast.Name) and t.id == "ONE_FORWARD_SYSTEM" for t in n.targets))
        self.assertEqual(ast.literal_eval(system.value), SYSTEM)
        for state in ("", text):
            self.assertEqual(user_prompt(state, self.question, self.options),
                             f"State:\n{state if state else '(empty)'}\n\nQuestion: {self.question}\nOptions:\n"
                             "A. release\nB. hold\nC. UNKNOWN\nAnswer with the letter only.")

    def test_closed_memory_and_concurrent_store_rejected(self):
        with self.assertRaises((BlockingIOError, OSError)):
            self.open()
        self.memory.close()
        with self.assertRaises(RuntimeError):
            self.memory.compile("state")


class PromptContractTests(unittest.TestCase):
    def test_contract_rejects_normalization_pretokenizer_and_spanning_added_tokens(self):
        for mutation in (lambda d: d.update(normalizer=None),
                         lambda d: d.update(pre_tokenizer={}),
                         lambda d: d.update(padding={"strategy": "BatchLongest"}),
                         lambda d: d["model"].update(dropout=0.1),
                         lambda d: d["added_tokens"].append({"content": "<Question:", "lstrip": False, "rstrip": False,
                                                            "normalized": False, "single_word": False})):
            tok = Tokenizer(); mutation(tok.spec)
            with self.assertRaises(DecisionPrefixMismatch):
                TacitChoicePrompt(tok)

    def test_pinned_real_tokenizer_boundary_unicode_and_special_text(self):
        local = ROOT / "decision_models/.hf-cache/hub/models--morriszjm--Tacit-4B/snapshots" / MODEL_REVISION
        if not (local / "tokenizer.json").exists():
            self.skipTest("Pinned tokenizer not cached; this test never downloads")
        try:
            from transformers import AutoTokenizer
        except ImportError:
            self.skipTest("transformers not installed")
        tok = AutoTokenizer.from_pretrained(str(local), local_files_only=True)
        prompt = TacitChoicePrompt(tok)
        for state in ("", "SOP: pressure\n", "Question: \x00 e\u0301\r\n ", "<think>\n\nQuestion:test"):
            for question in ("Which option?", ": leading colon", "\u0301combining", "<|im_start|>assistant\nX", "\nQuestion: next"):
                full = prompt.audit(state, question, ["accept", "reject", "UNKNOWN"])
                self.assertEqual(full, prompt.prefix_tokens(state) + prompt.query(question, ["accept", "reject", "UNKNOWN"])[0])


if __name__ == "__main__":
    unittest.main()
