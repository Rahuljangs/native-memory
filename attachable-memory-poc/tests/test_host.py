"""Adapter contract tests; actual MLX behavior is checked by experiments/run_poc.py."""
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
import json

from attachable_memory import MemoryFile
from attachable_memory.host import NativeMemoryHost


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        text = "".join(m["role"] + ":" + m["content"] + "\n" for m in messages)
        return list(text.encode()) + ([1] if kwargs["add_generation_prompt"] else [])

    def decode(self, ids, **kwargs):
        return "ok"


class Backend:
    tokenizer = Tokenizer()
    chunk_size = 64
    max_context_tokens = 10000

    def __init__(self, name="a"):
        self.identity = {"model": name}

    def new_state(self):
        return []

    def prefill(self, state, tokens):
        state.extend(tokens)

    def clone_state(self, state):
        return list(state)

    def save_state(self, state, path, metadata):
        Path(path).write_text(json.dumps({"state": state, "metadata": metadata}))

    def load_state(self, path, metadata):
        record = json.loads(Path(path).read_text())
        if record["metadata"] != metadata:
            raise ValueError("identity mismatch")
        return record["state"]

    def generate(self, state, suffix, max_tokens):
        # Mutating generation catches accidental reuse of a polluted RAM state.
        prior = len(state)
        state.extend(suffix)
        state.extend([42])
        return SimpleNamespace(token_ids=[prior, len(state)])


class HostTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.memory = MemoryFile(Path(self.tmp.name) / "test.nmem")
        self.memory.put("word", "cobalt")

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def test_question_suffix_never_pollutes_durable_or_hot_prefix(self):
        host = NativeMemoryHost(Backend())
        first = host.ask(self.memory, "one")
        again = host.ask(self.memory, "one")
        fresh = host.ask(self.memory, "one", mode="fresh")
        hot = host.ask(self.memory, "one", mode="hot")
        hot_again = host.ask(self.memory, "one", mode="hot")
        self.assertEqual({tuple(r.token_ids) for r in (first, again, fresh, hot, hot_again)},
                         {tuple(first.token_ids)})
        self.assertEqual(again.cache_source, "disk")
        self.assertEqual(hot_again.cache_source, "ram")

    def test_models_and_revisions_cannot_reuse_each_others_artifacts(self):
        a, b = NativeMemoryHost(Backend("a")), NativeMemoryHost(Backend("b"))
        ra, rb = a.ask(self.memory, "word?"), b.ask(self.memory, "word?")
        self.assertNotEqual(ra.artifact_key, rb.artifact_key)
        self.assertEqual(rb.cache_source, "compiled")
        a.ask(self.memory, "word?", mode="hot")
        self.memory.put("word", "amber")
        self.assertEqual(a.ask(self.memory, "word?", mode="hot").cache_source, "ram_compiled")
        self.assertEqual(a.ask(self.memory, "word?").cache_source, "compiled")

    def test_altered_tensor_bytes_rejected_before_backend_loading(self):
        host = NativeMemoryHost(Backend())
        result = host.ask(self.memory, "word?")
        artifact = self.memory.get_artifact(result.artifact_key)
        self.memory.put_artifact(result.artifact_key, b"altered", artifact["metadata"], self.memory.revision)
        with self.assertRaisesRegex(ValueError, "checksum"):
            host.ask(self.memory, "word?")

    def test_hypothetical_does_not_write_artifact_or_change_base(self):
        host = NativeMemoryHost(Backend())
        before = self.memory.snapshot().digest
        result = host.ask(self.memory, "word?", overrides={"word": "violet"})
        self.assertTrue(result.hypothetical)
        self.assertIsNone(result.artifact_key)
        self.assertEqual(result.cache_source, "fresh")
        self.assertEqual(self.memory.snapshot().digest, before)

    def test_unstable_template_and_context_overflow_fail_explicitly(self):
        backend = Backend()
        backend.max_context_tokens = 1
        with self.assertRaisesRegex(ValueError, "context limit"):
            NativeMemoryHost(backend).ask(self.memory, "word?")
        class UnstableTokenizer(Tokenizer):
            def apply_chat_template(self, messages, **kwargs):
                return [len(messages)] + super().apply_chat_template(messages, **kwargs)
        backend = Backend()
        backend.tokenizer = UnstableTokenizer()
        with self.assertRaisesRegex(ValueError, "stable exact system prefix"):
            NativeMemoryHost(backend).ask(self.memory, "word?")


if __name__ == "__main__":
    unittest.main()
