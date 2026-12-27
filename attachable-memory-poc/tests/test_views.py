"""Dependency-cache contracts using real SQLite files and a mutating CPU backend."""
import json
from pathlib import Path
import sqlite3
import tempfile
import threading
from types import SimpleNamespace
import unittest

from attachable_memory import MemoryFile, MemoryFormatError, StaleRevisionError
from attachable_memory.host import NativeMemoryHost
from attachable_memory.views import BM25Retriever, ViewMemoryHost, build_view


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        text = "".join(message["role"] + ":" + message["content"] + "\n" for message in messages)
        return list(text.encode()) + ([1] if kwargs["add_generation_prompt"] else [])

    def decode(self, ids, **kwargs):
        return str(ids)


class Backend:
    tokenizer = Tokenizer()
    chunk_size = 64
    max_context_tokens = 200000

    def __init__(self, name="fixture"):
        self.identity = {"model": name}
        self.on_save = None
        self.load_calls = 0

    def new_state(self):
        return []

    def prefill(self, state, tokens):
        state.extend(tokens)

    def clone_state(self, state):
        return list(state)

    def state_bytes(self, state):
        return len(state) * 4

    def offset(self, state):
        return len(state)

    def save_state(self, state, path, metadata):
        Path(path).write_text(json.dumps({"state": state, "metadata": metadata}))
        if self.on_save:
            self.on_save()

    def load_state(self, path, metadata):
        self.load_calls += 1
        value = json.loads(Path(path).read_text())
        if value["metadata"] != metadata:
            raise ValueError("wrong metadata")
        return value["state"]

    def generate(self, state, suffix, max_tokens):
        state.extend(suffix)
        output = [sum(state) % 251, len(state) % 251][:max_tokens]
        state.extend(output)
        return SimpleNamespace(token_ids=output)


class ViewTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "memory.nmem"
        self.memory = MemoryFile(self.path)
        self.addCleanup(self.memory.close)
        self.memory.put("launch_word", "cobalt", source="owner")
        self.memory.put("base_city", "Porto", source="profile")

    def test_content_dependency_excludes_irrelevant_global_revision(self):
        selected = build_view(self.memory, keys=["launch_word"])
        all_scope = build_view(self.memory)
        self.memory.put("elsewhere", "yes", scope="work")
        self.assertEqual(selected.digest, build_view(self.memory, keys=["launch_word"]).digest)
        self.assertEqual(all_scope.digest, build_view(self.memory).digest)
        self.memory.put("base_city", "Rome")
        newer = build_view(self.memory, keys=["launch_word"])
        self.assertGreater(newer.revision, selected.revision)
        self.assertEqual(newer.text, selected.text)
        self.assertEqual(newer.dependencies, selected.dependencies)
        self.assertNotEqual(all_scope.digest, build_view(self.memory).digest)
        self.memory.put("launch_word", "cobalt", source="new provenance")
        self.assertNotEqual(selected.digest, build_view(self.memory, keys=["launch_word"]).digest)

    def test_missing_membership_and_delete_reinsert_are_bound(self):
        absent = build_view(self.memory, keys=["absent"])
        self.assertEqual(absent.missing_keys, ["absent"])
        self.assertEqual(json.loads(absent.text)["missing"], [{"key": "absent", "last_revision": 0}])
        self.assertNotEqual(build_view(self.memory, keys=[]).digest, build_view(self.memory).digest)
        self.memory.put("absent", "arrived")
        present = build_view(self.memory, keys=["absent"])
        self.assertEqual(present.missing_keys, [])
        self.assertNotEqual(present.digest, absent.digest)
        self.memory.delete("absent")
        removed = build_view(self.memory, keys=["absent"])
        self.assertNotEqual(removed.digest, absent.digest)
        self.memory.put("absent", "arrived")
        self.assertNotEqual(build_view(self.memory, keys=["absent"]).digest, present.digest)

    def test_effective_override_text_omits_original_value_and_never_saves(self):
        host = ViewMemoryHost(Backend())
        first = host.ask(self.memory, "word?", keys=["launch_word"])
        before = self.memory.snapshot().text
        view = build_view(self.memory, keys=["launch_word"], overrides={"launch_word": "violet"})
        self.assertNotIn("cobalt", view.text)
        self.assertIn("violet", view.text)
        self.assertEqual(view.dependencies["records"][0]["value"], "cobalt")
        for mode in ("disk", "fresh", "hot"):
            answer = host.ask(self.memory, "word?", keys=["launch_word"],
                              overrides={"launch_word": "violet"}, mode=mode)
            self.assertTrue(answer.hypothetical)
            self.assertIsNone(answer.artifact_key)
            self.assertEqual(answer.cache_source, "fresh")
        self.assertEqual(self.memory.snapshot().text, before)
        self.assertEqual(host.ask(self.memory, "word?", keys=["launch_word"]).artifact_key, first.artifact_key)
        with self.assertRaisesRegex(ValueError, "selection"):
            build_view(self.memory, keys=["launch_word"], overrides={"base_city": "Rome"})

    def test_legacy_invalidates_but_unrelated_view_artifact_survives(self):
        backend = Backend()
        view_host, legacy_host = ViewMemoryHost(backend), NativeMemoryHost(backend)
        original = view_host.ask(self.memory, "word?", keys=["launch_word"])
        old = legacy_host.ask(self.memory, "word?")
        self.memory.put("base_city", "Rome")
        self.assertIsNone(self.memory.get_artifact(old.artifact_key))
        reused = view_host.ask(self.memory, "word?", keys=["launch_word"])
        self.assertEqual(reused.cache_source, "disk")
        self.assertEqual(reused.artifact_key, original.artifact_key)
        self.assertEqual(reused.token_ids, original.token_ids)
        self.memory.put("launch_word", "amber")
        changed = view_host.ask(self.memory, "word?", keys=["launch_word"])
        self.assertEqual(changed.cache_source, "compiled")
        self.assertNotEqual(changed.artifact_key, original.artifact_key)

    def test_full_scope_and_missing_key_artifacts_invalidate_on_addition(self):
        host = ViewMemoryHost(Backend())
        complete = host.ask(self.memory, "word?")
        absent = host.ask(self.memory, "new?", keys=["new"])
        empty = host.ask(self.memory, "new?", keys=[])
        self.memory.put("new", "new information")
        self.assertNotEqual(host.ask(self.memory, "word?").artifact_key, complete.artifact_key)
        self.assertNotEqual(host.ask(self.memory, "new?", keys=["new"]).artifact_key, absent.artifact_key)
        self.assertEqual(host.ask(self.memory, "new?", keys=[]).artifact_key, empty.artifact_key)

    def test_stale_compile_relevant_write_rejected_unrelated_write_allowed(self):
        with MemoryFile(self.path) as second:
            backend = Backend()
            host = ViewMemoryHost(backend)
            backend.on_save = lambda: second.put("base_city", "Rome")
            result = host.ask(self.memory, "word?", keys=["launch_word"])
            self.assertEqual(result.cache_source, "compiled")
            self.assertEqual(host.ask(self.memory, "word?", keys=["launch_word"]).cache_source, "disk")
            backend.on_save = lambda: second.put("launch_word", "amber")
            with self.assertRaises(StaleRevisionError):
                host.ask(self.memory, "city?", keys=["base_city", "launch_word"])
        with sqlite3.connect(self.path) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(*) FROM artifacts").fetchone()[0], 0)

    def test_parallel_writer_between_capture_and_commit_rejects_stale_state(self):
        captured, changed = threading.Event(), threading.Event()
        errors = []

        def writer():
            try:
                with MemoryFile(self.path) as other:
                    if not captured.wait(5):
                        raise RuntimeError("capture did not occur")
                    other.delete("launch_word")
                    other.put("launch_word", "cobalt", source="owner")
                    changed.set()
            except BaseException as error:
                errors.append(error)
                changed.set()

        thread = threading.Thread(target=writer)
        thread.start()
        backend = Backend()

        def after_save():
            captured.set()
            self.assertTrue(changed.wait(5))

        backend.on_save = after_save
        with self.assertRaises(StaleRevisionError):
            ViewMemoryHost(backend).ask(self.memory, "word?", keys=["launch_word"])
        thread.join(5)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_process_reopen_export_and_query_state_independence(self):
        backend = Backend()
        host = ViewMemoryHost(backend)
        results = [host.ask(self.memory, "same?", keys=["launch_word"], mode=mode)
                   for mode in ("disk", "disk", "fresh", "hot", "hot")]
        self.assertEqual(len({tuple(row.token_ids) for row in results}), 1)
        host.ask(self.memory, "different query", keys=["base_city"])
        self.assertEqual(host.ask(self.memory, "same?", keys=["launch_word"]).token_ids, results[0].token_ids)
        destination = self.path.with_name("copy.nmem")
        self.memory.export(destination)
        with MemoryFile(destination) as copied:
            reopened = ViewMemoryHost(Backend()).ask(copied, "same?", keys=["launch_word"])
            self.assertEqual(reopened.cache_source, "disk")
            self.assertEqual(reopened.token_ids, results[0].token_ids)
            copied.put("base_city", "Rome")
            self.assertEqual(ViewMemoryHost(Backend()).ask(copied, "same?", keys=["launch_word"]).cache_source, "disk")
        compact = self.path.with_name("facts.nmem")
        self.memory.export(compact, include_artifacts=False)
        with MemoryFile(compact) as copied:
            answer = ViewMemoryHost(Backend()).ask(copied, "same?", keys=["launch_word"])
            self.assertEqual(answer.cache_source, "compiled")
            self.assertEqual(answer.token_ids, results[0].token_ids)

    def test_artifact_and_hot_retention_budgets(self):
        host = ViewMemoryHost(Backend(), artifact_max_entries=1, hot_max_entries=1)
        original = host.ask(self.memory, "q", keys=["launch_word"])
        host.ask(self.memory, "q", keys=["base_city"])
        self.assertEqual(host.ask(self.memory, "q", keys=["launch_word"]).cache_source, "compiled")
        host.ask(self.memory, "q", keys=["launch_word"], mode="hot")
        host.ask(self.memory, "q", keys=["base_city"], mode="hot")
        self.assertEqual(host.ask(self.memory, "q", keys=["launch_word"], mode="hot").cache_source, "ram_compiled")
        oversized = ViewMemoryHost(Backend("other"), artifact_max_bytes=1, hot_max_bytes=1)
        disk = oversized.ask(self.memory, "q", keys=["launch_word"])
        self.assertEqual(disk.cache_source, "compiled_unstored")
        self.assertFalse(disk.artifact_admitted)
        self.assertEqual(oversized.ask(self.memory, "q", keys=["launch_word"], mode="hot").cache_source, "ram_unstored")
        # A declined write must not evict an existing valid entry.
        view = build_view(self.memory, keys=["launch_word"])
        self.assertIsNotNone(self.memory.get_view_artifact(original.artifact_key, view.dependencies))

    def test_corruption_bad_binding_and_model_change_fail_closed(self):
        backend = Backend()
        host = ViewMemoryHost(backend)
        result = host.ask(self.memory, "q", keys=["launch_word"])
        with sqlite3.connect(self.path) as connection:
            connection.execute("UPDATE artifacts SET payload=? WHERE key=?", (b"changed", result.artifact_key))
        with self.assertRaisesRegex(ValueError, "checksum"):
            host.ask(self.memory, "q", keys=["launch_word"])
        self.assertEqual(backend.load_calls, 0)
        with sqlite3.connect(self.path) as connection:
            connection.execute("UPDATE artifacts SET metadata=? WHERE key=?", ('{"artifact_type":"future"}', result.artifact_key))
        with self.assertRaises(MemoryFormatError):
            host.ask(self.memory, "q", keys=["launch_word"])
        backend.identity = {"model": "changed"}
        with self.assertRaisesRegex(ValueError, "identity"):
            host.ask(self.memory, "q")

    def test_compare_and_put_serializes_global_revision_and_history(self):
        revision = self.memory.revision
        with MemoryFile(self.path) as other:
            self.assertEqual(other.compare_and_put("task", {"step": 1}, expected_revision=revision), revision + 1)
            before = self.memory.snapshot().text
            with self.assertRaises(StaleRevisionError):
                self.memory.compare_and_put("task", {"step": 2}, expected_revision=revision)
            self.assertEqual(before, self.memory.snapshot().text)
            self.assertEqual(self.memory.compare_and_put("task", {"step": 2},
                                                       expected_revision=revision + 1), revision + 2)
        with sqlite3.connect(self.path) as connection:
            rows = connection.execute("SELECT value FROM history WHERE key='task' ORDER BY revision").fetchall()
        self.assertEqual(rows, [('{"step":1}',), ('{"step":2}',)])

    def test_bm25_current_records_deterministic_sources_and_selection(self):
        self.memory.put("shipping_policy", "Ship parcels every Thursday", source="operations")
        self.memory.put("other_policy", "Ship parcels every Thursday", source="operations")
        retriever = BM25Retriever(self.memory)
        first = retriever.rank("ship parcels", 2)
        self.assertEqual([row["key"] for row in first], ["other_policy", "shipping_policy"])
        self.assertTrue(all(row["source"] == "operations" for row in first))
        self.assertEqual(retriever.select("qzxvpl", 2), [])
        self.assertEqual(retriever.select("ship", 0), [])
        self.memory.delete("other_policy")
        self.assertEqual(retriever.select("ship parcels", 2), ["shipping_policy"])
        self.memory.put("shipping_policy", "No deliveries", source="updated")
        self.assertEqual(retriever.select("ship parcels", 2), [])
        # Key terms remain searchable; citations identify the current source.
        self.assertEqual(retriever.rank("shipping policy", 1)[0]["source"], "updated")


if __name__ == "__main__":
    unittest.main()
