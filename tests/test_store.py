"""Pure CPU storage invariants; no model, MLX, or network dependency."""
from dataclasses import replace
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from storage_bridge.store import CacheCorrupt, CacheMiss, PrefixStore, canonical_json


IDENTITY = {"model": "revision-1", "dtype": "float32", "runtime": {"chunk": 4}}


def writer(payload=b"checkpoint"):
    def write(path, metadata):
        path.write_bytes(payload)
    return write


def reader(path, metadata):
    return path.read_bytes(), metadata


class StoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.store = PrefixStore(self.root, 1_000_000)

    def tearDown(self):
        self.store.close()
        self.tmp.cleanup()

    def put(self, tokens, **kwargs):
        return self.store.put("prefix", IDENTITY, tokens, writer(), **kwargs)

    def test_round_trip_and_longest_proper_aligned_prefix(self):
        short = self.put([1, 2, 3, 4])
        long = self.put(list(range(1, 9)))
        self.put(list(range(1, 10)))  # Not aligned to four-token native chunks.
        match = self.store.find_prefix(IDENTITY, list(range(1, 11)), 4)
        self.assertEqual(match.key, long.key)
        payload, metadata = self.store.load(match, reader)
        self.assertEqual(payload, b"checkpoint")
        self.assertEqual(metadata["tokens"], list(range(1, 9)))
        # A checkpoint consuming the complete request would lack a next input.
        self.assertEqual(self.store.find_prefix(IDENTITY, list(range(1, 9)), 4).key,
                         short.key)

    def test_full_tokens_not_length_authorize_reuse(self):
        self.put([1, 2, 3, 4])
        self.assertIsNone(self.store.find_prefix(IDENTITY, [9, 2, 3, 4, 5], 4))

    def test_hash_collision_does_not_cross_identity_or_tokens(self):
        with patch("storage_bridge.store._digest", return_value="collision"):
            original = self.put([1, 2, 3, 4])
            changed = dict(IDENTITY, dtype="bfloat16")
            different = self.store.put("prefix", changed, [1, 2, 3, 4], writer(b"other"))
            self.assertEqual(self.store.find_prefix(IDENTITY, [1, 2, 3, 4, 5], 4).key,
                             original.key)
            self.assertEqual(self.store.find_prefix(changed, [1, 2, 3, 4, 5], 4).key,
                             different.key)
            self.assertIsNone(self.store.find_prefix(IDENTITY, [9, 2, 3, 4, 5], 4))
            self.assertIsNone(self.store.find_prefix(dict(IDENTITY, extra=True), [1, 2, 3, 4, 5], 4))

    def test_token_hash_collision_still_requires_complete_tokens(self):
        with patch("storage_bridge.store._token_hash_finish", return_value="collision"):
            original = self.put([1, 2, 3, 4])
            other = self.put([9, 2, 3, 4])
            self.assertEqual(self.store.find_prefix(IDENTITY, [1, 2, 3, 4, 5], 4).key,
                             original.key)
            self.assertEqual(self.store.find_prefix(IDENTITY, [9, 2, 3, 4, 5], 4).key,
                             other.key)
            self.assertIsNone(self.store.find_prefix(IDENTITY, [8, 2, 3, 4, 5], 4))

    def test_identity_is_type_preserving_and_key_order_independent(self):
        self.store.put("prefix", {"a": 1, "b": 2}, [1, 2], writer())
        self.assertIsNotNone(self.store.find_prefix({"b": 2, "a": 1}, [1, 2, 3], 2))
        self.assertIsNone(self.store.find_prefix({"a": True, "b": 2}, [1, 2, 3], 2))
        self.assertIsNone(self.store.find_prefix({"a": 1.0, "b": 2}, [1, 2, 3], 2))

    def test_input_mutation_and_writer_metadata_mutation_cannot_change_identity(self):
        identity = {"model": {"revision": "one"}}
        tokens = [1, 2]
        def mutate(path, metadata):
            metadata["identity"]["model"]["revision"] = "evil"
            metadata["tokens"].append(99)
            path.write_bytes(b"ok")
        entry = self.store.put("prefix", identity, tokens, mutate)
        identity["model"]["revision"] = "two"
        tokens.append(3)
        self.assertEqual(entry.metadata["identity"]["model"]["revision"], "one")
        self.assertEqual(entry.tokens, [1, 2])

    def test_restart_preserves_identity_and_payload(self):
        original = self.put([1, 2, 3, 4])
        self.store.close()
        self.store = PrefixStore(self.root, 1_000_000)
        entry = self.store.find_prefix(IDENTITY, [1, 2, 3, 4, 5], 4)
        self.assertEqual(entry.key, original.key)
        self.assertEqual(self.store.load(entry, reader)[0], b"checkpoint")

    def test_lru_budget_includes_metadata(self):
        a = self.put([1, 2])
        b = self.put([3, 4])
        two_entry_budget = self.store.stats()["budgeted_bytes"]
        self.store.max_bytes = two_entry_budget
        self.assertEqual(self.store.find_prefix(IDENTITY, [1, 2, 8], 2).key, a.key)
        c = self.put([5, 6])
        self.assertIsNone(self.store.find_prefix(IDENTITY, [3, 4, 8], 2))
        self.assertIsNotNone(self.store.find_prefix(IDENTITY, [1, 2, 8], 2))
        self.assertIsNotNone(self.store.find_prefix(IDENTITY, [5, 6, 8], 2))
        self.assertFalse(b.path.exists())
        self.assertTrue(c.path.exists())
        stats = self.store.stats()
        self.assertLessEqual(stats["budgeted_bytes"], two_entry_budget)
        self.assertGreater(stats["metadata_bytes"], 0)
        self.assertGreater(stats["sqlite_bytes"], 0)
        self.assertEqual(stats["evictions"], 1)

    def test_restart_applies_smaller_budget(self):
        self.put([1, 2])
        self.put([3, 4])
        self.store.close()
        self.store = PrefixStore(self.root, 0)
        self.assertEqual(self.store.stats()["entries"], 0)
        self.assertEqual(list(self.root.glob("*.safetensors")), [])

    def test_oversize_does_not_evict_existing_checkpoint(self):
        entry = self.put([1, 2])
        self.store.max_bytes = self.store.stats()["budgeted_bytes"]
        rejected = self.store.put("prefix", IDENTITY, [3, 4], writer(b"x" * 10_000))
        self.assertIsNone(rejected)
        self.assertEqual(self.store.stats()["entries"], 1)
        self.assertTrue(entry.path.exists())
        self.assertEqual(list(self.root.glob(".tmp-*")), [])

    def test_zero_budget_does_not_call_writer(self):
        self.store.max_bytes = 0
        def unexpected(*args):
            self.fail("Writer should not run when metadata alone exceeds budget")
        self.assertIsNone(self.store.put("prefix", IDENTITY, [1], unexpected))

    def test_duplicate_replaces_old_entry_without_growth(self):
        first = self.put([1, 2])
        second = self.put([1, 2])
        self.assertEqual(self.store.stats()["entries"], 1)
        self.assertFalse(first.path.exists())
        self.assertTrue(second.path.exists())
        with self.assertRaises(CacheMiss):
            self.store.load(first, reader)

    def test_session_update_and_identity_scope(self):
        a = self.store.put("session", IDENTITY, [1, 2], writer(), session_id="chat/a")
        b = self.store.put("session", IDENTITY, [1, 2, 3], writer(b"new"), session_id="chat/a")
        changed = dict(IDENTITY, dtype="bfloat16")
        other = self.store.put("session", changed, [4], writer(), session_id="chat/a")
        self.assertFalse(a.path.exists())
        self.assertEqual(self.store.find_session(IDENTITY, "chat/a").key, b.key)
        self.assertEqual(self.store.find_session(changed, "chat/a").key, other.key)
        self.assertIsNone(self.store.find_session(IDENTITY, "chat/b"))
        self.assertIsNone(self.store.find_prefix(IDENTITY, [1, 2, 3, 4], 1))

    def test_extra_metadata_round_trip_and_snapshot(self):
        extra = {"execution_trace": [[1, 2], [3]]}
        entry = self.store.put("prefix", IDENTITY, [1, 2], writer(), extra=extra)
        extra["execution_trace"][0].append(99)
        _, metadata = self.store.load(entry, reader)
        self.assertEqual(metadata["extra"], {"execution_trace": [[1, 2], [3]]})

    def test_known_session_survives_eviction_and_restart(self):
        self.assertFalse(self.store.known_session(IDENTITY, "a"))
        entry = self.store.put("session", IDENTITY, [1, 2], writer(), session_id="a")
        self.assertTrue(self.store.known_session(IDENTITY, "a"))
        self.store.remove(entry)
        self.assertIsNone(self.store.find_session(IDENTITY, "a"))
        self.assertTrue(self.store.known_session(IDENTITY, "a"))
        self.store.close()
        self.store = PrefixStore(self.root, 0)
        self.assertTrue(self.store.known_session(IDENTITY, "a"))
        stats = self.store.stats()
        self.assertEqual(stats["known_sessions"], 1)
        self.assertGreater(stats["session_metadata_bytes"], 0)
        self.assertEqual(stats["budgeted_bytes"], 0)

    def test_known_session_survives_budget_eviction_and_corruption(self):
        entry = self.store.put("session", IDENTITY, [1, 2], writer(), session_id="a")
        entry.path.write_bytes(b"bad")
        with self.assertRaises(CacheCorrupt):
            self.store.load(entry, reader)
        self.assertTrue(self.store.known_session(IDENTITY, "a"))
        self.store.put("session", IDENTITY, [1, 2], writer(), session_id="b")
        self.store.close()
        self.store = PrefixStore(self.root, 0)
        self.assertTrue(self.store.known_session(IDENTITY, "b"))
        self.assertIsNone(self.store.find_session(IDENTITY, "b"))

    def test_reset_session_is_explicit_and_identity_scoped(self):
        a = self.store.put("session", IDENTITY, [1], writer(), session_id="same")
        changed = dict(IDENTITY, dtype="bfloat16")
        b = self.store.put("session", changed, [1], writer(), session_id="same")
        self.store.reset_session(IDENTITY, "same")
        self.assertFalse(self.store.known_session(IDENTITY, "same"))
        self.assertTrue(self.store.known_session(changed, "same"))
        self.assertFalse(a.path.exists())
        self.assertTrue(b.path.exists())
        self.store.reset_session(IDENTITY, "same")

    def test_known_session_checks_full_identity_despite_hash_collision(self):
        with patch("storage_bridge.store._digest", return_value="collision"):
            self.store.put("session", IDENTITY, [1], writer(), session_id="a")
            self.assertTrue(self.store.known_session(IDENTITY, "a"))
            self.assertFalse(self.store.known_session(dict(IDENTITY, extra=True), "a"))
            self.store.reset_session(dict(IDENTITY, extra=True), "a")
            self.assertTrue(self.store.known_session(IDENTITY, "a"))

    def test_same_size_payload_corruption_evicted_before_read(self):
        entry = self.put([1, 2])
        entry.path.write_bytes(b"CHECKPOINT")
        called = False
        def unexpected(*args):
            nonlocal called
            called = True
        with self.assertRaises(CacheCorrupt):
            self.store.load(entry, unexpected)
        self.assertFalse(called)
        self.assertFalse(entry.path.exists())
        self.assertEqual(self.store.stats()["corruptions"], 1)
        self.assertIsNone(self.store.find_prefix(IDENTITY, [1, 2, 3], 2))

    def test_missing_payload_evicted_as_corruption(self):
        entry = self.put([1, 2])
        entry.path.unlink()
        with self.assertRaises(CacheCorrupt):
            self.store.load(entry, reader)
        self.assertEqual(self.store.stats()["entries"], 0)

    def test_reader_rejection_evicted(self):
        entry = self.put([1, 2])
        def incompatible(*args):
            raise ValueError("embedded cache metadata disagrees")
        with self.assertRaises(CacheCorrupt):
            self.store.load(entry, incompatible)
        self.assertFalse(entry.path.exists())

    def test_reader_resource_failure_preserves_valid_checkpoint(self):
        entry = self.put([1, 2])
        for exception in (MemoryError, RuntimeError):
            with self.subTest(exception=exception):
                def unavailable(*args):
                    raise exception("temporary backend failure")
                with self.assertRaises(exception):
                    self.store.load(entry, unavailable)
                self.assertTrue(entry.path.exists())
                self.assertEqual(self.store.stats()["corruptions"], 0)
                self.assertEqual(self.store.load(entry, reader)[0], b"checkpoint")

    def test_reader_resource_failure_preserves_session_payload_and_identity(self):
        entry = self.store.put("session", IDENTITY, [1, 2], writer(), session_id="retry")
        for exception in (MemoryError, RuntimeError):
            with self.subTest(exception=exception):
                def unavailable(*args):
                    raise exception("temporary accelerator failure")
                with self.assertRaises(exception):
                    self.store.load(entry, unavailable)
                self.assertTrue(entry.path.exists())
                self.assertTrue(self.store.known_session(IDENTITY, "retry"))
                self.assertEqual(self.store.find_session(IDENTITY, "retry").key, entry.key)
                self.assertEqual(self.store.stats()["corruptions"], 0)
                self.assertEqual(self.store.load(entry, reader)[0], b"checkpoint")

    def test_corrupt_metadata_falls_back_to_shorter_prefix(self):
        short = self.put([1, 2])
        long = self.put([1, 2, 3, 4])
        with self.store._db:
            self.store._db.execute("UPDATE entries SET metadata_json=? WHERE key=?",
                                   ('{"bad":"metadata"}', long.key))
        match = self.store.find_prefix(IDENTITY, [1, 2, 3, 4, 5], 2)
        self.assertEqual(match.key, short.key)
        self.assertFalse(long.path.exists())

    def test_entry_handle_mutation_is_miss_without_destroying_valid_entry(self):
        entry = self.put([1, 2])
        forged = replace(entry, path=self.root / "unrelated")
        with self.assertRaises(CacheMiss):
            self.store.load(forged, reader)
        self.assertTrue(entry.path.exists())
        entry.metadata["tokens"].append(99)
        with self.assertRaises(CacheMiss):
            self.store.load(entry, reader)
        self.assertTrue(entry.path.exists())

    def test_writer_failure_is_atomic_and_preserves_previous_entry(self):
        prior = self.put([1, 2])
        def failed(path, metadata):
            path.write_bytes(b"incomplete")
            raise OSError("simulated write failure")
        with self.assertRaises(OSError):
            self.store.put("prefix", IDENTITY, [1, 2], failed)
        self.assertEqual(self.store.stats()["entries"], 1)
        self.assertTrue(prior.path.exists())
        self.assertEqual(list(self.root.glob(".tmp-*")), [])

    def test_orphan_cleanup_only_removes_owned_names(self):
        active = self.put([1, 2])
        orphan = self.root / ("0" * 32 + ".safetensors")
        temporary = self.root / (".tmp-" + "1" * 32 + ".safetensors")
        foreign = self.root / "someone-elses.safetensors"
        for path in [orphan, temporary, foreign]:
            path.write_bytes(b"x")
        self.store.close()
        self.store = PrefixStore(self.root, 1_000_000)
        self.assertTrue(active.path.exists())
        self.assertTrue(foreign.exists())
        self.assertFalse(orphan.exists())
        self.assertFalse(temporary.exists())

    def test_symlink_payload_is_rejected_without_deleting_target(self):
        entry = self.put([1, 2])
        target = self.root / "keep-this.bin"
        target.write_bytes(b"checkpoint")
        entry.path.unlink()
        entry.path.symlink_to(target)
        with self.assertRaises(CacheCorrupt):
            self.store.load(entry, reader)
        self.assertTrue(target.exists())
        self.assertFalse(entry.path.is_symlink())

    def test_single_process_single_instance_lock(self):
        with self.assertRaises(BlockingIOError):
            PrefixStore(self.root, 1_000_000)
        self.assertIsNotNone(self.put([1, 2]))

    def test_remove_is_idempotent_and_rejects_path_keys(self):
        entry = self.put([1, 2])
        self.store.remove(entry)
        self.store.remove(entry)
        self.assertFalse(entry.path.exists())
        with self.assertRaises(ValueError):
            self.store.remove(replace(entry, key="../keep"))

    def test_invalid_inputs_fail_before_write(self):
        for tokens in [[True], [-1], [1.5]]:
            with self.assertRaises(ValueError):
                self.put(tokens)
        for identity in [{1: "bad"}, {"bad": float("nan")}, {"tuple": (1, 2)}]:
            with self.assertRaises((TypeError, ValueError)):
                self.store.put("prefix", identity, [1], writer())
        with self.assertRaises(ValueError):
            self.store.find_prefix(IDENTITY, [1], 0)
        with self.assertRaises(ValueError):
            self.store.put("session", IDENTITY, [1], writer())

    def test_close_is_idempotent(self):
        self.store.close()
        self.store.close()
        with self.assertRaises(RuntimeError):
            self.store.stats()


if __name__ == "__main__":
    unittest.main()
