"""Storage-contract tests: real files, independent connections and process reopen."""

import json
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import threading
import unittest

from attachable_memory import MemoryFile, MemoryFormatError, StaleRevisionError


class MemoryFileTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.path = Path(self.temporary.name) / "memory.nmem"

    def test_process_restart_and_closed_file_copy(self):
        environment = dict(os.environ)
        environment["PYTHONPATH"] = str(Path(__file__).resolve().parents[1] / "src")
        subprocess.run([sys.executable, "-c",
                        "from attachable_memory import MemoryFile; import sys; "
                        "m=MemoryFile(sys.argv[1]); "
                        "m.put('preferences', {'tone':'brief','languages':['en','hi']}, source='profile'); "
                        "m.put_artifact('model-a', b'cache bytes', {'model':'fixture'}, 1); m.close()",
                        str(self.path)], check=True, env=environment)
        copied = self.path.with_name("copied.nmem")
        shutil.copyfile(self.path, copied)
        with MemoryFile(copied) as memory:
            snapshot = memory.snapshot()
            self.assertEqual(snapshot.revision, 1)
            self.assertEqual(snapshot.records[0]["value"]["languages"], ["en", "hi"])
            self.assertEqual(snapshot.records[0]["source"], "profile")
            self.assertEqual(memory.get_artifact("model-a")["payload"], b"cache bytes")
            memory.put("copy-only", True)
        with MemoryFile(self.path) as original:
            self.assertEqual(original.revision, 1)
            self.assertEqual(len(original.snapshot().records), 1)
        self.assertFalse(Path(str(self.path) + "-wal").exists())
        self.assertFalse(Path(str(self.path) + "-journal").exists())

    def test_live_export_is_independent_and_never_overwrites(self):
        destination = self.path.with_name("export.nmem")
        with MemoryFile(self.path) as memory:
            memory.put("name", "Ada")
            memory.put_artifact("compiled", b"compiled", {"scope": "default"}, 1)
            self.assertEqual(memory.export(destination), destination)
            memory.put("name", "Grace")
            before = destination.read_bytes()
            with self.assertRaises(FileExistsError):
                memory.export(destination)
            self.assertEqual(destination.read_bytes(), before)
            with self.assertRaises(FileExistsError):
                memory.export(self.path)
        with MemoryFile(destination) as exported:
            self.assertEqual(exported.revision, 1)
            self.assertEqual(exported.snapshot().records[0]["value"], "Ada")
            self.assertEqual(exported.get_artifact("compiled")["payload"], b"compiled")
            exported.put("name", "Lin")
        with MemoryFile(self.path) as memory:
            self.assertEqual(memory.snapshot().records[0]["value"], "Grace")

    def test_scopes_updates_delete_and_history(self):
        with MemoryFile(self.path) as memory:
            self.assertEqual(memory.put("name", "Ada", source="owner"), 1)
            self.assertEqual(memory.put("name", "Team", scope="work"), 2)
            self.assertEqual(memory.put("name", "Grace", source="correction"), 3)
            self.assertEqual(memory.snapshot().records[0]["record_revision"], 3)
            self.assertEqual(memory.delete("name"), 4)
            self.assertEqual(memory.snapshot().records, [])
            self.assertEqual(memory.snapshot("work").records[0]["value"], "Team")
            self.assertEqual(memory.delete("absent"), 4)
        with sqlite3.connect(self.path) as connection:
            history = connection.execute("SELECT action,value,source FROM history ORDER BY revision").fetchall()
            self.assertEqual(len(history), 4)
            self.assertEqual(history[-1], ("delete", '"Grace"', "correction"))
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0], "delete")

    def test_compact_export_excludes_artifacts_preserves_history_and_source(self):
        destination = self.path.with_name("semantic-only.nmem")
        with MemoryFile(self.path) as memory:
            memory.put("name", "Ada", source="original")
            memory.put("name", "Grace", source="correction")
            memory.put("name", "Team", scope="work")
            payload = b"optional model tensor bytes" * 100_000
            memory.put_artifact("large-model", payload, {"format": "fixture"}, 3)
            source_bytes = self.path.read_bytes()
            source_snapshot = memory.snapshot()
            source_work = memory.snapshot("work")
            self.assertEqual(memory.export(destination, include_artifacts=False), destination)
            self.assertEqual(self.path.read_bytes(), source_bytes)
            self.assertEqual(memory.get_artifact("large-model")["payload"], payload)
            self.assertLess(destination.stat().st_size, len(source_bytes) // 2)
            with MemoryFile(destination) as exported:
                self.assertEqual(exported.revision, 3)
                self.assertEqual(exported.snapshot(), source_snapshot)
                self.assertEqual(exported.snapshot("work"), source_work)
                self.assertIsNone(exported.get_artifact("large-model"))
                exported.put_artifact("recompiled", b"new local tensors", {}, 3)
                self.assertIsNone(memory.get_artifact("recompiled"))
                exported.put("name", "Lin")
            self.assertEqual(memory.snapshot(), source_snapshot)
        with sqlite3.connect(destination) as connection:
            history = connection.execute("SELECT action,value,source FROM history ORDER BY revision").fetchall()
            self.assertEqual(history[:3], [("put", '"Ada"', "original"),
                                         ("put", '"Grace"', "correction"),
                                         ("put", '"Team"', "user")])
            self.assertEqual(len(history), 4)
            self.assertEqual(connection.execute("PRAGMA journal_mode").fetchone()[0], "delete")

    def test_invalid_export_option_does_not_create_destination(self):
        destination = self.path.with_name("invalid.nmem")
        with MemoryFile(self.path) as memory:
            with self.assertRaises(TypeError):
                memory.export(destination, include_artifacts="false")
        self.assertFalse(destination.exists())

    def test_hypothetical_overrides_do_not_write_and_keep_provenance(self):
        with MemoryFile(self.path) as memory:
            memory.put("z", {"count": 5}, source="verified record")
            memory.put_artifact("compiled", b"saved", {}, 1)
            original = memory.snapshot()
            file_before = self.path.read_bytes()
            hypothetical = memory.snapshot(overrides={"z": {"count": 99}, "a": "new assumption"})
            self.assertTrue(hypothetical.ephemeral)
            self.assertEqual([item["key"] for item in hypothetical.records], ["a", "z"])
            replacement = hypothetical.records[1]
            self.assertEqual(replacement["value"], {"count": 99})
            self.assertFalse(replacement["provenance"]["persistent"])
            self.assertEqual(replacement["provenance"]["base_record"]["value"], {"count": 5})
            self.assertEqual(replacement["provenance"]["base_record"]["source"], "verified record")
            self.assertIsNone(hypothetical.records[0]["provenance"]["base_record"])
            self.assertEqual(json.loads(hypothetical.text)["kind"], "hypothetical memory snapshot")
            self.assertEqual(hypothetical.revision, original.revision)
            self.assertNotEqual(hypothetical.digest, original.digest)
            self.assertEqual(memory.snapshot().text, original.text)
            self.assertEqual(memory.get_artifact("compiled")["payload"], b"saved")
            self.assertEqual(self.path.read_bytes(), file_before)
            reordered = memory.snapshot(overrides={"a": "new assumption", "z": {"count": 99}})
            self.assertEqual(reordered.digest, hypothetical.digest)
            replacement["value"]["count"] = 0
            self.assertEqual(memory.snapshot().records[0]["value"], {"count": 5})
            self.assertTrue(memory.snapshot(overrides={}).ephemeral)

    def test_stale_compile_rejected_and_mutations_invalidate_all_scopes(self):
        with MemoryFile(self.path) as first, MemoryFile(self.path) as second:
            first.put("name", "Ada")
            snapshot = first.snapshot()
            second.put("name", "Grace")
            second.put_artifact("fresh", b"fresh", {"model": "B"}, 2)
            with self.assertRaises(StaleRevisionError):
                first.put_artifact("stale", b"stale", {}, snapshot.revision)
            self.assertIsNone(first.get_artifact("stale"))
            self.assertEqual(first.get_artifact("fresh")["revision"], 2)
            first.put("topic", "other scope", scope="work")
            self.assertIsNone(first.get_artifact("fresh"))
            first.put_artifact("next", b"next", {}, 3)
            second.delete("name")
            self.assertIsNone(first.get_artifact("next"))
            first.put_artifact("retained", b"still current", {}, 4)
            second.delete("missing")
            self.assertIsNotNone(first.get_artifact("retained"))

    def test_conflicting_connections_serialize_without_losing_revisions(self):
        with MemoryFile(self.path):
            pass
        barrier = threading.Barrier(2)
        errors = []

        def writer(identity):
            try:
                with MemoryFile(self.path) as memory:
                    barrier.wait(timeout=5)
                    for index in range(15):
                        memory.put("shared", {"writer": identity, "index": index})
            except BaseException as error:
                errors.append(error)

        threads = [threading.Thread(target=writer, args=(identity,)) for identity in ("A", "B")]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=20)
            self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])
        with MemoryFile(self.path) as memory:
            snapshot = memory.snapshot()
            self.assertEqual(snapshot.revision, 30)
            self.assertEqual(snapshot.records[0]["record_revision"], 30)
            self.assertEqual(snapshot.records[0]["value"]["index"], 14)
        with sqlite3.connect(self.path) as connection:
            self.assertEqual(connection.execute("SELECT COUNT(DISTINCT revision) FROM history").fetchone()[0], 30)

    def test_snapshot_revision_and_records_are_one_read_transaction(self):
        with MemoryFile(self.path):
            pass
        errors = []
        barrier = threading.Barrier(2)

        def writer():
            try:
                with MemoryFile(self.path) as memory:
                    barrier.wait(timeout=5)
                    for revision in range(1, 41):
                        memory.put("counter", revision)
            except BaseException as error:
                errors.append(error)

        thread = threading.Thread(target=writer)
        thread.start()
        with MemoryFile(self.path) as memory:
            barrier.wait(timeout=5)
            for _ in range(80):
                snapshot = memory.snapshot()
                if snapshot.records:
                    self.assertEqual(snapshot.records[0]["value"], snapshot.revision)
                    self.assertEqual(snapshot.records[0]["record_revision"], snapshot.revision)
                else:
                    self.assertEqual(snapshot.revision, 0)
        thread.join(timeout=20)
        self.assertFalse(thread.is_alive())
        self.assertEqual(errors, [])

    def test_foreign_empty_and_future_schema_files_are_rejected_unchanged(self):
        with sqlite3.connect(self.path) as connection:
            connection.execute("CREATE TABLE unrelated (data TEXT)")
        before = self.path.read_bytes()
        with self.assertRaises(MemoryFormatError):
            MemoryFile(self.path)
        self.assertEqual(self.path.read_bytes(), before)
        empty = self.path.with_name("empty.nmem")
        empty.touch()
        with self.assertRaises(MemoryFormatError):
            MemoryFile(empty)
        self.assertEqual(empty.read_bytes(), b"")
        future = self.path.with_name("future.nmem")
        with MemoryFile(future):
            pass
        with sqlite3.connect(future) as connection:
            connection.execute("PRAGMA user_version=99")
        before = future.read_bytes()
        with self.assertRaises(MemoryFormatError):
            MemoryFile(future)
        self.assertEqual(future.read_bytes(), before)

    def test_non_sqlite_bytes_are_rejected_without_changing_file(self):
        payload = b"This is another application's file.\x00\xff\xfe\x01" * 100
        self.path.write_bytes(payload)
        before = self.path.stat()
        with self.assertRaises(MemoryFormatError):
            MemoryFile(self.path)
        self.assertEqual(self.path.read_bytes(), payload)
        self.assertEqual(self.path.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertEqual(list(self.path.parent.iterdir()), [self.path])

    def test_failed_mutation_rolls_back_records_revision_history_and_artifacts(self):
        with MemoryFile(self.path) as memory:
            memory.put("fact", "original")
            memory.put_artifact("compiled", b"valid at revision one", {}, 1)
            original = memory.snapshot()
            # Simulate an I/O-layer rejection late in the multi-statement update.
            with sqlite3.connect(self.path) as connection:
                connection.execute("CREATE TRIGGER reject_history BEFORE INSERT ON history "
                                   "BEGIN SELECT RAISE(ABORT, 'injected write failure'); END")
            for mutation in (lambda: memory.put("fact", "changed"),
                             lambda: memory.delete("fact")):
                with self.assertRaises(sqlite3.IntegrityError):
                    mutation()
                self.assertEqual(memory.revision, 1)
                self.assertEqual(memory.snapshot().text, original.text)
                self.assertEqual(memory.get_artifact("compiled")["payload"], b"valid at revision one")
            with sqlite3.connect(self.path) as connection:
                self.assertEqual(connection.execute("SELECT COUNT(*) FROM history").fetchone()[0], 1)

    def test_invalid_values_do_not_advance_or_discard_valid_artifacts(self):
        with MemoryFile(self.path) as memory:
            memory.put_artifact("valid", b"payload", {"a": [1, 2]}, 0)
            with self.assertRaises(ValueError):
                memory.put("bad", float("nan"))
            with self.assertRaises(ValueError):
                memory.put("", "empty key")
            with self.assertRaises(TypeError):
                memory.put_artifact("invalid", "not bytes", {}, 0)
            with self.assertRaises(ValueError):
                memory.put_artifact("invalid", b"bytes", {}, True)
            with self.assertRaises(TypeError):
                memory.snapshot(overrides=[("a", 1)])
            self.assertEqual(memory.revision, 0)
            self.assertIsNotNone(memory.get_artifact("valid"))


if __name__ == "__main__":
    unittest.main()
