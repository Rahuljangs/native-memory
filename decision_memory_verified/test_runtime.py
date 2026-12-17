"""CPU tamper and lifecycle checks; no MLX import or GPU work."""
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from decision_memory import DecisionIdentityMismatch, DecisionFinalizationError
from decision_memory_fast import SelectedLabelMemory
from decision_memory_fast.test_runtime import SelectedReader
from decision_memory_verified import (SessionVerifiedMemory, SessionNotActive,
                                      SessionInvalidated, session_readout_identity)
from decision_memory_verified.pin import descriptor_digest
from storage_bridge.store import canonical_json
from tests.test_decision_memory import Backend


class SessionVerifiedTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.backend = Backend()
        self.reader = SelectedReader()
        self.memory = self.open()
        self.question, self.options = "Which action follows?", ["release", "hold", "retest", "UNKNOWN"]

    def open(self, **kwargs):
        return SessionVerifiedMemory(self.backend, self.tmp.name, 2_000_000,
            tenant_id=kwargs.pop("tenant", "factory"), version="v1", readout=self.reader,
            cleanup_policy="standard", **kwargs)

    def tearDown(self):
        self.memory.close()
        self.tmp.cleanup()

    def seed(self):
        self.memory.compile("Missing result requires hold.\n" * 20)
        return self.memory.store.find_session(self.memory.identity, self.memory.session_id)

    def decide(self):
        return self.memory.decide(self.question, self.options)

    def assert_invalid(self):
        with self.assertRaises(SessionInvalidated):
            self.decide()
        with self.assertRaises(SessionInvalidated):
            self.decide()
        with self.assertRaises(SessionInvalidated):
            self.memory.activate()
        self.assertIsNone(self.memory._pin)

    def test_explicit_activation_hash_once_no_query_hash_or_payload_cache(self):
        entry = self.seed()
        with self.assertRaises(SessionNotActive): self.decide()
        with self.assertRaises(SessionNotActive):
            self.memory.decide_fresh(self.question, self.options, mode="full")
        self.assertEqual(self.backend.loads, 0)
        with patch("decision_memory_verified.pin.descriptor_digest", wraps=descriptor_digest) as hashed:
            receipt = self.memory.activate()
            self.assertEqual(receipt, self.memory.activate())
            with patch("storage_bridge.store._file_digest", side_effect=AssertionError("No query rehash")):
                first, second = self.decide(), self.decide()
                replay = self.memory.decide_fresh(self.question, self.options, mode="replay")
            self.assertEqual(hashed.call_count, 1)
        self.assertEqual(first.label_logits, second.label_logits)
        self.assertEqual(first.label_logits, replay.label_logits)
        self.assertEqual(receipt.verified_bytes, entry.path.stat().st_size)
        self.assertEqual(receipt.payload_sha256, hashlib.sha256(entry.path.read_bytes()).hexdigest())
        json.dumps(asdict(receipt))
        self.assertEqual(self.memory.inspect()["inactive_tensor_bytes"], 0)
        self.assertEqual(set(vars(self.memory._pin)), {"store", "key", "path", "fd", "receipt", "row_identity", "stat_identity"})

    def test_reopen_requires_new_activation_and_closes_descriptor(self):
        self.seed(); self.memory.activate(); expected = self.decide()
        fd = self.memory._pin.fd
        self.memory.close(); self.memory.close()
        with self.assertRaises(OSError): os.fstat(fd)
        self.memory = self.open()
        with self.assertRaises(SessionNotActive): self.decide()
        self.memory.activate()
        self.assertEqual(self.decide().label_logits, expected.label_logits)

    def test_same_size_write_restored_mtime_detected_by_ctime(self):
        entry = self.seed(); self.memory.activate(); before = entry.path.stat()
        with entry.path.open("r+b") as handle:
            first = handle.read(1); handle.seek(0); handle.write(bytes([first[0] ^ 1])); handle.flush(); os.fsync(handle.fileno())
        os.utime(entry.path, ns=(before.st_atime_ns, before.st_mtime_ns))
        self.assertEqual(entry.path.stat().st_size, before.st_size)
        self.assertEqual(entry.path.stat().st_mtime_ns, before.st_mtime_ns)
        self.assertNotEqual(entry.path.stat().st_ctime_ns, before.st_ctime_ns)
        self.assert_invalid(); self.assertEqual(self.backend.loads, 0)

    def test_inode_replacement_and_symlink_are_rejected(self):
        entry = self.seed(); self.memory.activate()
        replacement = entry.path.with_suffix(".replacement")
        replacement.write_bytes(entry.path.read_bytes()); os.replace(replacement, entry.path)
        self.assert_invalid()
        self.memory.close(); self.memory = self.open(); self.memory.activate()
        real = entry.path.with_suffix(".real"); entry.path.rename(real); entry.path.symlink_to(real)
        self.assert_invalid()

    def test_activation_corruption_hash_and_fd_cleanup(self):
        entry = self.seed()
        entry.path.write_bytes(entry.path.read_bytes() + b"x")
        self.assert_invalid_activation()

    def assert_invalid_activation(self):
        with self.assertRaises(SessionInvalidated): self.memory.activate()
        self.assert_invalid()

    def test_db_digest_change_and_eviction_invalidate(self):
        entry = self.seed(); self.memory.activate()
        self.memory.store._db.execute("UPDATE entries SET payload_sha256=? WHERE key=?", ("0" * 64, entry.key))
        self.memory.store._db.commit(); self.assert_invalid()

    def test_canonical_metadata_change_with_updated_checksum_still_invalidates(self):
        entry = self.seed(); self.memory.activate()
        extra = dict(entry.metadata); extra["extra"] = dict(extra["extra"])
        extra["extra"]["transaction_id"] = "changed"
        raw = canonical_json(extra)
        self.memory.store._db.execute("UPDATE entries SET metadata_json=?, metadata_sha256=?, metadata_bytes=? WHERE key=?",
            (raw, hashlib.sha256(raw.encode()).hexdigest(), len(raw.encode()), entry.key))
        self.memory.store._db.commit(); self.assert_invalid()

    def test_deleted_row_or_file_fail_retry(self):
        entry = self.seed(); self.memory.activate()
        self.memory.store.remove(entry); self.assert_invalid()

    def test_mutation_during_load_detected_before_readout(self):
        entry = self.seed(); self.memory.activate(); original = self.backend.load_state
        def changed(path, metadata):
            state = original(path, metadata)
            with Path(path).open("ab") as stream: stream.write(b" ")
            return state
        self.backend.load_state = changed
        with self.assertRaises(SessionInvalidated): self.decide()
        self.assertEqual(self.reader.calls, 0); self.assert_invalid()

    def test_mutation_during_failed_load_overrides_retryable_error(self):
        entry = self.seed(); self.memory.activate()
        def changed(path, metadata):
            Path(path).unlink(); raise RuntimeError("Native loader failed")
        self.backend.load_state = changed
        self.assert_invalid()

    def test_plain_native_failure_retryable_but_bad_metadata_loader_not(self):
        self.seed(); self.memory.activate(); original = self.backend.load_state
        self.backend.load_state = lambda *a: (_ for _ in ()).throw(RuntimeError("transient"))
        with self.assertRaises(RuntimeError): self.decide()
        self.assertIsNotNone(self.memory._pin)
        self.backend.load_state = original; self.decide()
        self.backend.load_state = lambda *a: (_ for _ in ()).throw(ValueError("bad envelope"))
        self.assert_invalid()

    def test_change_during_forward_is_detected_before_answer(self):
        entry = self.seed(); self.memory.activate(); original = self.reader.forward
        def changed(*args, **kwargs):
            out = original(*args, **kwargs); entry.path.unlink(); return out
        self.reader.forward = changed
        self.assert_invalid()

    def test_identity_source_drift_and_old_reader_cannot_open(self):
        self.seed(); self.memory.activate()
        self.backend.identity["changed"] = True
        with self.assertRaises(DecisionIdentityMismatch): self.decide()
        self.assertIsNone(self.memory._pin)
        self.backend.identity.pop("changed"); self.assert_invalid()
        self.memory.close()
        with self.assertRaises(DecisionIdentityMismatch):
            SelectedLabelMemory(self.backend, self.tmp.name, 2_000_000, tenant_id="factory", version="v1",
                                readout=self.reader, cleanup_policy="standard")

    def test_source_and_cleanup_identity_are_cpu_inspectable(self):
        identity = session_readout_identity()
        self.assertEqual(identity["cleanup_policy"], "refcount")
        self.assertEqual(identity["delegate"]["schema"], "explicit-verified-session-readout-v1")
        self.assertIn("pin.py", identity["delegate"]["execution_policy"]["sources"])
        self.seed(); self.memory.activate()
        with patch("decision_memory_verified.core.execution_policy", return_value={"changed": True}):
            with self.assertRaises(DecisionIdentityMismatch): self.decide()
        self.assertIsNone(self.memory._pin)

    def test_cleanup_failure_receipt_and_no_auto_activation(self):
        self.backend.cleanup_error = True
        with self.assertRaises(DecisionFinalizationError) as caught:
            self.seed()
        self.assertEqual(caught.exception.committed_snapshot_id, self.memory.inspect()["snapshot_id"])
        self.backend.cleanup_error = False
        with self.assertRaises(SessionNotActive): self.decide()
        self.memory.activate(); self.decide()


if __name__ == "__main__": unittest.main()
