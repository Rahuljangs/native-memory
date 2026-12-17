"""One explicit checksum verification, then trusted immutable-file identity.

The descriptor pins the inode, not a byte snapshot. Stat identity is not a
cryptographic commitment to future bytes: a malicious writer, unchanged-metadata
hardware corruption, or unsupported filesystem semantics are outside this
contract. The ordinary native loader still validates its embedded envelope.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import os
from pathlib import Path
import stat

from storage_bridge.store import canonical_json


def execution_policy():
    root = Path(__file__).parent
    return {"schema": "explicit-verified-immutable-session-v1",
            "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                        for name in ("__init__.py", "core.py", "pin.py")},
            "activation": "SHA256 complete regular file through retained O_NOFOLLOW descriptor; stat and canonical DB row before/after",
            "query": "canonical DB row and descriptor/path identity before/after native load and execution guards; no payload rehash",
            "stat_fields": ["device", "inode", "size", "ctime_ns", "mtime_ns", "mode", "links"],
            "trust": "trusted immutable local file; no malicious writer, unchanged-metadata corruption, or incompatible filesystem",
            "retention": "one descriptor and metadata only; no inactive KV or payload byte cache",
            "mismatch": "invalidate session and close descriptor; explicit close/reopen required"}


class SnapshotChanged(RuntimeError):
    pass


def file_identity(info):
    if not stat.S_ISREG(info.st_mode):
        raise SnapshotChanged("Checkpoint must remain a regular nonsymlink file")
    return {"device": info.st_dev, "inode": info.st_ino, "size": info.st_size,
            "ctime_ns": info.st_ctime_ns, "mtime_ns": info.st_mtime_ns,
            "mode": info.st_mode, "links": info.st_nlink}


def descriptor_digest(fd):
    """Bounded 1 MiB scan, performed only by explicit activation."""
    os.lseek(fd, 0, os.SEEK_SET)
    checksum, size = hashlib.sha256(), 0
    while block := os.read(fd, 1024**2):
        checksum.update(block)
        size += len(block)
    return checksum.hexdigest(), size


@dataclass(frozen=True)
class ActivationReceipt:
    snapshot_id: str
    payload_sha256: str
    verified_bytes: int
    metadata_sha256: str
    file_identity: dict


class PinnedSnapshot:
    def __init__(self, store, entry):
        self.store, self.key, self.path = store, entry.key, entry.path
        self.fd = None
        self.receipt = None
        try:
            row, current = self._row()
            self._match(entry, current)
            self.row_identity = self._row_identity(row)
            self.stat_identity = file_identity(self.path.lstat())
            self.fd = os.open(self.path, os.O_RDONLY | os.O_NOFOLLOW)
            self.verify(entry)
            checksum, size = descriptor_digest(self.fd)
            self.verify(entry)
            if size != row["payload_bytes"] or checksum != row["payload_sha256"]:
                raise SnapshotChanged("Activation checkpoint checksum mismatch")
            self.receipt = ActivationReceipt(self.key, checksum, size, row["metadata_sha256"],
                                             dict(self.stat_identity))
        except BaseException:
            self.close()
            raise

    @staticmethod
    def _row_identity(row):
        # Store lookups intentionally advance LRU time; every other field binds.
        return canonical_json({key: row[key] for key in row.keys() if key != "accessed"})

    def _row(self):
        self.store._check_open()
        row = self.store._db.execute("SELECT * FROM entries WHERE key=?", (self.key,)).fetchone()
        if row is None:
            raise SnapshotChanged("Activated checkpoint was evicted or replaced")
        try:
            entry = self.store._entry(row)  # Retain the frozen canonical metadata/index validator.
        except Exception as error:
            raise SnapshotChanged("Activated checkpoint metadata is invalid") from error
        return row, entry

    @staticmethod
    def _match(expected, current):
        if (expected.key != current.key or expected.path != current.path
                or expected.size_bytes != current.size_bytes
                or canonical_json(expected.metadata) != canonical_json(current.metadata)):
            raise SnapshotChanged("Activated checkpoint entry changed")

    def verify(self, expected=None):
        if self.fd is None:
            raise SnapshotChanged("Verified descriptor is closed")
        try:
            row, entry = self._row()
            if self._row_identity(row) != self.row_identity:
                raise SnapshotChanged("Activated checkpoint DB metadata/digest changed")
            if expected is not None:
                self._match(expected, entry)
            path = file_identity(self.path.lstat())
            handle = file_identity(os.fstat(self.fd))
            if path != self.stat_identity or handle != self.stat_identity:
                raise SnapshotChanged("Activated checkpoint path/descriptor identity changed")
            if path["size"] != row["payload_bytes"]:
                raise SnapshotChanged("Activated checkpoint byte size changed")
            return entry
        except SnapshotChanged:
            raise
        except (OSError, ValueError, TypeError, KeyError) as error:
            raise SnapshotChanged("Activated checkpoint cannot be validated") from error

    def load(self, expected, read):
        entry = self.verify(expected)
        try:
            result = read(entry.path, entry.metadata)
        finally:
            # Also check after a failed native restore; a mutation must invalidate
            # the session even when the loader raises a nominally retryable error.
            self.verify(entry)
        return result

    def close(self):
        fd, self.fd = self.fd, None
        if fd is not None:
            os.close(fd)
