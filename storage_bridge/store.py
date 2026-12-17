"""Bounded, lossless checkpoint persistence (one process per store directory).

Hashes select candidates; complete canonical identity and token sequences decide
whether reuse is allowed. The byte budget covers checkpoint payloads and their
canonical metadata, not SQLite pages, temporary write space, or OS file caches.
Writers/readers are trusted adapter callbacks. This is an integrity check against
accidental corruption, not a hostile-process security boundary.
"""
from __future__ import annotations

from dataclasses import dataclass
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import time
from typing import Any, Callable
import uuid


SCHEMA = "storage-bridge-checkpoint-v1"
_KEY = re.compile(r"[0-9a-f]{32}\Z")
_OWN_FILE = re.compile(r"(?:\.tmp-)?[0-9a-f]{32}\.safetensors\Z")


class CacheMiss(Exception):
    """The requested checkpoint is unavailable or is no longer this entry."""


class CacheCorrupt(CacheMiss):
    """A checkpoint failed validation and was removed from the index."""


def canonical_json(value: Any) -> str:
    """Type-preserving JSON identity; no NaN, non-string keys, or coercions."""
    def validate(item: Any) -> None:
        if item is None or type(item) in (str, bool, int, float):
            return
        if type(item) is list:
            for child in item:
                validate(child)
            return
        if type(item) is dict:
            if any(type(key) is not str for key in item):
                raise TypeError("Identity dictionary keys must be strings")
            for child in item.values():
                validate(child)
            return
        raise TypeError(f"Unsupported identity value: {type(item).__name__}")

    validate(value)
    return json.dumps(value, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=True, allow_nan=False)


def _digest(value: str) -> str:
    """Index accelerator only; collisions must never authorize reuse."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _metadata_digest(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def _token_hash_finish(digest) -> str:
    """Finish canonical JSON list hashing without changing the running hash."""
    complete = digest.copy()
    complete.update(b"]")
    return complete.hexdigest()


def _token_hashes(tokens: list[int], chunk_size: int) -> list[tuple[int, str]]:
    """Hash aligned prefixes in one token pass; memory scales with the request."""
    digest = hashlib.sha256(b"[")
    result = []
    for index, token in enumerate(tokens):
        if index:
            digest.update(b",")
        digest.update(str(token).encode("ascii"))
        if (index + 1) % chunk_size == 0:
            result.append((index + 1, _token_hash_finish(digest)))
    return result


def _token_digest(tokens: list[int]) -> str:
    return (_token_hashes(tokens, len(tokens))[0][1] if tokens
            else _token_hash_finish(hashlib.sha256(b"[")))


def _file_digest(path: Path) -> str:
    digest = hashlib.sha256()
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    with os.fdopen(os.open(path, flags), "rb") as handle:
        if not stat.S_ISREG(os.fstat(handle.fileno()).st_mode):
            raise ValueError("Checkpoint must be a regular file")
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _tokens(value: Any) -> list[int]:
    result = list(value)
    if any(type(token) is not int or token < 0 for token in result):
        raise ValueError("Token IDs must be nonnegative integers")
    return result


@dataclass(frozen=True)
class Entry:
    key: str
    metadata: dict
    path: Path
    size_bytes: int

    @property
    def tokens(self) -> list[int]:
        return list(self.metadata["tokens"])


class PrefixStore:
    """SQLite index plus atomic checkpoint files, with persistent LRU eviction.

    A nonblocking advisory lock rejects a second instance using this directory.
    Calls on one instance must be serialized by its owner. Opening the directory
    reconciles interrupted writes and normally enforces the requested budget.
    ``enforce_budget=False`` lets an owning application validate identity and
    reject an undersized budget before opening would evict committed state.
    """

    def __init__(self, root: Path, max_bytes: int, *, enforce_budget: bool = True):
        if type(max_bytes) is not int or max_bytes < 0:
            raise ValueError("max_bytes must be a nonnegative integer")
        if type(enforce_budget) is not bool:
            raise ValueError("enforce_budget must be boolean")
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self.max_bytes = max_bytes
        self._closed = False
        self._db = None
        self._counts = dict(hits=0, misses=0, writes=0, evictions=0,
                            corruptions=0, rejected_oversize=0)
        self._lock = (self.root / ".store.lock").open("a+b")
        try:
            fcntl.flock(self._lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            # The owner (StateBridge uses an RLock) serializes calls, which may
            # arrive on different application threads without sharing a cursor.
            self._db = sqlite3.connect(self.root / "index.sqlite3", check_same_thread=False)
            self._db.row_factory = sqlite3.Row
            self._db.execute("PRAGMA journal_mode=DELETE")
            self._db.execute("PRAGMA synchronous=FULL")
            self._db.executescript("""
                CREATE TABLE IF NOT EXISTS entries (
                    key TEXT PRIMARY KEY, kind TEXT NOT NULL,
                    identity_hash TEXT NOT NULL, identity_json TEXT NOT NULL,
                    session_id TEXT, token_count INTEGER NOT NULL,
                    metadata_json TEXT NOT NULL, metadata_sha256 TEXT NOT NULL,
                    payload_sha256 TEXT NOT NULL, payload_bytes INTEGER NOT NULL,
                    metadata_bytes INTEGER NOT NULL, accessed INTEGER NOT NULL
                );
                CREATE INDEX IF NOT EXISTS prefix_lookup
                    ON entries(kind, identity_hash, token_count DESC);
                CREATE INDEX IF NOT EXISTS session_lookup
                    ON entries(kind, identity_hash, session_id);
                CREATE TABLE IF NOT EXISTS sessions (
                    identity_hash TEXT NOT NULL, identity_json TEXT NOT NULL,
                    session_id TEXT NOT NULL,
                    PRIMARY KEY(identity_json, session_id)
                );
                CREATE INDEX IF NOT EXISTS known_session_lookup
                    ON sessions(identity_hash, session_id);
                INSERT OR IGNORE INTO sessions
                    SELECT identity_hash, identity_json, session_id FROM entries
                    WHERE kind='session' AND session_id IS NOT NULL;
            """)
            # Add the request-token index when opening an older prototype store.
            columns = {row[1] for row in self._db.execute("PRAGMA table_info(entries)")}
            if "tokens_hash" not in columns:
                with self._db:
                    self._db.execute("ALTER TABLE entries ADD COLUMN tokens_hash TEXT")
                    for row in self._db.execute("SELECT key, metadata_json FROM entries"):
                        try:
                            tokens_hash = _token_digest(_tokens(json.loads(row["metadata_json"])["tokens"]))
                        except (KeyError, ValueError, TypeError):
                            tokens_hash = "invalid"
                        self._db.execute("UPDATE entries SET tokens_hash=? WHERE key=?",
                                         (tokens_hash, row["key"]))
            self._db.executescript("""
                CREATE INDEX IF NOT EXISTS exact_prefix_lookup
                    ON entries(kind, identity_hash, tokens_hash, token_count);
                CREATE INDEX IF NOT EXISTS lru_order ON entries(accessed, key);
            """)
            self._cleanup_orphans()
            if enforce_budget:
                self._enforce_budget()
        except BaseException:
            if self._db is not None:
                self._db.close()
            self._lock.close()
            self._closed = True
            raise

    def _check_open(self) -> None:
        if self._closed:
            raise RuntimeError("Store is closed")

    def _path(self, key: str) -> Path:
        if type(key) is not str or not _KEY.fullmatch(key):
            raise ValueError("Invalid checkpoint key")
        return self.root / f"{key}.safetensors"

    def _fsync_directory(self) -> None:
        descriptor = os.open(self.root, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)

    def _cleanup_orphans(self) -> None:
        changed = False
        with os.scandir(self.root) as paths:
            for item in paths:
                if not _OWN_FILE.fullmatch(item.name):
                    continue
                key = item.name.removesuffix(".safetensors")
                known = (not item.name.startswith(".tmp-") and self._db.execute(
                    "SELECT 1 FROM entries WHERE key=?", (key,)).fetchone() is not None)
                if not known and (item.is_file(follow_symlinks=False) or item.is_symlink()):
                    Path(item.path).unlink(missing_ok=True)
                    changed = True
        if changed:
            self._fsync_directory()

    def _delete_files(self, keys: list[str]) -> None:
        changed = False
        for key in keys:
            # Corrupt database keys must never become arbitrary filesystem paths.
            if type(key) is str and _KEY.fullmatch(key):
                self._path(key).unlink(missing_ok=True)
                changed = True
        if changed:
            self._fsync_directory()

    def _budget_victims(self) -> list[str]:
        """Delete index victims inside the caller's transaction; files follow commit."""
        total = self._db.execute(
            "SELECT COALESCE(SUM(payload_bytes + metadata_bytes), 0) FROM entries"
        ).fetchone()[0]
        victims = []
        for row in self._db.execute(
                "SELECT key, payload_bytes + metadata_bytes AS bytes "
                "FROM entries ORDER BY accessed, key"):
            if total <= self.max_bytes:
                break
            victims.append(row["key"])
            total -= row["bytes"]
            self._db.execute("DELETE FROM entries WHERE key=?", (row["key"],))
        return victims

    def _enforce_budget(self) -> None:
        with self._db:
            victims = self._budget_victims()
        self._counts["evictions"] += len(victims)
        self._delete_files(victims)

    def _touch(self, key: str) -> None:
        previous = self._db.execute("SELECT COALESCE(MAX(accessed), 0) FROM entries").fetchone()[0]
        with self._db:
            self._db.execute("UPDATE entries SET accessed=? WHERE key=?",
                             (max(time.time_ns(), previous + 1), key))

    def _evict_corrupt(self, key: str) -> None:
        with self._db:
            self._db.execute("DELETE FROM entries WHERE key=?", (key,))
        self._counts["corruptions"] += 1
        self._delete_files([key])

    def _entry(self, row: sqlite3.Row) -> Entry:
        try:
            path = self._path(row["key"])
            raw = row["metadata_json"]
            if _metadata_digest(raw) != row["metadata_sha256"]:
                raise ValueError("Metadata checksum mismatch")
            metadata = json.loads(raw)
            if canonical_json(metadata) != raw:
                raise ValueError("Metadata is not canonical")
            required = {"schema", "kind", "identity", "tokens", "session_id"}
            if set(metadata) not in (required, required | {"extra"}):
                raise ValueError("Invalid metadata fields")
            if "extra" in metadata and type(metadata["extra"]) is not dict:
                raise ValueError("Extra metadata must be a dictionary")
            if metadata["schema"] != SCHEMA or metadata["kind"] != row["kind"]:
                raise ValueError("Schema or kind mismatch")
            identity = canonical_json(metadata["identity"])
            if type(metadata["identity"]) is not dict or identity != row["identity_json"]:
                raise ValueError("Identity metadata mismatch")
            if _digest(identity) != row["identity_hash"]:
                raise ValueError("Identity index mismatch")
            if type(metadata["tokens"]) is not list:
                raise ValueError("Token metadata must be a list")
            if len(_tokens(metadata["tokens"])) != row["token_count"]:
                raise ValueError("Token count mismatch")
            if _token_digest(metadata["tokens"]) != row["tokens_hash"]:
                raise ValueError("Token index mismatch")
            if metadata["session_id"] != row["session_id"]:
                raise ValueError("Session mismatch")
            if row["payload_bytes"] < 0 or row["metadata_bytes"] != len(raw.encode("utf-8")):
                raise ValueError("Invalid byte accounting")
            return Entry(row["key"], metadata, path, row["payload_bytes"])
        except (ValueError, TypeError, KeyError, OverflowError, AttributeError) as error:
            self._evict_corrupt(row["key"])
            raise CacheCorrupt(f"Invalid checkpoint metadata: {error}") from error

    def put(self, kind: str, identity: dict, tokens: list[int],
            write: Callable[[Path, dict], None], session_id: str | None = None,
            extra: dict | None = None) -> Entry | None:
        self._check_open()
        if type(kind) is not str or not kind:
            raise ValueError("kind must be a nonempty string")
        if type(identity) is not dict:
            raise TypeError("identity must be a dictionary")
        if session_id is not None and (type(session_id) is not str or not session_id):
            raise ValueError("session_id must be a nonempty string when supplied")
        if kind == "session" and session_id is None:
            raise ValueError("Session checkpoints require session_id")
        identity_json = canonical_json(identity)
        metadata = dict(schema=SCHEMA, kind=kind, identity=json.loads(identity_json),
                        tokens=_tokens(tokens), session_id=session_id)
        if extra is not None:
            if type(extra) is not dict:
                raise TypeError("extra must be a dictionary when supplied")
            metadata["extra"] = json.loads(canonical_json(extra))
        raw = canonical_json(metadata)
        metadata_bytes = len(raw.encode("utf-8"))
        if metadata_bytes > self.max_bytes:
            self._counts["rejected_oversize"] += 1
            return None
        key = uuid.uuid4().hex
        temporary = self.root / f".tmp-{key}.safetensors"
        destination = self._path(key)
        committed = False
        try:
            write(temporary, json.loads(raw))
            if not stat.S_ISREG(temporary.lstat().st_mode):
                raise ValueError("Adapter must write a regular checkpoint file")
            with temporary.open("rb") as handle:
                os.fsync(handle.fileno())
            size = temporary.stat().st_size
            if size + metadata_bytes > self.max_bytes:
                self._counts["rejected_oversize"] += 1
                return None
            checksum = _file_digest(temporary)
            os.replace(temporary, destination)
            self._fsync_directory()
            # Exact duplicate prefixes replace the old snapshot. A session ID
            # denotes the latest state only, scoped by complete identity.
            if kind == "session":
                candidates = self._db.execute(
                    "SELECT key FROM entries WHERE kind=? AND identity_hash=? "
                    "AND identity_json=? AND session_id=?",
                    (kind, _digest(identity_json), identity_json, session_id))
            else:
                candidates = self._db.execute(
                    "SELECT key FROM entries WHERE kind=? AND identity_hash=? "
                    "AND tokens_hash=? AND identity_json=? AND metadata_json=?",
                    (kind, _digest(identity_json), _token_digest(metadata["tokens"]),
                     identity_json, raw))
            duplicate_keys = [row["key"] for row in candidates]
            previous = self._db.execute("SELECT COALESCE(MAX(accessed), 0) FROM entries").fetchone()[0]
            with self._db:
                self._db.execute("""INSERT INTO entries
                                 (key, kind, identity_hash, identity_json, session_id, token_count,
                                  metadata_json, metadata_sha256, payload_sha256, payload_bytes,
                                  metadata_bytes, accessed, tokens_hash)
                                 VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                                 (key, kind, _digest(identity_json), identity_json, session_id,
                                  len(metadata["tokens"]), raw, _metadata_digest(raw), checksum,
                                  size, metadata_bytes, max(time.time_ns(), previous + 1),
                                  _token_digest(metadata["tokens"])))
                for old in duplicate_keys:
                    self._db.execute("DELETE FROM entries WHERE key=?", (old,))
                if kind == "session":
                    self._db.execute("INSERT OR IGNORE INTO sessions VALUES (?, ?, ?)",
                                     (_digest(identity_json), identity_json, session_id))
                # Admission and LRU removal commit together. Old and new files
                # may coexist during an atomic write, but the committed index
                # never temporarily advertises a budget-exceeding population.
                victims = self._budget_victims()
            committed = True
            self._delete_files(duplicate_keys + victims)
            self._counts["evictions"] += len(victims)
            self._counts["writes"] += 1
            return Entry(key, metadata, destination, size)
        finally:
            temporary.unlink(missing_ok=True)
            if not committed:
                destination.unlink(missing_ok=True)

    def find_prefix(self, identity: dict, tokens: list[int], chunk_size: int) -> Entry | None:
        self._check_open()
        if type(chunk_size) is not int or chunk_size <= 0:
            raise ValueError("chunk_size must be a positive integer")
        if type(identity) is not dict:
            raise TypeError("identity must be a dictionary")
        raw_identity = canonical_json(identity)
        request = _tokens(tokens)
        for length, tokens_hash in reversed(_token_hashes(request[:-1], chunk_size)):
            rows = self._db.execute(
                "SELECT * FROM entries WHERE kind='prefix' AND identity_hash=? "
                "AND tokens_hash=? AND token_count=? ORDER BY accessed DESC",
                (_digest(raw_identity), tokens_hash, length))
            for row in rows:
                if row["identity_json"] != raw_identity:
                    continue
                try:
                    entry = self._entry(row)
                except CacheCorrupt:
                    continue
                if entry.tokens != request[:length]:
                    continue
                self._touch(entry.key)
                self._counts["hits"] += 1
                return entry
        self._counts["misses"] += 1
        return None

    def find_session(self, identity: dict, session_id: str) -> Entry | None:
        self._check_open()
        if type(identity) is not dict:
            raise TypeError("identity must be a dictionary")
        if type(session_id) is not str or not session_id:
            raise ValueError("session_id must be a nonempty string")
        raw_identity = canonical_json(identity)
        rows = self._db.execute(
            "SELECT * FROM entries WHERE kind='session' AND identity_hash=? "
            "AND session_id=? ORDER BY accessed DESC",
            (_digest(raw_identity), session_id))
        for row in rows:
            if row["identity_json"] != raw_identity:
                continue
            try:
                entry = self._entry(row)
            except CacheCorrupt:
                continue
            self._touch(entry.key)
            self._counts["hits"] += 1
            return entry
        self._counts["misses"] += 1
        return None

    def known_session(self, identity: dict, session_id: str) -> bool:
        """Whether this exact identity/session has ever been persisted.

        Tombstones outlive payload eviction, corruption, and remove(). A caller
        can distinguish a new conversation from lost state and refuse silent
        stateless continuation. reset_session() explicitly forgets this record.
        Tombstone/index bytes are reported separately from the payload budget.
        """
        self._check_open()
        if type(identity) is not dict:
            raise TypeError("identity must be a dictionary")
        if type(session_id) is not str or not session_id:
            raise ValueError("session_id must be a nonempty string")
        raw_identity = canonical_json(identity)
        rows = self._db.execute(
            "SELECT identity_json FROM sessions WHERE identity_hash=? AND session_id=?",
            (_digest(raw_identity), session_id))
        return any(row["identity_json"] == raw_identity for row in rows)

    def reset_session(self, identity: dict, session_id: str) -> None:
        """Explicitly delete the latest payload and the known-session tombstone."""
        self._check_open()
        if type(identity) is not dict:
            raise TypeError("identity must be a dictionary")
        if type(session_id) is not str or not session_id:
            raise ValueError("session_id must be a nonempty string")
        raw_identity = canonical_json(identity)
        keys = [row["key"] for row in self._db.execute(
            "SELECT key FROM entries WHERE kind='session' AND identity_json=? AND session_id=?",
            (raw_identity, session_id))]
        with self._db:
            self._db.execute(
                "DELETE FROM entries WHERE kind='session' AND identity_json=? AND session_id=?",
                (raw_identity, session_id))
            self._db.execute("DELETE FROM sessions WHERE identity_json=? AND session_id=?",
                             (raw_identity, session_id))
        self._delete_files(keys)

    def load(self, entry: Entry, read: Callable[[Path, dict], Any]) -> Any:
        self._check_open()
        row = self._db.execute("SELECT * FROM entries WHERE key=?", (entry.key,)).fetchone()
        if row is None:
            raise CacheMiss("Checkpoint was evicted or replaced")
        stored = self._entry(row)
        if (entry.path != stored.path or entry.size_bytes != stored.size_bytes
                or canonical_json(entry.metadata) != canonical_json(stored.metadata)):
            raise CacheMiss("Entry handle does not match the current index")
        try:
            if stored.path.lstat().st_size != row["payload_bytes"]:
                raise ValueError("Checkpoint byte size mismatch")
            if _file_digest(stored.path) != row["payload_sha256"]:
                raise ValueError("Checkpoint checksum mismatch")
            result = read(stored.path, json.loads(row["metadata_json"]))
        except (OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            self._evict_corrupt(stored.key)
            raise CacheCorrupt(f"Checkpoint could not be loaded: {error}") from error
        # Resource exhaustion or an unexpected backend execution failure is not
        # evidence of corrupt persisted state. In particular, MemoryError and
        # RuntimeError propagate so the same checkpoint remains retryable.
        self._touch(stored.key)
        return result

    def remove(self, entry: Entry) -> None:
        self._check_open()
        self._path(entry.key)  # Validate before database mutation or filesystem use.
        with self._db:
            self._db.execute("DELETE FROM entries WHERE key=?", (entry.key,))
        self._delete_files([entry.key])

    def stats(self) -> dict:
        self._check_open()
        row = self._db.execute(
            "SELECT COUNT(*) AS entries, COALESCE(SUM(payload_bytes), 0) AS payload_bytes, "
            "COALESCE(SUM(metadata_bytes), 0) AS metadata_bytes FROM entries").fetchone()
        result = dict(row)
        sessions = self._db.execute(
            "SELECT COUNT(*) AS known_sessions, "
            "COALESCE(SUM(LENGTH(CAST(identity_json AS BLOB)) + "
            "LENGTH(CAST(session_id AS BLOB))), 0) AS session_metadata_bytes FROM sessions"
        ).fetchone()
        result.update(dict(sessions))
        result.update(budgeted_bytes=result["payload_bytes"] + result["metadata_bytes"],
                      max_bytes=self.max_bytes,
                      sqlite_bytes=sum(path.stat().st_size for path in self.root.glob("index.sqlite3*")
                                       if path.is_file()),
                      **self._counts)
        return result

    def close(self) -> None:
        if not self._closed:
            self._db.close()
            self._lock.close()
            self._closed = True

    def __enter__(self) -> PrefixStore:
        self._check_open()
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
