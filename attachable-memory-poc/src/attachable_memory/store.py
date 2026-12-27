"""Single-file SQLite memory with transactional revisions and disposable artifacts.

Snapshots are consistent point-in-time views, not locks held during inference.
Compile from a snapshot and pass its revision to put_artifact: a concurrent edit
then rejects the stale compilation. Returned snapshots/artifacts may become old
immediately after reading; callers must choose their inference consistency policy.
Deletion removes active facts but retains history; it is not secure erasure.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import json
import os
from pathlib import Path
import sqlite3
from typing import Any


APPLICATION_ID = 0x4E4D454D
FORMAT_VERSION = 1
VIEW_ARTIFACT_TYPE = "dependency-bound-view-v1"
VIEW_DEPENDENCY_SCHEMA = "memory-view-dependencies-v1"


class MemoryFormatError(ValueError):
    """The existing file is not a supported attachable-memory database."""


class StaleRevisionError(ValueError):
    """Memory changed after the artifact's source snapshot was captured."""


@dataclass(frozen=True)
class MemorySnapshot:
    revision: int
    scope: str
    records: list[dict[str, Any]]
    text: str
    digest: str
    ephemeral: bool


def _json(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), allow_nan=False)


def _name(value: str, label: str) -> str:
    if not isinstance(value, str) or not value:
        raise ValueError(f"{label} must be a nonempty string")
    return value


class MemoryFile:
    """Open/create a .nmem file. Use one instance per thread; use export to copy live files.

    All scopes share one revision. Mutations invalidate legacy artifacts;
    dependency-bound view artifacts survive only while their inputs still match.
    Closed files use SQLite DELETE journals, so the .nmem file alone is portable.
    Existing empty/foreign SQLite files are rejected, never silently initialized.
    """

    def __init__(self, path: str | os.PathLike[str]):
        self.path = Path(path)
        created = False
        try:
            descriptor = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        except FileExistsError:
            pass
        else:
            os.close(descriptor)
            created = True
        self._conn = sqlite3.connect(self.path, isolation_level=None, timeout=10)
        try:
            if created:
                self._initialize()
            self._validate()
            mode = self._conn.execute("PRAGMA journal_mode=DELETE").fetchone()[0]
            if mode.lower() != "delete":
                raise MemoryFormatError("DELETE journaling is required")
            self._conn.execute("PRAGMA synchronous=FULL")
        except Exception:
            self._conn.close()
            if created:
                self.path.unlink(missing_ok=True)
            raise

    @contextmanager
    def _transaction(self, *, write: bool = False):
        self._conn.execute("BEGIN IMMEDIATE" if write else "BEGIN")
        try:
            yield
            self._conn.execute("COMMIT")
        except BaseException:
            self._conn.execute("ROLLBACK")
            raise

    def _initialize(self):
        with self._transaction(write=True):
            self._conn.execute(f"PRAGMA application_id={APPLICATION_ID}")
            self._conn.execute(f"PRAGMA user_version={FORMAT_VERSION}")
            for statement in (
                "CREATE TABLE state (id INTEGER PRIMARY KEY CHECK(id=1), revision INTEGER NOT NULL)",
                "CREATE TABLE records (scope TEXT, key TEXT, value TEXT NOT NULL, source TEXT NOT NULL, "
                "revision INTEGER NOT NULL, PRIMARY KEY(scope,key))",
                "CREATE TABLE history (revision INTEGER PRIMARY KEY, scope TEXT NOT NULL, key TEXT NOT NULL, "
                "action TEXT NOT NULL, value TEXT NOT NULL, source TEXT NOT NULL)",
                "CREATE TABLE artifacts (key TEXT PRIMARY KEY, payload BLOB NOT NULL, "
                "metadata TEXT NOT NULL, revision INTEGER NOT NULL)",
            ):
                self._conn.execute(statement)
            self._conn.execute("INSERT INTO state VALUES (1,0)")

    def _validate(self):
        try:
            app_id = self._conn.execute("PRAGMA application_id").fetchone()[0]
            version = self._conn.execute("PRAGMA user_version").fetchone()[0]
            if app_id != APPLICATION_ID or version != FORMAT_VERSION:
                raise MemoryFormatError(f"Unsupported memory file identity/version: {app_id}/{version}")
            tables = {row[0] for row in self._conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            expected = {
                "state": ["id", "revision"],
                "records": ["scope", "key", "value", "source", "revision"],
                "history": ["revision", "scope", "key", "action", "value", "source"],
                "artifacts": ["key", "payload", "metadata", "revision"],
            }
            if tables != set(expected):
                raise MemoryFormatError("Unexpected memory-file tables")
            for table, columns in expected.items():
                if [row[1] for row in self._conn.execute(f"PRAGMA table_info({table})")] != columns:
                    raise MemoryFormatError(f"Unexpected schema for {table}")
            rows = self._conn.execute("SELECT id, revision FROM state").fetchall()
            if len(rows) != 1 or rows[0][0] != 1 or not isinstance(rows[0][1], int) or rows[0][1] < 0:
                raise MemoryFormatError("Invalid revision state")
        except sqlite3.DatabaseError as error:
            raise MemoryFormatError("Not a valid memory-file database") from error

    @property
    def revision(self) -> int:
        return self._conn.execute("SELECT revision FROM state WHERE id=1").fetchone()[0]

    def _advance(self) -> int:
        self._conn.execute("UPDATE state SET revision=revision+1 WHERE id=1")
        return self.revision

    @staticmethod
    def _view_keys(keys):
        if keys is None:
            return None
        if isinstance(keys, (str, bytes)):
            raise TypeError("keys must be a sequence of key names, not text")
        result = list(keys)
        for key in result:
            _name(key, "view key")
        return sorted(set(result))

    def _view_dependencies(self, scope, keys):
        """Read inside the caller's transaction. Missing-key revisions prevent ABA."""
        rows = self._conn.execute(
            "SELECT key,value,source,revision FROM records WHERE scope=? ORDER BY key",
            (scope,)).fetchall()
        selected = None if keys is None else set(keys)
        records = [{"key": key, "value": json.loads(value), "source": source,
                    "scope": scope, "record_revision": revision}
                   for key, value, source, revision in rows
                   if selected is None or key in selected]
        present = {record["key"] for record in records}
        missing = []
        for key in ([] if keys is None else keys):
            if key not in present:
                revision = self._conn.execute(
                    "SELECT COALESCE(MAX(revision),0) FROM history WHERE scope=? AND key=?",
                    (scope, key)).fetchone()[0]
                missing.append({"key": key, "last_revision": revision})
        scope_revision = None
        if keys is None:
            scope_revision = self._conn.execute(
                "SELECT COALESCE(MAX(revision),0) FROM history WHERE scope=?", (scope,)).fetchone()[0]
        return {"schema": VIEW_DEPENDENCY_SCHEMA, "scope": scope, "keys": keys,
                "records": records, "missing": missing, "scope_revision": scope_revision}

    def view_snapshot(self, scope="default", keys=None):
        """Atomically return global revision and exact selected-record dependencies.

        A None selection depends on every record and future membership in one
        scope. An explicit selection also records absent keys and their last
        mutation, so deletion/reinsertion cannot revive an earlier binding.
        """
        _name(scope, "scope")
        keys = self._view_keys(keys)
        with self._transaction():
            return self.revision, self._view_dependencies(scope, keys)

    def _dependencies_match(self, dependencies):
        if not isinstance(dependencies, dict) or dependencies.get("schema") != VIEW_DEPENDENCY_SCHEMA:
            return False
        try:
            scope = _name(dependencies["scope"], "scope")
            keys = self._view_keys(dependencies["keys"])
            return _json(self._view_dependencies(scope, keys)) == _json(dependencies)
        except (KeyError, TypeError, ValueError):
            return False

    def _invalidate_artifacts(self):
        """Called after a mutation in the same write transaction; unknown tags expire."""
        for key, encoded in self._conn.execute("SELECT key,metadata FROM artifacts").fetchall():
            try:
                metadata = json.loads(encoded)
                keep = (isinstance(metadata, dict)
                        and metadata.get("artifact_type") == VIEW_ARTIFACT_TYPE
                        and self._dependencies_match(metadata.get("dependencies")))
            except (TypeError, ValueError):
                keep = False
            if not keep:
                self._conn.execute("DELETE FROM artifacts WHERE key=?", (key,))

    def _put_record(self, key, encoded, source, scope):
        revision = self._advance()
        self._conn.execute("INSERT INTO records VALUES (?,?,?,?,?) ON CONFLICT(scope,key) "
                           "DO UPDATE SET value=excluded.value,source=excluded.source,revision=excluded.revision",
                           (scope, key, encoded, source, revision))
        self._conn.execute("INSERT INTO history VALUES (?,?,?,?,?,?)",
                           (revision, scope, key, "put", encoded, source))
        self._invalidate_artifacts()
        return revision

    def put(self, key: str, value: Any, source: str = "user", scope: str = "default") -> int:
        """Persist a JSON value; every successful put advances the global revision."""
        _name(key, "key"); _name(source, "source"); _name(scope, "scope")
        encoded = _json(value)
        with self._transaction(write=True):
            revision = self._put_record(key, encoded, source, scope)
        return revision

    def compare_and_put(self, key: str, value: Any, *, expected_revision: int,
                        source: str = "user", scope: str = "default") -> int:
        """Atomically write only if the global revision still equals the caller's view."""
        _name(key, "key"); _name(source, "source"); _name(scope, "scope")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a nonnegative integer")
        encoded = _json(value)
        with self._transaction(write=True):
            current = self.revision
            if current != expected_revision:
                raise StaleRevisionError(f"Expected revision {expected_revision}; current revision is {current}")
            return self._put_record(key, encoded, source, scope)

    def delete(self, key: str, scope: str = "default") -> int:
        """Remove the active fact, retaining history. Missing keys are a no-op."""
        _name(key, "key"); _name(scope, "scope")
        with self._transaction(write=True):
            old = self._conn.execute("SELECT value,source FROM records WHERE scope=? AND key=?",
                                     (scope, key)).fetchone()
            if old is None:
                return self.revision
            revision = self._advance()
            self._conn.execute("DELETE FROM records WHERE scope=? AND key=?", (scope, key))
            self._conn.execute("INSERT INTO history VALUES (?,?,?,?,?,?)",
                               (revision, scope, key, "delete", old[0], old[1]))
            self._invalidate_artifacts()
        return revision

    def snapshot(self, scope: str = "default", overrides: dict | None = None) -> MemorySnapshot:
        """Return effective records; hypothetical overrides never write to the file."""
        _name(scope, "scope")
        if overrides is not None and not isinstance(overrides, dict):
            raise TypeError("overrides must be a dict or None")
        with self._transaction():
            revision = self.revision
            rows = self._conn.execute("SELECT key,value,source,revision FROM records WHERE scope=? ORDER BY key",
                                      (scope,)).fetchall()
        records = {key: {"key": key, "value": json.loads(value), "source": source,
                         "scope": scope, "record_revision": changed}
                   for key, value, source, changed in rows}
        ephemeral = overrides is not None
        for key, value in (overrides or {}).items():
            _name(key, "override key")
            records[key] = {"key": key, "value": json.loads(_json(value)),
                            "source": "hypothetical override", "scope": scope,
                            "record_revision": None,
                            "provenance": {"persistent": False, "base_record": records.get(key)}}
        ordered = [records[key] for key in sorted(records)]
        text = _json({"kind": "hypothetical memory snapshot" if ephemeral else "persistent memory snapshot",
                      "revision": revision, "scope": scope, "ephemeral": ephemeral, "records": ordered})
        return MemorySnapshot(revision, scope, ordered, text,
                              hashlib.sha256(text.encode("utf-8")).hexdigest(), ephemeral)

    def put_artifact(self, key: str, payload: bytes, metadata: dict, expected_revision: int) -> None:
        """Attach model-specific bytes only if the source revision is still current."""
        _name(key, "artifact key")
        if not isinstance(payload, bytes) or not isinstance(metadata, dict):
            raise TypeError("payload must be bytes and metadata must be a dict")
        if type(expected_revision) is not int or expected_revision < 0:
            raise ValueError("expected_revision must be a nonnegative integer")
        encoded = _json(metadata)
        with self._transaction(write=True):
            current = self.revision
            if current != expected_revision:
                raise StaleRevisionError(f"Expected revision {expected_revision}; current revision is {current}")
            self._conn.execute("INSERT INTO artifacts VALUES (?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                               "payload=excluded.payload,metadata=excluded.metadata,revision=excluded.revision",
                               (key, payload, encoded, current))

    def get_artifact(self, key: str) -> dict | None:
        _name(key, "artifact key")
        row = self._conn.execute("SELECT a.payload,a.metadata,a.revision FROM artifacts a JOIN state s "
                                 "ON a.revision=s.revision WHERE s.id=1 AND a.key=?", (key,)).fetchone()
        return None if row is None else {"payload": row[0], "metadata": json.loads(row[1]), "revision": row[2]}

    def put_view_artifact(self, key: str, payload: bytes, metadata: dict, dependencies: dict,
                          *, max_entries: int = 8, max_bytes: int = 256 * 1024**2) -> bool:
        """Store a dependency-bound artifact, rejecting stale compilation atomically.

        The bounds cover live view payload+metadata bytes, not SQLite allocation
        or legacy artifacts. Oldest inserted view artifacts are evicted first.
        Oversized artifacts are not admitted; false means recompute next time.
        """
        _name(key, "artifact key")
        if not isinstance(payload, bytes) or not isinstance(metadata, dict):
            raise TypeError("payload must be bytes and metadata must be a dict")
        for value in (max_entries, max_bytes):
            if type(value) is not int or value < 0:
                raise ValueError("artifact bounds must be nonnegative integers")
        record = {"artifact_type": VIEW_ARTIFACT_TYPE, "dependencies": dependencies,
                  "value": metadata}
        encoded = _json(record)
        size = len(payload) + len(encoded.encode("utf-8"))
        with self._transaction(write=True):
            if not self._dependencies_match(dependencies):
                raise StaleRevisionError("Selected memory records changed during compilation")
            if max_entries == 0 or size > max_bytes:
                return False
            views = []
            for old_key, old_metadata, old_size in self._conn.execute(
                    "SELECT key,metadata,LENGTH(payload)+LENGTH(CAST(metadata AS BLOB)) "
                    "FROM artifacts ORDER BY rowid").fetchall():
                try:
                    old = json.loads(old_metadata)
                    is_view = isinstance(old, dict) and old.get("artifact_type") == VIEW_ARTIFACT_TYPE
                except (TypeError, ValueError):
                    is_view = False
                if is_view:
                    if not self._dependencies_match(old.get("dependencies")) or old_key == key:
                        self._conn.execute("DELETE FROM artifacts WHERE key=?", (old_key,))
                    else:
                        views.append((old_key, old_size))
            total = sum(item[1] for item in views)
            while views and (len(views) >= max_entries or total + size > max_bytes):
                old_key, old_size = views.pop(0)
                self._conn.execute("DELETE FROM artifacts WHERE key=?", (old_key,))
                total -= old_size
            self._conn.execute("INSERT INTO artifacts VALUES (?,?,?,?) ON CONFLICT(key) DO UPDATE SET "
                               "payload=excluded.payload,metadata=excluded.metadata,revision=excluded.revision",
                               (key, payload, encoded, self.revision))
        return True

    def get_view_artifact(self, key: str, dependencies: dict) -> dict | None:
        """Load only a supported subtype whose complete dependencies still match."""
        _name(key, "artifact key")
        with self._transaction():
            if not self._dependencies_match(dependencies):
                raise StaleRevisionError("Selected memory records changed before artifact lookup")
            row = self._conn.execute("SELECT payload,metadata,revision FROM artifacts WHERE key=?",
                                     (key,)).fetchone()
            if row is None:
                return None
            try:
                record = json.loads(row[1])
                valid = (isinstance(record, dict)
                         and record.get("artifact_type") == VIEW_ARTIFACT_TYPE
                         and _json(record.get("dependencies")) == _json(dependencies)
                         and isinstance(record.get("value"), dict))
            except (TypeError, ValueError):
                valid = False
            if not valid:
                raise MemoryFormatError("Artifact is not bound to the requested view")
            return {"payload": row[0], "metadata": record["value"], "revision": row[2]}

    def export(self, destination: str | os.PathLike[str], *, include_artifacts: bool = True) -> Path:
        """Back up to a new independent file; never overwrite the destination.

        include_artifacts=False removes optional model tensors and compacts only
        the exported copy. Facts, retained history, and revision are preserved;
        the source file is unchanged. This is not a history-erasure operation.
        """
        if type(include_artifacts) is not bool:
            raise TypeError("include_artifacts must be a bool")
        target = Path(destination)
        descriptor = os.open(target, os.O_CREAT | os.O_EXCL | os.O_RDWR, 0o600)
        os.close(descriptor)
        output = None
        try:
            output = sqlite3.connect(target, isolation_level=None)
            self._conn.backup(output)
            output.execute("PRAGMA journal_mode=DELETE")
            if not include_artifacts:
                output.execute("DELETE FROM artifacts")
                output.execute("VACUUM")
        except BaseException:
            if output is not None:
                output.close()
                output = None
            target.unlink(missing_ok=True)
            raise
        finally:
            if output is not None:
                output.close()
        return target

    def close(self) -> None:
        self._conn.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
