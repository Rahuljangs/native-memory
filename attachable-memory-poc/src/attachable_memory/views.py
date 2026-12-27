"""Selected memory views, lexical retrieval and dependency-bound native prefixes.

The content digest excludes the global revision. All-scope views depend on the
scope's membership; explicit views depend only on the named keys, including
their absence. These are current-record views, not learned or semantic memory.
"""
from __future__ import annotations

from collections import Counter, OrderedDict
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re
import tempfile
import time
from typing import Any

from .host import Answer, NativeMemoryHost, canonical, digest
from .store import MemoryFile


@dataclass(frozen=True)
class MemoryView:
    revision: int
    scope: str
    keys: tuple[str, ...] | None
    records: list[dict[str, Any]]
    missing_keys: list[str]
    text: str
    digest: str
    ephemeral: bool
    dependencies: dict[str, Any]


def build_view(memory: MemoryFile, scope="default", keys=None, overrides=None) -> MemoryView:
    """Capture current selected facts; hypothetical text contains effective values only.

    None keys means all active records in the scope. [] is an explicitly empty
    selection. Overrides outside an explicit selection are rejected, not silently
    included. Base-value provenance remains in dependencies, outside prompt text.
    """
    if overrides is not None and not isinstance(overrides, dict):
        raise TypeError("overrides must be a dict or None")
    revision, dependencies = memory.view_snapshot(scope, keys)
    keys = dependencies["keys"]
    records = {row["key"]: dict(row) for row in dependencies["records"]}
    missing = {row["key"]: dict(row) for row in dependencies["missing"]}
    for key, value in (overrides or {}).items():
        if not isinstance(key, str) or not key:
            raise ValueError("override keys must be nonempty strings")
        if keys is not None and key not in keys:
            raise ValueError("An override must belong to the explicit key selection")
        records[key] = {"key": key, "value": json.loads(canonical(value)),
                        "source": "hypothetical override", "scope": scope,
                        "record_revision": None, "persistent": False}
        missing.pop(key, None)
    ordered = [records[key] for key in sorted(records)]
    absent = [missing[key] for key in sorted(missing)]
    ephemeral = overrides is not None
    content = {"schema": "memory-view-text-v1", "scope": scope,
               "selection": {"kind": "all" if keys is None else "keys", "keys": keys},
               "ephemeral": ephemeral, "records": ordered, "missing": absent}
    # The scope revision detects membership ABA while staying independent of
    # writes to other scopes. It is not the database's global revision.
    if keys is None:
        content["scope_revision"] = dependencies["scope_revision"]
    text = canonical(content)
    return MemoryView(revision, scope, None if keys is None else tuple(keys),
                      ordered, sorted(missing), text, hashlib.sha256(text.encode()).hexdigest(),
                      ephemeral, dependencies)


class BM25Retriever:
    """Small deterministic lexical BM25 over current JSON records in one scope.

    Each query reads a fresh snapshot. Positive-overlap results only are returned;
    zero-match queries produce an empty selection. No oracle or expected answer
    is accepted. Ranking uses keys, values and source labels; ties use key order.
    """

    def __init__(self, memory: MemoryFile, scope="default", *, k1=1.5, b=0.75):
        if not isinstance(scope, str) or not scope:
            raise ValueError("scope must be nonempty text")
        if not isinstance(k1, (int, float)) or not math.isfinite(k1) or k1 <= 0:
            raise ValueError("k1 must be positive and finite")
        if not isinstance(b, (int, float)) or not math.isfinite(b) or not 0 <= b <= 1:
            raise ValueError("b must be finite and between zero and one")
        self.memory, self.scope, self.k1, self.b = memory, scope, k1, b

    @staticmethod
    def _terms(text):
        return re.findall(r"[^\W_]+", text.casefold(), flags=re.UNICODE)

    def rank(self, query: str, k: int = 4) -> list[dict[str, Any]]:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be nonempty text")
        if type(k) is not int or k < 0:
            raise ValueError("k must be a nonnegative integer")
        if k == 0:
            return []
        snapshot = self.memory.snapshot(self.scope)
        documents = []
        frequencies = Counter()
        for row in snapshot.records:
            terms = self._terms(row["key"] + " " + canonical(row["value"]) + " " + row["source"])
            counts = Counter(terms)
            documents.append((row, counts, len(terms)))
            frequencies.update(counts.keys())
        if not documents:
            return []
        average = sum(length for _, _, length in documents) / len(documents)
        results = []
        for row, counts, length in documents:
            score = 0.0
            for term in sorted(set(self._terms(query))):
                frequency = counts[term]
                if frequency:
                    inverse = math.log1p((len(documents) - frequencies[term] + 0.5)
                                         / (frequencies[term] + 0.5))
                    score += inverse * frequency * (self.k1 + 1) / (
                        frequency + self.k1 * (1 - self.b + self.b * length / average))
            if score > 0:
                results.append({"key": row["key"], "source": row["source"], "scope": self.scope,
                                "record_revision": row["record_revision"],
                                "snapshot_revision": snapshot.revision, "score": score})
        return sorted(results, key=lambda row: (-row["score"], row["key"]))[:k]

    def select(self, query: str, k: int = 4) -> list[str]:
        return [row["key"] for row in self.rank(query, k)]


@dataclass
class ViewAnswer(Answer):
    scope: str
    selected_keys: list[str]
    missing_keys: list[str]
    citations: list[dict[str, Any]]
    artifact_admitted: bool


class ViewMemoryHost(NativeMemoryHost):
    """Serial native inference with persistent selected-record dependency checks.

    Generation never updates facts. Artifacts use bounded FIFO admission;
    retained hot prefixes use bounded LRU admission by backend state bytes.
    Active inference, model weights, temporary serialization copies and SQLite
    allocated/free pages are outside those retention budgets.
    """

    def __init__(self, backend, *, artifact_max_entries=8, artifact_max_bytes=256 * 1024**2,
                 hot_max_entries=4, hot_max_bytes=128 * 1024**2):
        super().__init__(backend)
        for bound in (artifact_max_entries, artifact_max_bytes, hot_max_entries, hot_max_bytes):
            if type(bound) is not int or bound < 0:
                raise ValueError("cache bounds must be nonnegative integers")
        self.artifact_max_entries, self.artifact_max_bytes = artifact_max_entries, artifact_max_bytes
        self.hot_max_entries, self.hot_max_bytes = hot_max_entries, hot_max_bytes
        self._hot = OrderedDict()
        self._backend_identity = canonical(backend.identity)

    def clear_hot(self):
        self._hot.clear()

    def _remember_hot(self, key, metadata, state):
        size = self.backend.state_bytes(state)
        if type(size) is not int or size < 0:
            raise ValueError("backend state_bytes must be a nonnegative integer")
        if self.hot_max_entries == 0 or size > self.hot_max_bytes:
            return False
        while self._hot and (len(self._hot) >= self.hot_max_entries
                             or sum(row[2] for row in self._hot.values()) + size > self.hot_max_bytes):
            self._hot.popitem(last=False)
        self._hot[key] = (metadata, self.backend.clone_state(state), size)
        return True

    def ask(self, memory: MemoryFile | None, question: str, *, scope="default", keys=None,
            overrides=None, mode="disk", max_tokens=32) -> ViewAnswer:
        if mode not in {"disk", "fresh", "hot"}:
            raise ValueError("mode must be disk, fresh, or hot")
        if memory is None and (keys is not None or overrides is not None):
            raise ValueError("keys and overrides require an attached memory")
        if canonical(self.backend.identity) != self._backend_identity:
            raise ValueError("Backend identity changed during the host lifetime")
        if type(max_tokens) is not int or max_tokens < 1:
            raise ValueError("max_tokens must be a positive integer")
        started = time.perf_counter()
        view = build_view(memory, scope, keys, overrides) if memory is not None else None
        prefix, suffix = self._tokens(view, question)
        if len(prefix) + len(suffix) + max_tokens > self.backend.max_context_tokens:
            raise ValueError("Attached memory and request exceed this model's context limit")
        metadata = {"schema": "attachable-memory-view-native-v1", "model": self.model_identity,
                    "backend": json.loads(self._backend_identity),
                    "view_digest": view.digest if view else None,
                    "dependencies": view.dependencies if view else None,
                    "prefix_tokens": prefix}
        key = digest(metadata)
        prepared = time.perf_counter()
        source, admitted = "fresh", False
        eligible = view is not None and not view.ephemeral
        if eligible and mode == "hot" and key in self._hot:
            binding, saved, _ = self._hot[key]
            if binding != metadata:
                raise ValueError("Hot cache binding does not match requested view")
            self._hot.move_to_end(key)
            state = self.backend.clone_state(saved)
            source, admitted = "ram", True
        else:
            artifact = (memory.get_view_artifact(key, view.dependencies)
                        if eligible and mode == "disk" else None)
            if artifact is not None:
                record = artifact["metadata"]
                if record.get("binding") != metadata:
                    raise ValueError("Cached metadata does not match the selected memory view")
                if record.get("payload_sha256") != hashlib.sha256(artifact["payload"]).hexdigest():
                    raise ValueError("Cached tensor payload checksum mismatch")
                with tempfile.TemporaryDirectory(prefix="nmem-view-read-") as directory:
                    path = Path(directory) / "state.safetensors"
                    path.write_bytes(artifact["payload"])
                    state = self.backend.load_state(path, metadata)
                source, admitted = "disk", True
            else:
                state = self._prefill(prefix)
                if eligible and mode == "disk":
                    with tempfile.TemporaryDirectory(prefix="nmem-view-write-") as directory:
                        path = Path(directory) / "state.safetensors"
                        self.backend.save_state(state, path, metadata)
                        payload = path.read_bytes()
                        record = {"binding": metadata, "payload_sha256": hashlib.sha256(payload).hexdigest()}
                        admitted = memory.put_view_artifact(
                            key, payload, record, view.dependencies,
                            max_entries=self.artifact_max_entries, max_bytes=self.artifact_max_bytes)
                    source = "compiled" if admitted else "compiled_unstored"
                elif eligible and mode == "hot":
                    admitted = self._remember_hot(key, metadata, state)
                    source = "ram_compiled" if admitted else "ram_unstored"
        if self.backend.offset(state) != len(prefix):
            raise ValueError("Restored state offset does not match the exact prefix")
        ready = time.perf_counter()
        result = self.backend.generate(state, suffix, max_tokens)
        generated = time.perf_counter()
        text = self.backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
        finished = time.perf_counter()
        return ViewAnswer(
            text=text, token_ids=result.token_ids, memory_revision=view.revision if view else None,
            memory_digest=view.digest if view else None, model_identity=self.model_identity,
            cache_source=source, prefix_tokens=len(prefix),
            reused_tokens=len(prefix) if source in {"disk", "ram"} else 0,
            suffix_tokens=len(suffix), artifact_key=key if eligible else None,
            hypothetical=view.ephemeral if view else False,
            timings={"prepare_seconds": prepared - started, "restore_or_prefill_seconds": ready - prepared,
                     "generate_seconds": generated - ready, "decode_seconds": finished - generated,
                     "request_seconds": finished - started},
            scope=scope, selected_keys=[row["key"] for row in view.records] if view else [],
            missing_keys=view.missing_keys if view else [],
            citations=[{name: row[name] for name in ("key", "source", "record_revision")}
                       for row in view.records] if view else [], artifact_admitted=admitted)
