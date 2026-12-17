"""Durable causal state for Tacit's trained one-forward choice decisions.

One directory contains one immutable tenant/version. Compilation stores native
KV once; normal decisions tokenize only the query and fixed template tail, load
that state, and execute one suffix forward. No retrieval, training, generated
tokens, automatic truncation, or idle tensor retention occurs. Raw text remains
available for explicit audits and fresh controls. This is bounded native context,
not an unbounded memory architecture or a certificate of semantic correctness.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
import os
from pathlib import Path
import threading
import uuid

from storage_bridge.store import CacheMiss, PrefixStore, canonical_json
from .prompt import TacitChoicePrompt, DecisionPrefixMismatch
from .readout import MLXChoiceReadout

SCHEMA = "native-tacit-choice-memory-v1"
SESSION_ID = "decision"


class DecisionIdentityMismatch(ValueError):
    pass


class DecisionStateUnavailable(RuntimeError):
    pass


class DecisionCapacityError(RuntimeError):
    pass


class DecisionFinalizationError(RuntimeError):
    def __init__(self, committed_snapshot_id=None):
        self.committed_snapshot_id = committed_snapshot_id
        super().__init__("Backend cleanup failed; " + (
            f"snapshot {committed_snapshot_id} was committed" if committed_snapshot_id
            else "no update was committed"))


@dataclass
class CompileReceipt:
    snapshot_id: str
    memory_tokens: int
    operation_lengths: list[int]
    compiled: bool
    warnings: list[str] = field(default_factory=list)


@dataclass
class Decision:
    answer: str
    index: int
    options: list[str]
    labels: list[str]
    label_token_ids: list[int]
    label_logits: list[float]
    probabilities: list[float]
    label_mass: float
    full_logprobs: list[float] | None
    snapshot_id: str
    memory_tokens: int
    input_suffix_tokens: int
    processed_tokens: int
    state_offset: int
    mode: str
    generated_tokens: int = 0


def execution_policy():
    root = Path(__file__).parent
    return {"schema": SCHEMA, "sources": {
        name: hashlib.sha256((root / name).read_bytes()).hexdigest()
        for name in ("core.py", "prompt.py", "readout.py")},
        "prefix": "immutable tenant/version; native causal KV; no inactive tensor cache",
        "readout": "one suffix forward, at most 512 tokens; no generated tokens",
        "probabilities": "label softmax float64; full-vocabulary normalizer float32; uncalibrated",
        "tie_break": "first supplied option"}


class DecisionMemory:
    """Serialized, explicit state selection. Backend use must also be exclusive.

    Weights and tokenizer internals must remain immutable for this backend's
    lifetime. The store's hashes detect accidental corruption, not a malicious
    writer with filesystem access. Changing tenant/version requires a different
    directory; version replacement is deliberately not an implicit operation.
    """

    session_id = SESSION_ID

    def __init__(self, backend, store_dir, disk_budget_bytes, *, tenant_id, version, readout=None):
        for key, value in (("tenant_id", tenant_id), ("version", version)):
            if type(value) is not str or not value:
                raise ValueError(f"{key} must be a nonempty string")
        self.backend = backend
        self.tenant_id, self.version = tenant_id, version
        self.readout = readout if readout is not None else MLXChoiceReadout()
        self.prompt = TacitChoicePrompt(backend.tokenizer)
        self._base_identity = canonical_json(backend.identity)
        self._reader_identity = canonical_json(self.readout.identity)
        self._policy = execution_policy()
        self._chunk = backend.chunk_size
        self._context = backend.max_context_tokens
        if type(self._chunk) is not int or self._chunk < 1 or type(self._context) is not int or self._context < 1:
            raise ValueError("Backend chunk size and context must be positive integers")
        self._manifest = {"schema": SCHEMA, "base_identity": self.identity,
                          "tenant_id": tenant_id, "version": version,
                          "execution_policy": self._policy, "prompt_identity": self.prompt.identity,
                          "readout_identity": json.loads(self._reader_identity),
                          "chunk_size": self._chunk, "max_context_tokens": self._context}
        self._lock = threading.Lock()
        self._closed = False
        self._committed_tokens = None
        self.store = PrefixStore(Path(store_dir), disk_budget_bytes, enforce_budget=False)
        try:
            manifest = self.store.root / "decision_memory.json"
            if manifest.exists():
                try:
                    saved = json.loads(manifest.read_text())
                    if canonical_json(saved) != canonical_json(self._manifest):
                        raise ValueError("Manifest mismatch")
                except (OSError, ValueError, TypeError) as error:
                    raise DecisionIdentityMismatch("Tenant, version, model, tokenizer or reader identity changed") from error
            else:
                stats = self.store.stats()
                if stats["entries"] or stats["known_sessions"]:
                    raise DecisionIdentityMismatch("Existing checkpoint store has no decision manifest")
                tmp = self.store.root / ".decision_memory.tmp"
                try:
                    with tmp.open("w") as stream:
                        stream.write(canonical_json(self._manifest))
                        stream.flush()
                        os.fsync(stream.fileno())
                    os.replace(tmp, manifest)
                    self.store._fsync_directory()
                finally:
                    tmp.unlink(missing_ok=True)
            stats = self.store.stats()
            if stats["budgeted_bytes"] > disk_budget_bytes:
                raise DecisionCapacityError("Existing checkpoint exceeds budget; nothing was evicted")
            if stats["entries"] > 1 or stats["known_sessions"] > 1:
                raise DecisionIdentityMismatch("Decision directory contains foreign sessions")
            entry = self._entry(required=False)
            if entry is not None:
                # Once at open, verify metadata against the original tokenizer.
                tokens = self.prompt.prefix_tokens(entry.metadata["extra"]["state_text"])
                if tokens != entry.tokens:
                    raise DecisionPrefixMismatch("Saved tokens differ from the certified native prefix")
                self._committed_tokens = tokens
        except BaseException:
            self.store.close()
            self._closed = True
            raise

    @property
    def identity(self):
        return json.loads(self._base_identity)

    def _check(self):
        if self._closed:
            raise RuntimeError("Decision memory is closed")
        if (canonical_json(self.backend.identity) != self._base_identity
                or canonical_json(self.readout.identity) != self._reader_identity
                or self.backend.chunk_size != self._chunk
                or self.backend.max_context_tokens != self._context
                or self.tenant_id != self._manifest["tenant_id"]
                or self.version != self._manifest["version"]
                or execution_policy() != self._policy):
            raise DecisionIdentityMismatch("Execution identity changed")
        self.prompt.check(self.backend.tokenizer)

    def _entry(self, required=True):
        entry = self.store.find_session(self.identity, SESSION_ID)
        if entry is None:
            if self.store.known_session(self.identity, SESSION_ID):
                raise DecisionStateUnavailable("Committed decision state was lost or corrupted")
            if required:
                raise DecisionStateUnavailable("Compile this memory version before deciding")
            return None
        try:
            extra = entry.metadata["extra"]
            if extra["manifest"] != self._manifest or type(extra["state_text"]) is not str:
                raise ValueError("Invalid identity or state text")
            lengths = extra["operation_lengths"]
            if (type(lengths) is not list or not lengths
                    or any(type(n) is not int or not 1 <= n <= self._chunk for n in lengths)
                    or sum(lengths) != len(entry.tokens) or len(entry.tokens) > self._context
                    or not entry.tokens):
                raise ValueError("Invalid prefill ledger")
            if self._committed_tokens is not None and self._committed_tokens != entry.tokens:
                raise ValueError("Committed immutable token sequence changed")
        except (KeyError, TypeError, ValueError) as error:
            raise DecisionStateUnavailable("Checkpoint metadata is inconsistent") from error
        return entry

    def _release(self, receipt=None):
        try:
            self.backend.synchronize()
            self.backend.release_memory()
        except Exception as error:
            raise DecisionFinalizationError(receipt) from error

    def _load(self, entry):
        try:
            state = self.store.load(entry, self.backend.load_state)
            if self.backend.offset(state) != len(entry.tokens):
                raise ValueError("Restored position differs from compiled prefix")
            return state
        except (CacheMiss, ValueError) as error:
            raise DecisionStateUnavailable("Native decision checkpoint cannot be restored") from error

    def compile(self, state_text):
        if type(state_text) is not str:
            raise TypeError("state_text must be a string (empty is allowed)")
        with self._lock:
            self._check()
            existing = self._entry(required=False)
            if existing is not None:
                if existing.metadata["extra"]["state_text"] != state_text:
                    raise DecisionIdentityMismatch("Compiled versions are immutable; select a new version/directory")
                return CompileReceipt(existing.key, len(existing.tokens), existing.metadata["extra"]["operation_lengths"], False)
            tokens = self.prompt.prefix_tokens(state_text)
            self.prompt.audit(state_text, "Compilation boundary check?", ["first", "second"])
            if len(tokens) >= self._context:
                raise DecisionCapacityError("Memory prefix leaves no query context")
            state, receipt = None, None
            transaction = uuid.uuid4().hex
            try:
                state = self.backend.new_state()
                if self.backend.offset(state) != 0:
                    raise RuntimeError("New state must start at zero")
                lengths = []
                for offset in range(0, len(tokens), self._chunk):
                    block = tokens[offset:offset + self._chunk]
                    self.backend.prefill(state, block)
                    if self.backend.offset(state) != offset + len(block):
                        raise RuntimeError("Prefill offset mismatch")
                    lengths.append(len(block))
                self._check()
                extra = {"manifest": self._manifest, "state_text": state_text,
                         "operation_lengths": lengths, "transaction_id": transaction}
                warnings = []
                try:
                    entry = self.store.put("session", self.identity, tokens,
                        lambda path, metadata: self.backend.save_state(state, path, metadata),
                        session_id=SESSION_ID, extra=extra)
                except Exception as error:
                    latest = self.store.find_session(self.identity, SESSION_ID)
                    if latest is None or latest.metadata.get("extra", {}).get("transaction_id") != transaction:
                        raise
                    receipt = latest.key
                    verified = self._load(latest)
                    del verified
                    entry = latest
                    warnings.append(f"Committed checkpoint; post-commit cleanup raised {type(error).__name__}")
                if entry is None:
                    raise DecisionCapacityError("Compiled state exceeds disk budget")
                receipt = entry.key
                self._committed_tokens = tokens
                return CompileReceipt(entry.key, len(tokens), lengths, True, warnings)
            finally:
                state = None
                self._release(receipt)

    def _prepare(self, entry, question, options, capture_logprobs):
        if type(capture_logprobs) is not bool:
            raise TypeError("capture_logprobs must be boolean")
        suffix, opts, labels, ids = self.prompt.query(question, options)
        if len(suffix) > min(512, self._chunk):
            raise DecisionCapacityError("Question suffix exceeds the single-forward token limit")
        if len(entry.tokens) + len(suffix) > self._context:
            raise DecisionCapacityError("Compiled memory plus query exceeds native context")
        return suffix, opts, labels, ids

    def decide(self, question, options, capture_logprobs=False):
        return self._decide(question, options, "disk", capture_logprobs)

    def decide_fresh(self, question, options, *, mode="replay", capture_logprobs=False):
        if mode not in ("replay", "full"):
            raise ValueError("Fresh mode must be replay or full")
        return self._decide(question, options, mode, capture_logprobs)

    def _decide(self, question, options, mode, capture_logprobs):
        with self._lock:
            self._check()
            entry = self._entry()
            suffix, opts, labels, ids = self._prepare(entry, question, options, capture_logprobs)
            state = None
            try:
                if mode == "disk":
                    state = self._load(entry)
                else:
                    state = self.backend.new_state()
                    if self.backend.offset(state) != 0:
                        raise RuntimeError("New state must start at zero")
                    if mode == "replay":
                        offset = 0
                        for n in entry.metadata["extra"]["operation_lengths"]:
                            self.backend.prefill(state, entry.tokens[offset:offset + n])
                            offset += n
                            if self.backend.offset(state) != offset:
                                raise RuntimeError("Replayed prefill offset mismatch")
                expected = 0 if mode == "full" else len(entry.tokens)
                if self.backend.offset(state) != expected:
                    raise RuntimeError("Readout starts at the wrong prefix offset")
                inputs = entry.tokens + suffix if mode == "full" else suffix
                self._check()
                raw = self.readout.forward(self.backend, state, inputs, ids, capture_logprobs)
                final_offset = self.backend.offset(state)
                if final_offset != len(entry.tokens) + len(suffix):
                    raise RuntimeError("Readout did not consume exactly the decision input")
                self._check()
                logits = list(raw.label_logits)
                if len(logits) != len(opts) or any(not math.isfinite(x) for x in logits) or not math.isfinite(raw.log_normalizer):
                    raise ValueError("Nonfinite or malformed label readout")
                maximum = max(logits)
                total = math.fsum(math.exp(x - maximum) for x in logits)
                logsum = maximum + math.log(total)
                probabilities = [math.exp(x - maximum) / total for x in logits]
                mass = math.exp(logsum - raw.log_normalizer)
                if not math.isfinite(mass) or mass > 1 + 1e-4:
                    raise ValueError("Invalid full-vocabulary label mass")
                if capture_logprobs:
                    if (not isinstance(raw.full_logprobs, list) or not raw.full_logprobs
                            or any(not math.isfinite(x) for x in raw.full_logprobs)
                            or max(ids) >= len(raw.full_logprobs)):
                        raise ValueError("Invalid full-vocabulary probability capture")
                elif raw.full_logprobs is not None:
                    raise ValueError("Readout returned unsolicited full-vocabulary capture")
                index = max(range(len(opts)), key=lambda i: logits[i])
                return Decision(opts[index], index, opts, labels, ids, logits, probabilities,
                                min(mass, 1.0), raw.full_logprobs, entry.key, len(entry.tokens),
                                len(suffix), len(suffix) if mode == "disk" else final_offset,
                                final_offset, mode)
            finally:
                state = None
                self._release()

    def audit_prompt(self, question, options):
        """Explicit full-text/token parity check; normal decisions never do this."""
        with self._lock:
            self._check()
            entry = self._entry()
            full = self.prompt.audit(entry.metadata["extra"]["state_text"], question, options)
            if full[:len(entry.tokens)] != entry.tokens:
                raise DecisionPrefixMismatch("Full native prompt differs from saved prefix")
            return full

    def inspect(self):
        with self._lock:
            self._check()
            entry = self._entry(required=False)
            return {"snapshot_id": entry.key if entry else None,
                    "state_text": entry.metadata["extra"]["state_text"] if entry else None,
                    "token_ids": entry.tokens if entry else [],
                    "operation_lengths": entry.metadata["extra"]["operation_lengths"] if entry else [],
                    "manifest": json.loads(canonical_json(self._manifest)),
                    "disk": self.store.stats(), "inactive_tensor_bytes": 0}

    def close(self):
        with self._lock:
            if not self._closed:
                self.store.close()
                self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
