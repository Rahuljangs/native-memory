"""A serial, backend-neutral bridge for exact prefix and session state reuse."""
from collections import OrderedDict
from contextlib import contextmanager
from dataclasses import dataclass
import json
from pathlib import Path
import sqlite3
import threading
import time
import uuid
from typing import Any

from .store import CacheMiss, Entry, PrefixStore, canonical_json
from .types import Backend, BridgeResult, GenerationCancelled


@contextmanager
def _phase(timings, name):
    start = time.perf_counter()
    try:
        yield
    finally:
        timings[name] = timings.get(name, 0.0) + time.perf_counter() - start


class SessionCommitUnknown(RuntimeError):
    """A failed commit could not be reconciled; inspect session_receipt before retry."""

    def __init__(self, request_id):
        self.request_id = request_id
        super().__init__(f"Session commit status unknown for request {request_id}; inspect its receipt")


class SessionCommittedError(RuntimeError):
    """Persistence succeeded, but a later retention/cleanup/reporting step failed."""

    session_committed = True

    def __init__(self, request_id, receipt):
        self.request_id = request_id
        self.receipt = json.loads(canonical_json(receipt))
        super().__init__(f"Session committed for request {request_id}, but completion cleanup failed")


class SessionStateUnavailable(RuntimeError):
    """A known conversation cannot be continued with its exact saved state."""


class SessionHistoryMismatch(ValueError):
    """The supplied history is not a proper extension of the saved session."""


class SessionCapacityError(RuntimeError):
    """The new session state could not be committed within the disk budget."""


@dataclass
class _Resident:
    entry: Entry
    state: Any
    size: int


class StateBridge:
    """One model identity, one store directory, serial requests.

    ram_budget_bytes bounds retained inactive KV tensor allocations only. Model
    weights, the active request, temporary copies, Python metadata and operating
    system caches are outside it. Disk budget covers committed payload+entry
    metadata; SQLite/index/tombstones and temporary atomic-write space are extra.

    Stateless generate() matches native full-prompt greedy execution. An explicit
    session_id instead follows native incremental execution: each request must
    supply the COMPLETE prior input+output history followed by new input. Lost
    incremental state raises, because recomputation can change the numerical
    execution. reset_session() explicitly starts a new full-prompt reference.
    """

    def __init__(self, backend: Backend, store_dir: str | Path,
                 disk_budget_bytes: int, ram_budget_bytes: int = 0,
                 grow: bool = True):
        if type(ram_budget_bytes) is not int or ram_budget_bytes < 0:
            raise ValueError("ram_budget_bytes must be a nonnegative integer")
        if type(grow) is not bool:
            raise TypeError("grow must be boolean")
        if type(backend.chunk_size) is not int or backend.chunk_size < 1:
            raise ValueError("Backend chunk size must be positive")
        self.backend = backend
        self._chunk_size = backend.chunk_size
        self._context_tokens = backend.max_context_tokens
        self._identity_json = canonical_json(backend.identity)
        self.identity = json.loads(self._identity_json)
        self.store = PrefixStore(Path(store_dir), disk_budget_bytes)
        self.ram_budget_bytes = ram_budget_bytes
        self.grow = grow
        self._ram: OrderedDict[str, _Resident] = OrderedDict()
        self._ram_bytes = 0
        self._closed = False
        self._active = False
        self._lock = threading.RLock()
        self._counts = dict(requests=0, cache_hits=0, reused_tokens=0,
                            admitted_prefixes=0, session_saves=0, ram_evictions=0)

    def _check(self):
        if self._closed:
            raise RuntimeError("Bridge is closed")
        if canonical_json(self.backend.identity) != self._identity_json:
            raise ValueError("Backend numerical identity changed; open a new bridge")
        if canonical_json(self.identity) != self._identity_json:
            raise ValueError("Bridge identity must not be mutated")
        if (self.backend.chunk_size != self._chunk_size or
                self.backend.max_context_tokens != self._context_tokens):
            raise ValueError("Backend operation configuration changed; open a new bridge")

    def set_growth(self, enabled: bool):
        """Freeze/unfreeze persistent admission; reading existing prefixes works."""
        with self._lock:
            self._check()
            self._check_idle()
            if type(enabled) is not bool:
                raise TypeError("enabled must be boolean")
            self.grow = enabled

    def _drop_ram(self, key):
        item = self._ram.pop(key, None)
        if item is not None:
            self._ram_bytes -= item.size
        return item

    def _remember(self, entry, state, *, clone):
        # Invalidate old session snapshots even when the new state cannot fit
        # or retention fails. A newer committed disk state must take priority.
        if entry.metadata['kind'] == 'session':
            for key, old in list(self._ram.items()):
                if (old.entry.metadata['kind'] == 'session' and
                        old.entry.metadata['session_id'] == entry.metadata['session_id']):
                    self._drop_ram(key)
        size = self.backend.state_bytes(state)
        if not self.ram_budget_bytes or size > self.ram_budget_bytes:
            return
        self._drop_ram(entry.key)
        while self._ram and self._ram_bytes + size > self.ram_budget_bytes:
            oldest = next(iter(self._ram))
            self._drop_ram(oldest)
            self._counts['ram_evictions'] += 1
        stored = self.backend.clone_state(state) if clone else state
        size = self.backend.state_bytes(stored)
        if self._ram_bytes + size > self.ram_budget_bytes:
            # A backend clone must preserve layout, but never exceed the budget
            # if an adapter allocates a different capacity unexpectedly.
            return
        self._ram[entry.key] = _Resident(entry, stored, size)
        self._ram_bytes += size

    def _check_idle(self):
        if self._active:
            raise RuntimeError("A callback must not reenter or mutate the active bridge")

    def _prefix(self, tokens, events, timings):
        tick = time.perf_counter()
        resident = None
        for value in self._ram.values():
            meta = value.entry.metadata
            saved = meta['tokens']
            if (meta['kind'] == 'prefix' and 0 < len(saved) < len(tokens) and
                    len(saved) % self.backend.chunk_size == 0 and
                    tokens[:len(saved)] == saved and
                    (resident is None or len(saved) > len(resident.entry.tokens))):
                resident = value
        try:
            disk = self.store.find_prefix(self.identity, tokens, self.backend.chunk_size)
        except (CacheMiss, OSError, sqlite3.OperationalError) as error:
            events.append('prefix_lookup_skipped:' + type(error).__name__)
            disk = None
        timings['lookup'] += time.perf_counter() - tick
        if resident is not None and (disk is None or len(resident.entry.tokens) >= len(disk.tokens)):
            with _phase(timings, 'restore'):
                self._ram.move_to_end(resident.entry.key)
                state = self.backend.clone_state(resident.state)
            return state, len(resident.entry.tokens), 'ram_prefix'
        if disk is not None:
            try:
                with _phase(timings, 'restore'):
                    state = self.store.load(disk, self.backend.load_state)
                if self.backend.offset(state) != len(disk.tokens):
                    raise ValueError("Checkpoint offset does not match complete prefix")
            except (CacheMiss, ValueError, OSError) as error:
                events.append('prefix_rejected:' + type(error).__name__)
                self.store.remove(disk)
            else:
                with _phase(timings, 'retention'):
                    self._remember(disk, state, clone=True)
                return state, len(disk.tokens), 'disk_prefix'
        with _phase(timings, 'restore'):
            state = self.backend.new_state()
        return state, 0, 'none'

    def _session(self, name, tokens, timings):
        tick = time.perf_counter()
        resident = next((v for v in self._ram.values()
                         if v.entry.metadata['kind'] == 'session' and
                         v.entry.metadata['session_id'] == name), None)
        entry = resident.entry if resident else self.store.find_session(self.identity, name)
        timings['lookup'] += time.perf_counter() - tick
        if entry is None:
            if self.store.known_session(self.identity, name):
                raise SessionStateUnavailable(
                    "Saved session was evicted or lost. reset_session explicitly starts a new numerical reference.")
            return None
        saved = entry.tokens
        if len(tokens) <= len(saved) or tokens[:len(saved)] != saved:
            raise SessionHistoryMismatch(
                "Supply the complete saved input/output history followed by at least one new token")
        if resident:
            # The disk copy may have been evicted independently of this RAM
            # entry. Keep an immutable rollback state until durable commit.
            with _phase(timings, 'restore'):
                state = self.backend.clone_state(resident.state)
            source = 'ram_session'
        else:
            try:
                with _phase(timings, 'restore'):
                    state = self.store.load(entry, self.backend.load_state)
            except (CacheMiss, ValueError, OSError) as error:
                self.store.remove(entry)
                raise SessionStateUnavailable("Saved session failed validation; exact continuation refused") from error
            source = 'disk_session'
        if self.backend.offset(state) != len(saved):
            self.store.remove(entry)
            raise SessionStateUnavailable("Saved session offset is inconsistent")
        return state, len(saved), source

    def generate(self, token_ids, max_tokens: int = 32, session_id: str | None = None,
                 capture_logprobs: bool = False, *, on_token=None, cancel=None,
                 request_id: str | None = None) -> BridgeResult:
        """Generate synchronously; token callbacks are provisional until return.

        Cancellation is cooperative, before the commit boundary. Once session
        commit begins it finishes even if cancellation arrives. Callbacks must
        not mutate/reenter this bridge. Use StreamingService for a bounded queue
        and a dedicated owner thread. A request ID identifies a latest-session
        receipt, not an idempotent replay cache.
        """
        with self._lock:
            self._check()
            self._check_idle()
            self._active = True
            outcome = {}
            try:
                return self._generate(token_ids, max_tokens, session_id,
                                      capture_logprobs, on_token, cancel, request_id, outcome)
            except Exception as error:
                if outcome:
                    raise SessionCommittedError(outcome['request_id'], outcome['receipt']) from error
                raise
            finally:
                self._active = False

    def _generate(self, token_ids, max_tokens, session_id, capture_logprobs,
                  on_token, cancel, request_id, outcome):
        tick = time.perf_counter()
        timings = {key: 0.0 for key in ('initial_sync', 'lookup', 'restore',
                   'prefill', 'prefix_save', 'generation', 'session_save',
                   'retention', 'cleanup', 'stats')}
        tokens = list(token_ids)
        if not tokens or any(type(t) is not int or t < 0 for t in tokens):
            raise ValueError("A nonempty sequence of nonnegative integer token IDs is required")
        if type(max_tokens) is not int or max_tokens < 0:
            raise ValueError("max_tokens must be a nonnegative integer")
        if type(capture_logprobs) is not bool:
            raise TypeError("capture_logprobs must be boolean")
        if on_token is not None and not callable(on_token):
            raise TypeError("on_token must be callable")
        if cancel is not None and not callable(cancel):
            raise TypeError("cancel must be callable")
        if request_id is not None and (type(request_id) is not str or not request_id):
            raise ValueError("request_id must be a nonempty string")
        request_id = request_id or uuid.uuid4().hex
        if len(tokens) + max_tokens > self.backend.max_context_tokens:
            raise ValueError("Prompt plus generation budget exceeds the backend context limit")
        if session_id is not None:
            if type(session_id) is not str or not session_id:
                raise ValueError("session_id must be a nonempty string")
            if not self.grow:
                raise ValueError("Session updates require growth; use stateless requests with a frozen pool")

        def check_cancel():
            if cancel is not None and cancel():
                raise GenerationCancelled("Generation cancelled before session commit")

        check_cancel()
        if max_tokens == 0:
            with _phase(timings, 'stats'):
                stats = self.stats()
            seconds = time.perf_counter() - tick
            timings['other'] = max(0.0, seconds - sum(timings.values()))
            return BridgeResult(token_ids=[], logprobs=[] if capture_logprobs else None,
                                events=['zero_generation_budget'], stats=stats,
                                seconds=seconds, timings=timings, request_id=request_id)
        with _phase(timings, 'initial_sync'):
            self.backend.synchronize()
        events = []
        state = None
        admitted = 0
        committed = False
        first_token = None
        last_token = None
        callback_seconds = 0.0
        emitted = 0

        def emit(token, logprobs):
            nonlocal first_token, last_token, callback_seconds, emitted
            check_cancel()
            now = time.perf_counter() - tick
            if first_token is None:
                first_token = now
            last_token = now
            emitted += 1
            if on_token is not None:
                start = time.perf_counter()
                try:
                    on_token(token, logprobs)
                finally:
                    callback_seconds += time.perf_counter() - start
            check_cancel()

        try:
            check_cancel()
            found = self._session(session_id, tokens, timings) if session_id is not None else None
            continuing = found is not None
            if found is None:
                state, reused, source = self._prefix(tokens, events, timings)
            else:
                state, reused, source = found
            found = None
            check_cancel()
            offset = reused
            if self.grow and not continuing:
                boundary = ((len(tokens) - 1) // self.backend.chunk_size) * self.backend.chunk_size
                if boundary > offset:
                    while offset < boundary:
                        check_cancel()
                        block = tokens[offset:offset+self.backend.chunk_size]
                        with _phase(timings, 'prefill'):
                            self.backend.prefill(state, block)
                        offset += len(block)
                    if self.backend.offset(state) != offset:
                        raise RuntimeError("Backend prefill offset is inconsistent")
                    check_cancel()
                    try:
                        with _phase(timings, 'prefix_save'):
                            entry = self.store.put('prefix', self.identity, tokens[:offset],
                                                   lambda path, meta: self.backend.save_state(state, path, meta))
                    except (OSError, sqlite3.OperationalError) as error:
                        events.append('prefix_write_skipped:' + type(error).__name__)
                        entry = None
                    if entry is not None:
                        admitted = offset
                        self._counts['admitted_prefixes'] += 1
                        with _phase(timings, 'retention'):
                            self._remember(entry, state, clone=True)
                    else:
                        events.append('prefix_not_admitted')
            check_cancel()
            # Old backend implementations remain valid for buffered generation.
            # Streaming adapters must implement the optional callback contract.
            kwargs = dict(capture_logprobs=capture_logprobs)
            if on_token is not None or cancel is not None:
                kwargs.update(on_token=emit, cancel=cancel)
            with _phase(timings, 'generation'):
                generation = self.backend.generate(state, tokens[offset:], max_tokens, **kwargs)
            check_cancel()
            history = tokens + generation.token_ids
            if len(generation.token_ids) > max_tokens or self.backend.offset(state) != len(history):
                raise RuntimeError("Backend generation violated token or cache alignment contract")
            if on_token is not None and emitted != len(generation.token_ids):
                raise RuntimeError("Streaming backend did not emit every returned token")
            if session_id is not None:
                receipt = dict(request_id=request_id, input_token_count=len(tokens),
                               output_token_ids=generation.token_ids,
                               stopped_on_eos=generation.stopped_on_eos)
                # Last cancellable point. Do not poll cancellation within/after commit.
                check_cancel()
                with _phase(timings, 'session_save'):
                    try:
                        entry = self.store.put('session', self.identity, history,
                                               lambda path, meta: self.backend.save_state(state, path, meta),
                                               session_id=session_id, extra=receipt)
                    except Exception as error:
                        # put() can fail deleting old files AFTER its DB commit.
                        # Inspect the durable index before interpreting the failure.
                        try:
                            saved = self.store.find_session(self.identity, session_id)
                        except Exception as lookup_error:
                            raise SessionCommitUnknown(request_id) from lookup_error
                        if (saved is None or saved.metadata.get('extra') != receipt or
                                saved.tokens != history):
                            raise
                        entry = saved
                        events.append('session_commit_reconciled:' + type(error).__name__)
                if entry is None:
                    raise SessionCapacityError("Session checkpoint exceeds the committed disk budget")
                committed = True
                outcome.update(request_id=request_id, receipt=receipt)
                with _phase(timings, 'retention'):
                    self._remember(entry, state, clone=False)
                self._counts['session_saves'] += 1
            self._counts['requests'] += 1
            self._counts['cache_hits'] += int(reused > 0)
            self._counts['reused_tokens'] += reused
        finally:
            state = None
            with _phase(timings, 'cleanup'):
                self.backend.synchronize()
                self.backend.release_memory()
        with _phase(timings, 'stats'):
            stats = self.stats()
        seconds = time.perf_counter() - tick
        timings['other'] = max(0.0, seconds - sum(timings.values()))
        # These are overlapping diagnostics, not additional phase durations.
        if first_token is not None:
            timings['first_token'] = first_token
            timings['last_token'] = last_token
        timings['callback'] = callback_seconds
        return BridgeResult(token_ids=generation.token_ids, logprobs=generation.logprobs,
                            stopped_on_eos=generation.stopped_on_eos, cache_source=source,
                            reused_tokens=reused, admitted_prefix_tokens=admitted,
                            events=events, stats=stats, seconds=seconds, timings=timings,
                            request_id=request_id, session_committed=committed)

    def session_receipt(self, session_id):
        """Latest committed metadata, or None; not an indefinite replay ledger.

        A receipt survives restart while its session entry remains. It does not
        validate the payload; resuming a session performs full validation.
        """
        with self._lock:
            self._check()
            self._check_idle()
            entry = self.store.find_session(self.identity, session_id)
            if entry is None:
                return None
            receipt = entry.metadata.get('extra')
            return json.loads(canonical_json(receipt)) if receipt is not None else None

    def reset_session(self, session_id: str):
        """Explicitly forget a session; its next request uses full-prompt semantics."""
        with self._lock:
            self._check()
            self._check_idle()
            self.store.reset_session(self.identity, session_id)
            for key, value in list(self._ram.items()):
                if (value.entry.metadata['kind'] == 'session' and
                        value.entry.metadata['session_id'] == session_id):
                    self._drop_ram(key)
            self.backend.release_memory()

    def clear_ram(self):
        with self._lock:
            self._check()
            self._check_idle()
            self._ram.clear()
            self._ram_bytes = 0
            self.backend.release_memory()

    def stats(self):
        with self._lock:
            self._check()
            return {**self._counts, 'growth_enabled': self.grow,
                    'ram_retained_bytes': self._ram_bytes,
                    'ram_budget_bytes': self.ram_budget_bytes,
                    'ram_entries': len(self._ram), 'disk': self.store.stats()}

    def close(self):
        with self._lock:
            self._check_idle()
            if not self._closed:
                self._ram.clear()
                self._ram_bytes = 0
                self.backend.synchronize()
                self.backend.release_memory()
                self.store.close()
                self._closed = True

    def __enter__(self):
        self._check()
        return self

    def __exit__(self, *args):
        self.close()
