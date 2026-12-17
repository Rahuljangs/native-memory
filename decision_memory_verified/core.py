"""Explicit activated sessions; persistence and model code remain frozen."""
from __future__ import annotations

from decision_memory import DecisionStateUnavailable
from decision_memory_fast import SelectedLabelMemory, MLXSelectedLabelReadout
from decision_memory_fast.readout import BoundSelectedReadout
from .pin import PinnedSnapshot, SnapshotChanged, execution_policy


class SessionNotActive(DecisionStateUnavailable):
    pass


class SessionInvalidated(DecisionStateUnavailable):
    pass


class SessionReadout:
    def __init__(self, delegate):
        self.delegate = delegate

    @property
    def identity(self):
        return {"schema": "explicit-verified-session-readout-v1",
                "execution_policy": execution_policy(), "delegate": self.delegate.identity}

    def forward(self, *args, **kwargs):
        return self.delegate.forward(*args, **kwargs)


def session_readout_identity(cleanup_policy="refcount"):
    """CPU-only native manifest expectation; no backend or model construction."""
    if cleanup_policy not in ("standard", "refcount"):
        raise ValueError("cleanup_policy must be standard or refcount")
    return BoundSelectedReadout(SessionReadout(MLXSelectedLabelReadout()), cleanup_policy).identity


class SessionVerifiedMemory(SelectedLabelMemory):
    """Hash at explicit activation, then check trusted immutable file identity.

    Every decision requires activation, including fresh comparison controls.
    Invalidation is sticky until close/reopen. Ordinary native execution/resource
    errors remain retryable if the descriptor/path/index still pass validation.
    One descriptor survives between calls; no tensor or payload-byte cache does.
    """

    def __init__(self, backend, store_dir, disk_budget_bytes, *, tenant_id, version,
                 readout=None, cleanup_policy="refcount"):
        self._pin = None
        self._invalidated = False
        delegate = MLXSelectedLabelReadout() if readout is None else readout
        super().__init__(backend, store_dir, disk_budget_bytes, tenant_id=tenant_id,
                         version=version, readout=SessionReadout(delegate), cleanup_policy=cleanup_policy)

    def _invalidate(self):
        self._invalidated = True
        pin, self._pin = self._pin, None
        if pin is not None:
            pin.close()

    def _check(self):
        try:
            super()._check()
            if self._invalidated:
                raise SessionInvalidated("Verified session was invalidated; close and reopen")
            if self._pin is not None:
                self._pin.verify()
        except SnapshotChanged as error:
            self._invalidate()
            raise SessionInvalidated("Activated checkpoint identity changed") from error
        except Exception:
            if self._pin is not None:
                self._invalidate()
            raise

    def activate(self):
        """Verify complete bytes once; this separately costed action is explicit."""
        with self._lock:
            self._check()
            if self._pin is not None:
                return self._pin.receipt
            entry = self._entry()
            try:
                self._pin = PinnedSnapshot(self.store, entry)
            except Exception as error:
                self._invalidate()
                raise SessionInvalidated("Checkpoint activation failed") from error
            return self._pin.receipt

    def _prepare(self, entry, question, options, capture_logprobs):
        if self._pin is None:
            raise SessionNotActive("Call activate() before a decision")
        try:
            self._pin.verify(entry)
        except SnapshotChanged as error:
            self._invalidate()
            raise SessionInvalidated("Selected entry differs from the activated snapshot") from error
        return super()._prepare(entry, question, options, capture_logprobs)

    def _load(self, entry):
        if self._pin is None:
            # Only the inherited compile post-commit recovery uses this branch.
            # Public decision paths must already pass the activation preflight.
            return super()._load(entry)
        try:
            state = self._pin.load(entry, self.backend.load_state)
            if self.backend.offset(state) != len(entry.tokens):
                raise ValueError("Restored position differs from compiled prefix")
            return state
        except (SnapshotChanged, OSError, ValueError, TypeError, KeyError, OverflowError) as error:
            self._invalidate()
            raise SessionInvalidated("Activated native checkpoint cannot be restored") from error

    def close(self):
        with self._lock:
            pin, self._pin = self._pin, None
            try:
                if pin is not None:
                    pin.close()
            finally:
                if not self._closed:
                    self.store.close()
                    self._closed = True
