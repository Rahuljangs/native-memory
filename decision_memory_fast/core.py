"""Selected-label decision branch with the frozen persistence/prompt contract.

The base class owns compilation, token boundaries, tenant/version checks,
verified restoration, and cleanup. Only the ephemeral decision readout/result
changes. Stores have a different source-bound readout identity, so old stores
are never silently reopened under this policy.
"""
from __future__ import annotations

from dataclasses import dataclass
import math

from decision_memory.core import Decision, DecisionMemory, DecisionFinalizationError, DecisionIdentityMismatch
from .cleanup import release_refcount
from .readout import BoundSelectedReadout, MLXSelectedLabelReadout


@dataclass
class SelectedDecision(Decision):
    label_mass: float | None
    label_mass_available: bool = False
    vocabulary_projection: str = "selected_rows"


class SelectedLabelMemory(DecisionMemory):
    """Opt-in head projection; no change to KV integrity checks or retention.

    Probabilities are normalized over the supplied labels only. ``label_mass``
    and ``full_logprobs`` are always None. Requesting full-vocabulary capture is
    rejected before any state restoration. Native kernel-shape differences can
    affect logits, probabilities or argmax relative to the full-head reference.
    """

    def __init__(self, backend, store_dir, disk_budget_bytes, *, tenant_id, version,
                 readout=None, cleanup_policy="standard"):
        if cleanup_policy not in ("standard", "refcount"):
            raise ValueError("cleanup_policy must be standard or refcount")
        self._cleanup_policy = cleanup_policy
        delegate = readout if readout is not None else MLXSelectedLabelReadout()
        super().__init__(backend, store_dir, disk_budget_bytes, tenant_id=tenant_id,
                         version=version, readout=BoundSelectedReadout(delegate, cleanup_policy))

    @property
    def cleanup_policy(self):
        return self._cleanup_policy

    def _check(self):
        super()._check()
        if self._cleanup_policy != self.readout.cleanup_policy:
            raise DecisionIdentityMismatch("Selected cleanup policy changed")

    def _release(self, receipt=None):
        if self._cleanup_policy == "standard":
            return super()._release(receipt)
        try:
            release_refcount(self.backend)
        except Exception as error:
            raise DecisionFinalizationError(receipt) from error

    def _decide(self, question, options, mode, capture_logprobs):
        if type(capture_logprobs) is not bool:
            raise TypeError("capture_logprobs must be boolean")
        if capture_logprobs:
            raise ValueError("Full-vocabulary probabilities are unavailable with the selected-label head")
        with self._lock:
            self._check()
            entry = self._entry()
            suffix, opts, labels, ids = self._prepare(entry, question, options, False)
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
                    raise RuntimeError("Selected readout starts at the wrong prefix offset")
                inputs = entry.tokens + suffix if mode == "full" else suffix
                self._check()
                raw = self.readout.forward(self.backend, state, inputs, ids, False)
                final_offset = self.backend.offset(state)
                if final_offset != len(entry.tokens) + len(suffix):
                    raise RuntimeError("Selected readout did not consume exactly the decision input")
                self._check()
                logits = list(raw.label_logits)
                if len(logits) != len(opts) or any(not math.isfinite(x) for x in logits):
                    raise ValueError("Nonfinite or malformed selected-label readout")
                maximum = max(logits)
                total = math.fsum(math.exp(x - maximum) for x in logits)
                probabilities = [math.exp(x - maximum) / total for x in logits]
                index = max(range(len(opts)), key=lambda i: logits[i])
                return SelectedDecision(
                    answer=opts[index], index=index, options=opts, labels=labels,
                    label_token_ids=ids, label_logits=logits, probabilities=probabilities,
                    label_mass=None, full_logprobs=None, snapshot_id=entry.key,
                    memory_tokens=len(entry.tokens), input_suffix_tokens=len(suffix),
                    processed_tokens=len(suffix) if mode == "disk" else final_offset,
                    state_offset=final_offset, mode=mode, generated_tokens=0,
                )
            finally:
                state = None
                self._release()
