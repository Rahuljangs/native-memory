"""Opt-in selected-row projection for the unchanged ordinary Qwen3 backbone.

For label IDs I, (h W^T)[I] = h (W[I])^T in real arithmetic. Different native
matrix shapes can round differently; equality with the full head is measured,
not assumed. No full-vocabulary normalization or probability mass is computed.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path


def execution_policy():
    root = Path(__file__).parent
    return {"schema": "native-tacit-selected-label-v1",
            "sources": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                        for name in ("core.py", "readout.py", "cleanup.py")},
            "projection": "gather 2-26 native vocabulary weight rows; native-dtype matmul; float32 output",
            "probabilities": "restricted label softmax float64; uncalibrated",
            "full_vocabulary_mass": "unavailable; no full-vocabulary projection or normalizer",
            "numerical_equivalence": "real-arithmetic identity only; native kernel-shape parity measured",
            "state_lifecycle": "verified restore per disk query; one suffix forward; discard; explicitly selected cleanup",
            "inactive_tensor_cache": False, "generated_tokens": 0}


@dataclass
class SelectedReadout:
    label_logits: list[float]


def _weights(model, label_ids):
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model

    if type(model) is not Model:
        raise TypeError("Selected projection requires the ordinary native Qwen3 model")
    weight = model.model.embed_tokens.weight if model.args.tie_word_embeddings else model.lm_head.weight
    if weight.ndim != 2 or weight.dtype not in (mx.bfloat16, mx.float32):
        raise TypeError("Selected projection supports unquantized BF16/FP32 vocabulary weights only")
    if (not isinstance(label_ids, (list, tuple)) or not 2 <= len(label_ids) <= 26
            or any(type(i) is not int or not 0 <= i < weight.shape[0] for i in label_ids)
            or len(set(label_ids)) != len(label_ids)):
        raise ValueError("Expected 2-26 distinct valid vocabulary label IDs")
    return weight


def project_selected_logits(model, hidden, label_ids):
    """Small public native primitive for independently timed head diagnostics."""
    import mlx.core as mx

    weight = _weights(model, label_ids)
    if tuple(hidden.shape[:2]) != (1, 1) or hidden.ndim != 3 or hidden.shape[-1] != weight.shape[1]:
        raise ValueError("Expected one last-position hidden vector with native head width")
    if hidden.dtype != weight.dtype:
        raise TypeError("Hidden and vocabulary weights must use the same native dtype")
    rows = weight[mx.array(list(label_ids), dtype=mx.int32)]
    return (hidden @ rows.T)[0, 0].astype(mx.float32)


class MLXSelectedLabelReadout:
    @property
    def identity(self):
        return {"schema": "qwen3-selected-row-readout-v1", "execution_policy": execution_policy()}

    def forward(self, backend, state, token_ids, label_ids, capture_logprobs=False):
        if capture_logprobs is not False:
            raise ValueError("Selected-label readout cannot capture full-vocabulary log-probabilities")
        import mlx.core as mx
        from mlx_lm.generate import generation_stream
        from storage_bridge.mlx_backend import MLXBackend

        if type(backend) is not MLXBackend:
            raise TypeError("MLXSelectedLabelReadout requires the unchanged MLXBackend")
        _weights(backend.model, label_ids)  # Fail before mutating state.
        ids = backend._tokens(token_ids)
        start = backend.offset(state)
        if start + len(ids) > backend.max_context_tokens:
            raise ValueError("Readout exceeds configured native context")
        with mx.stream(generation_stream):
            hidden = backend.model.model(mx.array(ids, dtype=mx.int32)[None], cache=state)[:, -1:, :]
            logits = project_selected_logits(backend.model, hidden, label_ids)
            valid = mx.all(mx.isfinite(logits))
            mx.eval(valid, logits, [layer.state for layer in state])
        backend.synchronize()
        if not bool(valid.item()):
            raise ValueError("Nonfinite selected-label logits")
        if backend.offset(state) != start + len(ids):
            raise RuntimeError("Native selected readout did not consume exactly its input")
        return SelectedReadout(logits.tolist())


class BoundSelectedReadout:
    """Bind custom test/native delegates to the new memory implementation too."""
    def __init__(self, delegate, cleanup_policy):
        self.delegate = delegate
        self.cleanup_policy = cleanup_policy

    @property
    def identity(self):
        return {"schema": "selected-label-memory-reader-v1",
                "execution_policy": execution_policy(), "cleanup_policy": self.cleanup_policy,
                "delegate": self.delegate.identity}

    def forward(self, *args, **kwargs):
        return self.delegate.forward(*args, **kwargs)
