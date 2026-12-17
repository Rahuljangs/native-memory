"""One native Qwen3 suffix forward and last-position vocabulary readout.

MLX is imported only during execution. This composition does not change the
persisted base adapter identity; its own source identity is separately bound.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
from pathlib import Path


@dataclass
class Readout:
    label_logits: list[float]
    log_normalizer: float
    full_logprobs: list[float] | None = None


class MLXChoiceReadout:
    @property
    def identity(self):
        return {"schema": "qwen3-final-position-readout-v1",
                "source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "forward": "one Qwen3 backbone forward; final-position tied/untied native vocabulary head",
                "logits": "float32", "generated_tokens": 0}

    def forward(self, backend, state, token_ids, label_ids, capture_logprobs=False):
        import mlx.core as mx
        from mlx_lm.generate import generation_stream
        from mlx_lm.models.qwen3 import Model
        from storage_bridge.mlx_backend import MLXBackend

        if type(backend) is not MLXBackend or type(backend.model) is not Model:
            raise TypeError("MLXChoiceReadout requires the ordinary Qwen3 MLXBackend")
        ids = backend._tokens(token_ids)
        start = backend.offset(state)
        if start + len(ids) > backend.max_context_tokens:
            raise ValueError("Readout exceeds configured model context")
        with mx.stream(generation_stream):
            hidden = backend.model.model(mx.array(ids, dtype=mx.int32)[None], cache=state)[:, -1:, :]
            logits = (backend.model.model.embed_tokens.as_linear(hidden)
                      if backend.model.args.tie_word_embeddings else backend.model.lm_head(hidden))
            logits = logits[0, 0].astype(mx.float32)
            if any(type(i) is not int or not 0 <= i < logits.shape[0] for i in label_ids):
                raise ValueError("Label ID outside model vocabulary")
            valid = mx.all(mx.isfinite(logits))
            normalizer = mx.logsumexp(logits)
            selected = logits[mx.array(label_ids, dtype=mx.int32)]
            full = logits - normalizer if capture_logprobs else None
            mx.eval(valid, normalizer, selected, *([full] if full is not None else []),
                    [layer.state for layer in state])
        backend.synchronize()
        if not bool(valid.item()):
            raise ValueError("Nonfinite native vocabulary logits")
        if backend.offset(state) != start + len(ids):
            raise RuntimeError("Native readout did not consume exactly its input tokens")
        return Readout(selected.tolist(), float(normalizer.item()),
                       full.tolist() if full is not None else None)
