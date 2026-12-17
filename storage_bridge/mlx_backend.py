"""Strict lossless state adapter for local MLX causal language models.

The engine chooses reusable *exact* token prefixes and their operation boundaries.
This adapter preserves native KV capacity/layout and runs the same greedy native
generation implementation after restoration. Only ordinary, unquantized KVCache
layers are accepted. Model weights must not be mutated after construction.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import importlib.metadata
import inspect
import json
import os
from pathlib import Path
import platform
import sys
from typing import Any, Callable

import mlx.core as mx
import mlx_lm
from mlx.utils import tree_flatten, tree_map
from mlx_lm import load
from mlx_lm.generate import generate_step, generation_stream
from mlx_lm.models.cache import KVCache, make_prompt_cache

from .types import Generation, GenerationCancelled


_SCHEMA = "storage-bridge-mlx-kv-v1"


def _json(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def _hash_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _file_records(directory: Path, pattern: str = "*") -> list[dict[str, Any]]:
    return [
        {"name": str(path.relative_to(directory)), "bytes": path.stat().st_size,
         "sha256": _hash_file(path)}
        for path in sorted(directory.rglob(pattern))
        if path.is_file() and not any(part.startswith(".") for part in path.relative_to(directory).parts)
    ]


def _integer(value: Any, name: str, *, minimum: int = 0) -> int:
    if type(value) is not int or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}")
    return value


class MLXBackend:
    """One local model, one numerical identity, and full-context greedy decoding.

    Construction hashes model/runtime sources and probes one token to derive the
    model's real cache geometry. These costs belong to startup, not requests.
    Identity is returned by value; numerical settings are read-only properties.
    Calls must be serialized: the native model and generation stream are shared.
    Mutating model weights, tokenizer internals, or private adapter fields after
    construction is unsupported. Construct a new backend for a different policy.
    """

    def __init__(self, model_path: str | Path, dtype: str = "native", chunk_size: int = 512):
        self._chunk_size = _integer(chunk_size, "chunk_size", minimum=1)
        if dtype not in {"native", "float32", "fp32"}:
            raise ValueError("dtype must be 'native' or 'float32' ('fp32' is an alias)")
        self._dtype = "float32" if dtype == "fp32" else dtype
        model_path = Path(model_path).expanduser().resolve(strict=True)
        if not model_path.is_dir():
            raise ValueError("model_path must be an existing local model directory")
        config = json.loads((model_path / "config.json").read_text())
        context = config.get("max_position_embeddings", config.get("n_positions"))
        self._max_context_tokens = _integer(context, "configured context limit", minimum=1)
        self._vocab_size = _integer(config.get("vocab_size"), "configured vocabulary size", minimum=1)
        model_files = _file_records(model_path)
        if not model_files:
            raise ValueError("Model directory contains no model files")

        self.model, self.tokenizer = load(str(model_path), trust_remote_code=False)
        if self.dtype == "float32":
            self.model.update(tree_map(
                lambda value: value.astype(mx.float32)
                if mx.issubdtype(value.dtype, mx.floating) else value,
                self.model.parameters(),
            ))
        mx.eval(self.model.parameters())
        self.synchronize()
        self._eos_token_ids = frozenset(int(token) for token in self.tokenizer.eos_token_ids)
        self._layer_count = len(self.model.layers)
        if self._layer_count < 1:
            raise ValueError("The model must have at least one cache-bearing layer")

        # Learn actual cache shapes and dtypes rather than guessing architecture
        # conventions such as equal key/value head dimensions or grouped heads.
        probe = self._new_native_state()
        probe_id = getattr(self.tokenizer, "bos_token_id", None)
        if probe_id is None:
            probe_id = 0
        with mx.stream(generation_stream):
            self.model(mx.array([[int(probe_id)]], dtype=mx.int32), cache=probe)
            mx.eval([layer.state for layer in probe])
        self.synchronize()
        self._layout = []
        for layer in probe:
            if layer.keys is None or layer.values is None or layer.offset != 1:
                raise ValueError("Model does not produce ordinary token-indexed KV state")
            keys, values = layer.keys, layer.values
            if keys.ndim != 4 or values.ndim != 4 or keys.shape[0] != 1 or values.shape[0] != 1:
                raise ValueError("Only single-sequence [batch, heads, tokens, width] KV state is supported")
            self._layout.append({
                "key_heads": keys.shape[1], "key_width": keys.shape[3],
                "value_heads": values.shape[1], "value_width": values.shape[3],
                "key_dtype": str(keys.dtype), "value_dtype": str(values.dtype),
            })
        del probe
        self.release_memory()

        runtime_directory = Path(mlx_lm.__file__).resolve().parent
        runtime_sources = _file_records(runtime_directory, "*.py")
        core_path = Path(mx.__file__).resolve()
        model_source = Path(inspect.getfile(type(self.model))).resolve()
        versions = {}
        for name in ("mlx", "mlx-lm", "transformers", "tokenizers", "safetensors", "numpy"):
            try:
                versions[name] = importlib.metadata.version(name)
            except importlib.metadata.PackageNotFoundError:
                versions[name] = None
        parameter_dtypes = sorted({str(value.dtype) for _, value in tree_flatten(self.model.parameters())})
        identity = {
            "schema": _SCHEMA,
            "model_files": model_files,
            "model_files_sha256": hashlib.sha256(_json(model_files).encode()).hexdigest(),
            "model_class": f"{type(self.model).__module__}.{type(self.model).__qualname__}",
            "model_source_sha256": _hash_file(model_source),
            "backend_source_sha256": _hash_file(Path(__file__).resolve()),
            "runtime_sources_sha256": hashlib.sha256(_json(runtime_sources).encode()).hexdigest(),
            "mlx_core_sha256": _hash_file(core_path),
            "versions": versions,
            "python": platform.python_version(), "byteorder": sys.byteorder,
            "platform": platform.platform(), "machine": platform.machine(),
            "device": str(mx.default_device()), "device_info": mx.device_info(),
            "numerical_environment": {
                name: value for name, value in sorted(os.environ.items())
                if name.startswith(("MLX_", "METAL_"))
            },
            "dtype_policy": self.dtype, "parameter_dtypes": parameter_dtypes,
            "prefill_chunk_size": self.chunk_size,
            "max_context_tokens": self.max_context_tokens,
            "sampler": "native-greedy", "logits_processors": [],
            "eos_token_ids": sorted(self.eos_token_ids),
            "eos_policy": "stop-after-emitting-and-processing-eos",
            "positions": "native-sequential-offset-no-truncation",
            "cache_class": "mlx_lm.models.cache.KVCache", "cache_step": KVCache.step,
            "cache_layout": self._layout, "kv_quantization": None,
        }
        self._identity_json = _json(identity)

    @property
    def identity(self) -> dict[str, Any]:
        return json.loads(self._identity_json)

    @property
    def chunk_size(self) -> int:
        return self._chunk_size

    @property
    def dtype(self) -> str:
        return self._dtype

    @property
    def max_context_tokens(self) -> int:
        return self._max_context_tokens

    @property
    def eos_token_ids(self) -> frozenset[int]:
        return self._eos_token_ids

    @property
    def max_context(self) -> int:
        """Compatibility alias for generic backend consumers."""
        return self.max_context_tokens

    def _new_native_state(self) -> list[KVCache]:
        state = make_prompt_cache(self.model)
        if len(state) != self._layer_count or any(type(layer) is not KVCache for layer in state):
            raise TypeError("Only ordinary unquantized KVCache layers are supported; this model needs another adapter")
        return state

    def new_state(self) -> list[KVCache]:
        return self._new_native_state()

    def _validate_state(self, state: Any) -> int:
        if not isinstance(state, list) or len(state) != self._layer_count:
            raise ValueError("Cache layer count does not match the loaded model")
        offset = None
        for layer, layout in zip(state, self._layout):
            if type(layer) is not KVCache:
                raise TypeError("Only ordinary unquantized KVCache layers are supported")
            current = _integer(layer.offset, "cache offset")
            if current > self.max_context_tokens:
                raise ValueError("Cache offset exceeds the configured context limit")
            if offset is None:
                offset = current
            elif current != offset:
                raise ValueError("Cache layers have inconsistent offsets")
            if layer.keys is None or layer.values is None:
                if not (layer.keys is None and layer.values is None and current == 0):
                    raise ValueError("Partially populated cache layer")
                continue
            keys, values = layer.keys, layer.values
            if keys.ndim != 4 or values.ndim != 4:
                raise ValueError("Cache tensors must have four dimensions")
            if (keys.shape[0], keys.shape[1], keys.shape[3]) != (1, layout["key_heads"], layout["key_width"]):
                raise ValueError("Key cache geometry does not match the loaded model")
            if (values.shape[0], values.shape[1], values.shape[3]) != (1, layout["value_heads"], layout["value_width"]):
                raise ValueError("Value cache geometry does not match the loaded model")
            if str(keys.dtype) != layout["key_dtype"] or str(values.dtype) != layout["value_dtype"]:
                raise ValueError("Cache dtype does not match the loaded model")
            if keys.shape[2] != values.shape[2] or keys.shape[2] < current:
                raise ValueError("Invalid key/value cache capacity")
            if keys.shape[2] > self.max_context_tokens + self.chunk_size + KVCache.step:
                raise ValueError("Cache capacity exceeds this backend's bounded allocation policy")
        return int(offset)

    def offset(self, state: list[KVCache]) -> int:
        return self._validate_state(state)

    def state_bytes(self, state: list[KVCache]) -> int:
        self._validate_state(state)
        return sum(layer.keys.nbytes + layer.values.nbytes for layer in state if layer.keys is not None)

    def clone_state(self, state: list[KVCache]) -> list[KVCache]:
        """Fork cache objects and arrays; subsequent native writes cannot alter the prefix."""
        self._validate_state(state)
        result = copy.deepcopy(state)
        mx.eval([layer.state for layer in result])
        self.synchronize()
        self._validate_state(result)
        return result

    def _tokens(self, token_ids: Any, *, allow_empty: bool = False) -> list[int]:
        ids = list(token_ids)
        if not ids and not allow_empty:
            raise ValueError("At least one unprocessed input token is required")
        for token in ids:
            _integer(token, "token ID")
            if token >= self._vocab_size:
                raise ValueError("Token ID exceeds the configured vocabulary")
        return ids

    def prefill(self, state: list[KVCache], token_ids: list[int]) -> None:
        ids = self._tokens(token_ids)
        if len(ids) > self.chunk_size:
            raise ValueError("prefill accepts exactly one block no longer than chunk_size")
        start = self.offset(state)
        if start + len(ids) > self.max_context_tokens:
            raise ValueError("Prefill would exceed the configured context limit")
        with mx.stream(generation_stream):
            self.model(mx.array(ids, dtype=mx.int32)[None], cache=state)
            mx.eval([layer.state for layer in state])
            mx.clear_cache()
        self.synchronize()
        if self.offset(state) != start + len(ids):
            raise RuntimeError("Native prefill cache alignment changed")

    def generate(self, state: list[KVCache], token_ids: list[int], max_tokens: int,
                 capture_logprobs: bool = False, *,
                 on_token: Callable[[int, Any | None], None] | None = None,
                 cancel: Callable[[], bool] | None = None) -> Generation:
        """Run one native iterator, optionally exposing its emitted tokens.

        Callbacks execute synchronously on the caller's model-owning thread.
        Cancellation is cooperative at native prefill and token boundaries;
        it cannot interrupt an executing GPU kernel. A cancelled or failed
        state is disposable, even when no token has reached ``on_token``:
        native generation schedules lookahead before its first yield.
        """
        ids = self._tokens(token_ids)
        _integer(max_tokens, "max_tokens", minimum=1)
        if on_token is not None and not callable(on_token):
            raise TypeError("on_token must be callable")
        if cancel is not None and not callable(cancel):
            raise TypeError("cancel must be callable")
        start = self.offset(state)
        # Native lookahead processes every emitted token, including the final
        # token at a length stop and EOS. Reserve the complete maximum upfront.
        if start + len(ids) + max_tokens > self.max_context_tokens:
            raise ValueError("Prompt plus generation budget exceeds the configured context limit")
        output: list[int] = []
        probabilities = [] if capture_logprobs else None
        stopped_on_eos = False

        def check_cancelled(*_progress: int) -> None:
            if cancel is not None and cancel():
                raise GenerationCancelled("Generation cancelled before completion")

        check_cancelled()
        iterator = generate_step(mx.array(ids, dtype=mx.int32), self.model,
                                 max_tokens=max_tokens, prompt_cache=state,
                                 prefill_step_size=self.chunk_size,
                                 prompt_progress_callback=check_cancelled if cancel is not None else None)
        try:
            while True:
                check_cancelled()
                try:
                    token, logprobs = next(iterator)
                except StopIteration:
                    break
                output.append(int(token))
                if probabilities is not None:
                    probabilities.append(logprobs)
                if on_token is not None:
                    on_token(int(token), logprobs if capture_logprobs else None)
                check_cancelled()
                if token in self.eos_token_ids:
                    stopped_on_eos = True
                    break
        finally:
            iterator.close()
            mx.eval([layer.state for layer in state])
            if probabilities is not None:
                mx.eval(probabilities)
            self.synchronize()
        if self.offset(state) != start + len(ids) + len(output):
            raise RuntimeError("Native generation cache alignment changed")
        return Generation(token_ids=output, logprobs=probabilities, stopped_on_eos=stopped_on_eos)

    def save_state(self, state: list[KVCache], path: str | Path, metadata: dict[str, Any]) -> None:
        """Write one compact lossless payload; the store owns commit/fsync/rename."""
        offset = self.offset(state)
        if offset == 0:
            raise ValueError("An empty state need not be persisted")
        self.synchronize()
        arrays = {}
        capacities = []
        with mx.stream(generation_stream):
            for index, layer in enumerate(state):
                capacities.append(int(layer.keys.shape[2]))
                arrays[f"layer.{index}.keys"] = mx.contiguous(layer.keys[..., :offset, :])
                arrays[f"layer.{index}.values"] = mx.contiguous(layer.values[..., :offset, :])
            mx.eval(list(arrays.values()))
        envelope = {"schema": _SCHEMA, "identity": self.identity,
                    "metadata": metadata, "offset": offset, "capacities": capacities}
        mx.save_safetensors(str(path), arrays, {"storage_bridge": _json(envelope)})
        self.synchronize()

    def load_state(self, path: str | Path, metadata: dict[str, Any]) -> list[KVCache]:
        """Validate embedded identity/metadata/layout, then restore native capacity."""
        arrays, stored = mx.load(str(path), return_metadata=True)
        if not isinstance(stored, dict) or set(stored) != {"storage_bridge"}:
            raise ValueError("Invalid storage bridge tensor metadata")
        try:
            envelope = json.loads(stored["storage_bridge"])
        except (TypeError, ValueError) as error:
            raise ValueError("Malformed storage bridge metadata") from error
        if not isinstance(envelope, dict) or set(envelope) != {"schema", "identity", "metadata", "offset", "capacities"}:
            raise ValueError("Invalid storage bridge metadata fields")
        if envelope["schema"] != _SCHEMA or _json(envelope["identity"]) != self._identity_json:
            raise ValueError("Stored backend identity does not match this model/runtime")
        if _json(envelope["metadata"]) != _json(metadata):
            raise ValueError("Embedded checkpoint metadata does not match the selected record")
        offset = _integer(envelope["offset"], "stored cache offset", minimum=1)
        if offset > self.max_context_tokens:
            raise ValueError("Stored offset exceeds the configured context limit")
        capacities = envelope["capacities"]
        if not isinstance(capacities, list) or len(capacities) != self._layer_count:
            raise ValueError("Stored cache layer count does not match the model")
        expected_names = {f"layer.{index}.{kind}" for index in range(self._layer_count) for kind in ("keys", "values")}
        if set(arrays) != expected_names:
            raise ValueError("Missing or unexpected cache tensors")
        state = self.new_state()
        for index, (layer, capacity) in enumerate(zip(state, capacities)):
            _integer(capacity, "stored cache capacity", minimum=offset)
            if capacity > self.max_context_tokens + self.chunk_size + KVCache.step:
                raise ValueError("Stored capacity exceeds the backend allocation bound")
            keys, values = arrays[f"layer.{index}.keys"], arrays[f"layer.{index}.values"]
            if keys.ndim != 4 or values.ndim != 4 or keys.shape[2] != offset or values.shape[2] != offset:
                raise ValueError("Stored tensors must contain exactly the valid token positions")
            layer.state = (keys, values, offset)
        # Validate all tensor shapes/dtypes before allocating any unused slots.
        self._validate_state(state)
        with mx.stream(generation_stream):
            for layer, capacity in zip(state, capacities):
                if capacity > offset:
                    key_shape, value_shape = list(layer.keys.shape), list(layer.values.shape)
                    key_shape[2] = value_shape[2] = capacity - offset
                    layer.keys = mx.concatenate([layer.keys, mx.zeros(key_shape, layer.keys.dtype)], axis=2)
                    layer.values = mx.concatenate([layer.values, mx.zeros(value_shape, layer.values.dtype)], axis=2)
            mx.eval([layer.state for layer in state])
        self.synchronize()
        self._validate_state(state)
        return state

    @staticmethod
    def synchronize() -> None:
        mx.synchronize(generation_stream)
        mx.synchronize()

    def release_memory(self) -> None:
        self.synchronize()
        gc.collect()
        mx.clear_cache()
        self.synchronize()

    def encode(self, text: str) -> list[int]:
        return list(self.tokenizer.encode(text))

    def decode(self, token_ids: list[int]) -> str:
        return self.tokenizer.decode(token_ids)
