"""Opt-in native plumbing smoke checks with tiny random Qwen3 weights.

This is not a capability or latency benchmark. Only the GPU-owning parent runs
--run-native. Imports before that flag is checked are CPU/standard-library only.
Temporary model weights and stores are deleted even when a check fails.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import gc
import hashlib
import json
from pathlib import Path
import shutil
import sys
import tempfile
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REVISION = "af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5"
DEFAULT_TOKENIZER = ROOT / "decision_models/.hf-cache/hub/models--morriszjm--Tacit-4B/snapshots" / REVISION


def file_sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            digest.update(block)
    return digest.hexdigest()


def json_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def build_tiny_model(path, tokenizer_path, dtype_name):
    import mlx.core as mx
    from mlx.utils import tree_flatten, tree_map
    from mlx_lm.models.qwen3 import Model, ModelArgs

    path.mkdir()
    # Full real vocabulary, tiny transformer; tied embeddings keep FP32 below
    # 100 MB. No pretrained weights, label head training, or model download.
    config = dict(model_type="qwen3", architectures=["Qwen3ForCausalLM"],
                  hidden_size=128, num_hidden_layers=2, intermediate_size=256,
                  num_attention_heads=4, num_key_value_heads=2, head_dim=32,
                  max_position_embeddings=4096, rms_norm_eps=1e-6,
                  vocab_size=151936, tie_word_embeddings=True, rope_theta=1000000,
                  bos_token_id=151643, eos_token_id=151645, use_cache=True,
                  torch_dtype=dtype_name, attention_dropout=0.0,
                  use_sliding_window=False, sliding_window=None)
    (path / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    (path / "generation_config.json").write_text(json.dumps({"eos_token_id": 151645, "pad_token_id": 151643}) + "\n")
    tokenizer_records = []
    for name in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja",
                 "merges.txt", "vocab.json"):
        source = tokenizer_path / name
        if not source.is_file():
            raise FileNotFoundError(f"Required pinned tokenizer file is not cached: {source}")
        shutil.copyfile(source, path / name)
        tokenizer_records.append({"name": name, "sha256": file_sha(source)})
    mx.random.seed(20261101)
    model = Model(ModelArgs.from_dict(config))
    dtype = mx.bfloat16 if dtype_name == "bfloat16" else mx.float32
    model.update(tree_map(lambda array: array.astype(dtype), model.parameters()))
    mx.eval(model.parameters())
    params = dict(tree_flatten(model.parameters()))
    count = sum(array.size for array in params.values())
    size = sum(array.nbytes for array in params.values())
    if size >= 200 * 1024**2:
        raise AssertionError("Tiny native smoke model exceeded its fixed 200 MiB weight ceiling")
    mx.save_safetensors(str(path / "model.safetensors"), params)
    mx.synchronize()
    del params, model
    gc.collect()
    mx.clear_cache()
    return {"config": config, "parameter_count": count, "parameter_bytes": size,
            "weights_sha256": file_sha(path / "model.safetensors"),
            "tokenizer_files": tokenizer_records}


def fingerprint(state):
    import mlx.core as mx
    import numpy as np

    result = []
    for layer in state:
        tensors = []
        for array in (layer.keys, layer.values):
            mx.eval(array)
            raw = array.view(mx.uint16) if array.dtype == mx.bfloat16 else array
            tensors.append({"shape": list(array.shape), "dtype": str(array.dtype),
                            "sha256": hashlib.sha256(np.asarray(raw).tobytes()).hexdigest()})
        result.append({"offset": int(layer.offset), "tensors": tensors})
    return result


def compare(a, b):
    import numpy as np

    left, right = np.asarray(a.full_logprobs, dtype=np.float32), np.asarray(b.full_logprobs, dtype=np.float32)
    assert left.shape == right.shape == (151936,)
    assert np.isfinite(left).all() and np.isfinite(right).all()
    max_error = float(np.max(np.abs(left.astype(np.float64) - right.astype(np.float64))))
    equal = bool(np.array_equal(left, right))
    assert equal, f"Matched-operation disk/replay readout differs: {max_error}"
    assert a.label_logits == b.label_logits
    assert a.probabilities == b.probabilities
    assert a.index == b.index
    return {"shape": list(left.shape), "dtype": "float32", "exact_equal": equal,
            "max_abs_logprob_error": max_error,
            "disk_full_logprobs_sha256": hashlib.sha256(left.tobytes()).hexdigest(),
            "replay_full_logprobs_sha256": hashlib.sha256(right.tobytes()).hexdigest()}


def counted_call(memory, method, *args, **kwargs):
    """Untimed instrumentation: verify actual backbone calls and pristine inputs."""
    backend = memory.backend
    inner_type = type(backend.model.model)
    original_forward = inner_type.__call__
    original_load = backend.load_state
    original_read = memory.readout.forward
    evidence = {"loads": 0, "backbone_calls": [], "readout_calls": 0,
                "generate_calls": 0, "readout_start_fingerprints": []}

    def forward(inner, inputs, cache=None, input_embeddings=None):
        if inner is backend.model.model:
            evidence["backbone_calls"].append({"input_tokens": int(inputs.shape[1]),
                                               "start_offset": backend.offset(cache)})
        return original_forward(inner, inputs, cache=cache, input_embeddings=input_embeddings)

    def load(path, metadata):
        evidence["loads"] += 1
        return original_load(path, metadata)

    def read(*read_args, **read_kwargs):
        evidence["readout_calls"] += 1
        state = read_args[1]
        # This snapshot is detached JSON data; it retains no live KV arrays.
        if backend.offset(state):
            evidence["readout_start_fingerprints"].append(fingerprint(state))
        else:
            evidence["readout_start_fingerprints"].append([])
        return original_read(*read_args, **read_kwargs)

    def generate(*_args, **_kwargs):
        evidence["generate_calls"] += 1
        raise AssertionError("A typed decision must never call autoregressive generation")

    with patch.object(inner_type, "__call__", forward), patch.object(backend, "load_state", load), \
            patch.object(memory.readout, "forward", read), patch.object(backend, "generate", generate):
        result = method(*args, **kwargs)
    return result, evidence


def run_case(backend, directory, case_name, text):
    from decision_memory import DecisionMemory, SESSION_ID

    question = "The first inspection passed and the second result is absent. Which action applies?"
    options = ["release", "hold", "UNKNOWN"]
    settings = dict(backend=backend, store_dir=directory, disk_budget_bytes=64 * 1024**2,
                    tenant_id="random-native-smoke", version=case_name)
    with DecisionMemory(**settings) as memory:
        receipt = memory.compile(text)
        prefix = memory.inspect()
        full_tokens = memory.audit_prompt(question, options)
        entry = memory.store.find_session(memory.identity, SESSION_ID)
        before_file = file_sha(entry.path)
        prefix_count = len(prefix["token_ids"])
        assert sum(receipt.operation_lengths) == prefix_count
        if case_name == "short":
            assert prefix_count < 512
        else:
            assert prefix_count > 512 and len(receipt.operation_lengths) > 1
        disk, disk_calls = counted_call(memory, memory.decide, question, options, capture_logprobs=True)
        replay, replay_calls = counted_call(memory, memory.decide_fresh, question, options,
                                           mode="replay", capture_logprobs=True)
        parity = compare(disk, replay)
        assert disk_calls["loads"] == 1 and replay_calls["loads"] == 0
        assert disk_calls["readout_calls"] == replay_calls["readout_calls"] == 1
        assert disk_calls["generate_calls"] == replay_calls["generate_calls"] == 0
        assert disk_calls["backbone_calls"] == [{"input_tokens": disk.input_suffix_tokens,
                                                  "start_offset": prefix_count}]
        assert len(replay_calls["backbone_calls"]) == len(receipt.operation_lengths) + 1
        assert [x["input_tokens"] for x in replay_calls["backbone_calls"][:-1]] == receipt.operation_lengths
        assert disk_calls["readout_start_fingerprints"] == replay_calls["readout_start_fingerprints"]
        assert disk.state_offset == replay.state_offset == len(full_tokens)
        assert disk.generated_tokens == replay.generated_tokens == 0
        assert file_sha(entry.path) == before_file
        assert memory.inspect()["snapshot_id"] == receipt.snapshot_id
        assert memory.inspect()["inactive_tensor_bytes"] == 0
        # Full-context baseline has a different floating-point schedule; report
        # its error, but don't confuse it with the exact storage parity gate.
        full, full_calls = counted_call(memory, memory.decide_fresh, question, options,
                                       mode="full", capture_logprobs=True)
        assert full_calls["loads"] == 0 and full_calls["readout_calls"] == 1
        assert full_calls["backbone_calls"] == [{"input_tokens": len(full_tokens), "start_offset": 0}]
        assert full.generated_tokens == 0 and full.state_offset == len(full_tokens)
        import numpy as np
        full_error = float(np.max(np.abs(np.asarray(full.full_logprobs, dtype=np.float64)
                                         - np.asarray(disk.full_logprobs, dtype=np.float64))))
    with DecisionMemory(**settings) as memory:
        reopened, reopen_calls = counted_call(memory, memory.decide, question, options, capture_logprobs=True)
        reopen_parity = compare(disk, reopened)
        assert reopened.snapshot_id == receipt.snapshot_id
        assert reopen_calls["loads"] == 1 and reopen_calls["readout_calls"] == 1
    return {"case": case_name, "compile": asdict(receipt), "full_input_tokens": len(full_tokens),
            "suffix_tokens": disk.input_suffix_tokens, "full_template_prefix_equal": True,
            "disk_replay": parity, "reopen": reopen_parity,
            "disk_calls": disk_calls, "replay_calls": replay_calls, "full_calls": full_calls,
            "full_schedule_max_abs_logprob_error": full_error,
            "snapshot_unchanged": True, "generated_tokens": 0}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-native", action="store_true", help="Explicit GPU-owner opt-in")
    parser.add_argument("--tokenizer", type=Path, default=DEFAULT_TOKENIZER)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_native:
        parser.error("GPU execution requires --run-native; syntax checking needs no MLX imports")
    if not args.tokenizer.is_dir():
        parser.error("Pinned tokenizer is not locally cached; this script never downloads")
    import mlx.core as mx
    from storage_bridge.mlx_backend import MLXBackend
    from decision_memory import execution_policy

    output = {"schema": "random-qwen3-native-decision-smoke-v1", "passed": False,
              "scope": "plumbing only; random weights; no capability or latency result",
              "seed": 20261101, "script_sha256": file_sha(__file__),
              "execution_policy": execution_policy(), "variants": []}
    source_guard = execution_policy()
    try:
        with tempfile.TemporaryDirectory(prefix="decision-native-smoke-") as tmp:
            root = Path(tmp)
            for dtype in ("bfloat16", "float32"):
                model_path = root / f"model-{dtype}"
                model_record = build_tiny_model(model_path, args.tokenizer, dtype)
                backend = MLXBackend(model_path, dtype="native", chunk_size=512)
                variant = {"dtype": dtype, "model": model_record,
                           "backend_identity_sha256": json_sha(backend.identity), "cases": []}
                texts = {"short": "Release only when both inspections pass. Missing results require hold.",
                         "long": "Release only when both inspections pass. Missing results require hold.\n"
                                 + "Manufacturing fixture note: valve inspection is recorded independently.\n" * 90}
                for case, text in texts.items():
                    variant["cases"].append(run_case(backend, root / f"{dtype}-{case}", case, text))
                output["variants"].append(variant)
                backend.release_memory()
                del backend
                gc.collect()
                mx.clear_cache()
                mx.synchronize()
        assert execution_policy() == source_guard, "Runtime source changed during native checks"
        output["temporary_models_and_stores_removed"] = True
        output["passed"] = True
    except Exception as error:
        output["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
    print(json.dumps({"passed": True, "variants": len(output["variants"]),
                      "cases": sum(len(v["cases"]) for v in output["variants"]),
                      "output": str(args.output.resolve())}))


if __name__ == "__main__":
    main()
