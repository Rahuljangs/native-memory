# Selected-label native decisions

This opt-in adapter keeps the frozen `decision_memory` prompt, native causal KV
checkpoint, integrity checks, and query-only suffix forward. It projects the
last hidden vector onto only the 2–26 offered label rows of the vocabulary
matrix. It does not generate text or retain an inactive KV cache.

For hidden vector `h`, vocabulary matrix `W`, and label indices `I`,
`(h Wᵀ)[I] = h (W[I])ᵀ` in real arithmetic. Different native matrix shapes can
round differently in BF16 or FP32. Native logit, probability, and argmax parity
must therefore be measured; the algebra is not a floating-point equivalence
guarantee. The prototype supports the ordinary, unquantized Qwen3 MLX model.

```python
import json
from pathlib import Path
from storage_bridge.mlx_backend import MLXBackend
from decision_memory_fast import SelectedLabelMemory

record = json.loads(Path("decision_models/tacit4b_record.json").read_text())
backend = MLXBackend(record["local_path"], dtype="native", chunk_size=512)
settings = dict(
    backend=backend,
    store_dir="selected_decisions/factory_a/sop_v1",
    disk_budget_bytes=512 * 1024**2,
    tenant_id="factory_a",
    version="sop_v1",
    cleanup_policy="standard",
)
with SelectedLabelMemory(**settings) as memory:
    memory.compile("A missing inspection result requires hold.")

with SelectedLabelMemory(**settings) as memory:
    result = memory.decide(
        "Batch K has a missing inspection result. Which action applies?",
        ["release", "hold", "retest", "UNKNOWN"],
    )
    print(result.answer, result.probabilities)
    assert result.generated_tokens == 0
    assert result.label_mass is None and not result.label_mass_available
    assert result.full_logprobs is None
```

Probabilities are a softmax over the supplied labels only. The full-vocabulary
normalizer and label mass are unavailable; `capture_logprobs=True` fails before
restoration. These probabilities are not calibrated correctness estimates.
`SelectedDecision` retains the original decision accounting fields and adds
`label_mass_available=False` and `vocabulary_projection="selected_rows"`.

The adapter exposes the original `compile`, `inspect`, `audit_prompt`, `close`,
and `decide_fresh(..., mode="replay"|"full")` interfaces. Matched-operation
replay is the storage-equivalence comparator. The full-context control uses
already compiled prefix token IDs and can have different floating-point
execution. Normal queries still hash and verify the saved state on every load.
The new readout identity binds the selected projection, cleanup policy, and
adapter source hashes, alongside the unchanged base/backend identities. Each
policy needs its own store; existing full-head stores cannot be silently reused.

`cleanup_policy="standard"` keeps the original cleanup. The explicit
`"refcount"` alternative synchronizes, clears MLX's allocator cache, and
synchronizes after dropping request-state references; it omits the explicit
process-wide `gc.collect()` call. It does not disable automatic Python GC or
retain KV tensors. Ordinary native KV objects have no ownership back-reference
cycle; this does not establish cleanup of unrelated interpreter cycles or a
bound on total OS memory. This policy is a candidate requiring native repeated
call validation and workload measurements, not a default speedup claim.

CPU checks:

```sh
.venv/bin/python -m unittest decision_memory_fast.test_runtime tests.test_decision_memory -q
```

The native diagnostic below acquires the shared exclusive GPU lock itself.
It checks matched-operation replay, 100 repeated refcount calls, cleanup answer
equality, and active MLX allocations, and reports full-vs-selected head rounding
differences. Its nested component timings and isolated head timings are
diagnostics, not a substitute for a balanced end-to-end benchmark.

```sh
.venv/bin/python decision_memory_fast/native_probe.py --run-native \
  --record decision_models/tacit4b_record.json \
  --output decision_memory_fast/results/tacit4b_native_probe.json
```

`--tiny-random` can replace `--record ...` for BF16 and FP32 plumbing checks.
Random-model results do not establish deployed-model accuracy or latency.
