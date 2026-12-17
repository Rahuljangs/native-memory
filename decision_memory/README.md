# Native memory for Tacit choice decisions

This prototype compiles an explicitly selected policy into native causal KV
state, saves it to disk, and restores it for a typed decision. Each normal query
tokenizes only its question, options and fixed prompt tail, then runs one model
forward over that suffix. It generates **zero tokens**: the returned answer is
one of the caller's options, selected from the model's option-label logits.

The tested prompt comes from Apache-2.0 licensed
[Tacit-4B](https://huggingface.co/morriszjm/Tacit-4B/tree/af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5),
a trained Qwen3 decision model. The reference source and license are retained in
`decision_models/reference`. No downloaded Python is imported by this runtime.

The [completed local evaluation](../research/TYPED_DECISION_RESULTS.md) includes
accuracy, option-order sensitivity, restart parity, request timing, snapshot
size and active allocation measurements on the actual BF16 Tacit-4B checkpoint.

## Compile, close, reopen, decide

Run from the repository root after `decision_models/download_model.py` has
completed its pinned download and hash checks:

```python
import json
from pathlib import Path

from storage_bridge.mlx_backend import MLXBackend
from decision_memory import DecisionMemory

record = json.loads(Path("decision_models/tacit4b_record.json").read_text())
backend = MLXBackend(record["local_path"], dtype="native", chunk_size=512)
settings = dict(
    backend=backend,
    store_dir="my_decision_memory/factory_a/sop_v1",
    disk_budget_bytes=512 * 1024**2,
    tenant_id="factory_a",
    version="sop_v1",
)

with DecisionMemory(**settings) as memory:
    receipt = memory.compile(
        "Inspection rule: release a batch only when every inspection passes. "
        "A missing inspection result requires hold."
    )
    print(receipt.snapshot_id)

# Reopening reads metadata and validates the exact model/reader/prompt identity.
# The same code also works after a process restart and a fresh backend load.
with DecisionMemory(**settings) as memory:
    result = memory.decide(
        "Batch K has passed the dimensional inspection; its leak test is missing. "
        "Which action follows the inspection rule?",
        ["release", "hold"],
    )
    print(result.answer, result.probabilities, result.label_mass)
    assert result.generated_tokens == 0
```

Each directory is one immutable tenant/version. Recompiling identical text is
idempotent. Changed policy text requires another version and directory. Wrong
tenant/version/model/reader identities fail before any checkpoint is reused.
The `prompt_source_model` identity identifies the prompt's origin; the separate
backend identity hashes the actual weights and runtime. Compatible Qwen3 weights
may satisfy the runtime contract without themselves being Tacit weights; the
benchmark additionally verifies the pinned Tacit model record.

Queries do not commit their temporary KV state. They restore and verify one
checkpoint, consume only the query suffix, and discard the resulting state.
The object retains metadata and token IDs, with no inactive tensor cache. Closing
the memory releases its store lock; it does not unload the shared model backend.
Serialize all access to a backend, including across different memory instances.

## Results and controls

`Decision` exposes `answer`, `index`, `options`, `labels`, `label_token_ids`,
`label_logits`, `probabilities`, `label_mass`, `snapshot_id`, `memory_tokens`,
`input_suffix_tokens`, `processed_tokens`, `state_offset`, `mode`, and
`generated_tokens`. With `capture_logprobs=True`, `full_logprobs` contains the
full float32 vocabulary log-probabilities as a Python list; otherwise it is
`None`. Capturing that vector adds transfer and allocation cost.

The probabilities are the softmax **conditional on the supplied labels**.
`label_mass` separately reports their total probability mass in the vocabulary.
Neither quantity certifies factual correctness or calibrated manufacturing
confidence. Ties choose the first supplied option. Option order can affect the
model, and a missing-information response must be an explicit offered option.

```python
disk = memory.decide(question, options, capture_logprobs=True)
replay = memory.decide_fresh(
    question, options, mode="replay", capture_logprobs=True
)
full = memory.decide_fresh(
    question, options, mode="full", capture_logprobs=True
)
memory.audit_prompt(question, options)  # explicit full-text tokenization audit
```

`replay` recomputes the prefix with its recorded compilation block lengths, then
runs the same suffix forward. It is the comparator for storage/restoration
equivalence. `full` processes the complete context in one forward; different
floating-point execution schedules can differ, so its parity is measured
separately. Both fresh controls reuse compiled prefix token IDs rather than
retokenizing the policy, making `full` a conservative pretokenized full-context
baseline. `audit_prompt` independently renders/tokenizes the complete native
Tacit prompt and checks exact prefix-plus-suffix equality; it is not part of the
normal decision path. `inspect()` exposes the stored text and token ledger for
these explicit audits. For the no-policy control, compile an empty string in a
separate directory, then use `decide_fresh(..., mode="full")` so that control
recomputes its short prompt without an unnecessary empty-checkpoint restore.

## Supported boundary and limits

Only choice questions with 2–26 distinct, nonempty options are currently
supported. The suffix must fit `min(512, backend.chunk_size)` tokens, and the
whole context must fit the model. There is no automatic truncation, retrieval,
fallback, reasoning escalation, or probability-based retry. The native readout
currently accepts the exact ordinary Qwen3 MLX model and existing MLXBackend.

The saved prompt ends at the fixed ASCII word `Question`; the suffix starts
with a colon and space. The pinned NFC normalizer, isolated Qwen3 regex and BPE
cannot merge across that boundary. Added tokens contain no colon and cannot
span it. Construction rejects unsupported tokenizer configurations and chat
templates; each query also checks the boundary using only this constant anchor
and its suffix. Weights and tokenizer internals must remain immutable after
backend construction. An explicit audit can check arbitrary full prompts.

Memory is bounded by native context. Disk persistence avoids recomputing the
prefix; its restored KV still occupies RAM during the decision, and model
weights remain resident. The byte budget covers checkpoint payload and canonical
metadata, excluding SQLite overhead, temporary files and OS caches. Integrity
checks protect against accidental corruption, not malicious filesystem access.
Missing/corrupt state fails closed instead of silently answering without memory.
If cleanup fails after compilation, `DecisionFinalizationError` exposes the
committed snapshot ID so callers can distinguish a commit from a failed write.

CPU tests (including the pinned tokenizer when locally available):

```sh
.venv/bin/python -m unittest tests.test_decision_memory -v
```
