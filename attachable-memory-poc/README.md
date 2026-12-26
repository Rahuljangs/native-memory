# Attachable Memory PoC

Attach one writable `.nmem` file to a supported language-model host. Keep
portable facts in the file and compile separate native attention-state tensors
for each model. Close the process, copy the file, reopen it, and continue using
the saved memory.

This is an isolated extension experiment for Native Memory. It does not change
the audited upstream repositories or their published results.

## What the file contains

`.nmem` is a versioned **SQLite application file**, with four tables:

- `records`: active JSON facts, source labels, scopes, and record revisions.
- `history`: previous writes and logical deletions.
- `state`: the current global revision.
- `artifacts`: optional model-specific **Safetensors** payloads stored as BLOBs,
  with model/prompt/revision bindings and payload checksums.

The file extension is a convention, not a new tensor encoding. SQLite provides
transactions and incremental writes; Safetensors encodes numerical arrays.
A metadata-only JSON format would also be portable but would need a separate
transaction/concurrency strategy. A bare tensor file does not provide the
source facts and update semantics this experiment needs.

```text
one memory.nmem
  portable facts + revisions + provenance
  optional Llama/model-A native state
  optional Qwen3/model-B native state
             |
       host selects model adapter
             |
     validate exact prefix and identity
             |
         ordinary inference
```

Facts are portable. Raw KV tensors remain specific to the exact model,
tokenizer, execution settings and runtime. A different model compiles its own
state from the same facts. Loading model A's raw tensors into model B is not
the mechanism. Trained cache translation is separate research.

## Implementation boundary

The portable store uses only Python's standard library. `messages(snapshot,
question)` supplies a text-level integration point for other chat hosts. The
implemented and tested native path uses the existing ContextLoft MLX backend
on Apple Silicon. Its supported native cache type is ordinary unquantized
`KVCache`; unsupported layouts or unstable chat-template prefixes fail
explicitly.

No TensorFlow changes or model training are required for this version. No
Transformers/PyTorch, vLLM, SGLang, llama.cpp, or remote-API native adapter has
been implemented or tested here. A closed text API can receive portable facts
through messages/tools, but this does not grant access to its internal tensors.

Every active record in a scope enters the model prefix. There is **no retrieval
index, learned memory layer, automatic conversation extraction, or unlimited
context**. The file is persistent; its selected tensors still occupy working
memory when used. Model weights remain unchanged and are not in the file.

## Install and run

Use Python 3.12. From the repository root, enter `attachable-memory-poc`:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python -m unittest discover -s tests -v
python -m attachable_memory --file demo.nmem remember launch_word '"cobalt"'
python -m attachable_memory --file demo.nmem show
python -m attachable_memory --file demo.nmem remember launch_word '"amber"'
python -m attachable_memory --file demo.nmem export demo-facts.nmem --facts-only
```

Offline tests can also run without installing the package:

```bash
PYTHONPATH=src python -S -m unittest discover -s tests -v
```

For native inference on Apple Silicon, install the tested ContextLoft revision:

```bash
python -m pip install "contextloft[mlx] @ git+https://github.com/Rahuljangs/contextloft.git@7365c4613fa655e8f749edd8a7880d851fb90ed1"
cp models.example.json models.local.json
```

Set the local model and shared GPU-lock paths in `models.local.json`. The
recorded runs used existing local checkpoints
`HuggingFaceTB/SmolLM2-135M-Instruct@12fd25f77366fa6b3b4b768ec3050bf629380bac`
and `morriszjm/Tacit-4B@af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5`.
Models are not bundled or downloaded automatically. The executed MLX environment
used `mlx==0.32.4` and `mlx-lm==0.32.2`.

To query, replace the model path with your existing local directory:

```bash
python -m attachable_memory --file demo.nmem ask \
  "What is my launch word? Reply with only the word." --model /path/to/local/model
```

Run the fixed real-model suite into a **new** output directory:

```bash
python -u experiments/run_poc.py \
  --config models.local.json --output runs/my-new-run
python experiments/check_portability.py \
  --config models.local.json --run runs/my-new-run
```

The suite holds the configured GPU coordination lock, uses local weights,
launches separate processes, and verifies frozen Python source hashes before
and after each worker. It does not call paid APIs. Core storage works without
MLX. Historical JSON receipts are under `runs/2026-12-24-v2/`; generated memory
files and machine-local configuration are excluded from Git. See `RESULTS.md`
and `runs/EXPORT.json` for the measurements and path-normalization record.

## Host integration

```python
from attachable_memory import MemoryFile
from attachable_memory.host import NativeMemoryHost
from contextloft.mlx_backend import MLXBackend

host = NativeMemoryHost(MLXBackend("/path/to/local/model"))
with MemoryFile("person.nmem") as memory:
    memory.put("launch_word", "cobalt", source="user")
    print(host.ask(memory, "What is my launch word?").text)

    memory.put("launch_word", "amber", source="user correction")
    print(host.ask(memory, "What is my launch word?").text)

    # Temporary changed assumptions: the saved value remains amber.
    print(host.ask(memory, "What is my launch word?",
                   overrides={"launch_word": "violet"}).text)
```

These writes are explicit host/user actions. A chat application could expose
`put` and `delete` as model tools with its own authorization and fact-validation
policy. This PoC does not automatically trust a model-generated memory update.

## Updates and consistency

- Every mutation advances the global revision and invalidates all stored
  tensor artifacts. The next query recompiles. Selective invalidation is future
  work; the current conservative behavior is deliberate.
- Cache keys include backend identity, the exact prefix token sequence, scope,
  and snapshot digest/revision. Cache state is saved before query generation.
  RAM hits clone the prefix, so answers do not contaminate the shared state.
- An answer reflects the revision returned with it. A concurrent change during
  compilation raises `StaleRevisionError`; the caller can retry. This is snapshot
  consistency, not a promise that facts cannot change during inference.
- Temporary overrides retain provenance and never commit facts or tensors.
- Scopes are namespaces, **not authorization boundaries**. The host controls file
  access. Prompt instructions are not a proven injection defense.
- `forget` removes active recall but retains history. It is **not secure erase**.
  The file contains readable source data and model state; there is no encryption.
- The BLOB checksum detects accidental corruption. It is not authentication of
  files supplied by an adversary. This prototype expects trusted local files.
- Use `export()` for a consistent live-file copy. Directly copying the single
  file is appropriate after all writers close. `include_artifacts=False` creates
  a compact export that retains facts/history and rebuilds tensors on demand.

## Research positioning

Attaching persistent memory is useful engineering, but the general idea already
exists. Relevant primary sources include [Letta Agent File](https://github.com/letta-ai/agent-file),
[Mem0](https://arxiv.org/abs/2504.19413), [LMCache](https://arxiv.org/abs/2510.09665),
and [Cache-to-Cache](https://proceedings.iclr.cc/paper_files/paper/2026/hash/474ada926b331d78f06d95e8913111cc-Abstract-Conference.html).
[LongMem](https://arxiv.org/abs/2306.07174) and [Titans](https://arxiv.org/abs/2501.00663)
are examples of architectures with learned memory mechanisms, rather than
arbitrary frozen models understanding a new tensor file without training.

The next research question is whether evolving memory can remain accurate and
economical across model switches, corrections, deletions, and changed
assumptions. Potential contributions include selective rebuilding or a measured
translation capability beyond existing baselines. The current small PoC does
not establish novelty, broad generalization, improved reasoning, or publication
readiness.
