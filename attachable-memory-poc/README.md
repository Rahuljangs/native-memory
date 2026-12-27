# Attachable Memory PoC

Attach one writable `.nmem` file to a supported language-model host. Keep
portable facts in the file and compile separate native attention-state tensors
for each model. Close the process, copy the file, reopen it, and continue using
the saved memory.

This is an isolated extension experiment for Native Memory. It does not change
the audited upstream repositories or their published results.

The December 24 baseline is documented in [RESULTS.md](RESULTS.md). The newer
selected-view, retrieval and workflow experiments have separate
[exploration results](EXPLORATION_RESULTS.md) and
[research directions](RESEARCH_DIRECTIONS.md). Those experiments must be judged
from their own recorded protocols; the baseline measurements do not establish
benefits for the new mechanisms.

The newer [procedure revalidation study](revalidation-study/README.md) adds scoped validation receipts to the same `.nmem` file, standardizes finite tool calls with JSON Schema, and tests real NumPy, pandas and Pydantic upgrades. Its [combined results](revalidation-study/RESULTS.md) retain matched JSON/existing-system controls, shared-probe-cache accounting and supplementary failure cases.

The [six-family upgrade study](boundary-study/README.md) tests input boundary checks and automatic retirement of a failed receipt after reopening the same file. The [results](boundary-study/RESULTS.md) include shared-cache baselines, two live library examples and a separate test of the risk of blocking a successful retry.

## What the file contains

`.nmem` is a versioned **SQLite application file**, with four tables:

- `records`: active JSON facts, source labels, scopes, and record revisions.
- `history`: previous writes and logical deletions.
- `state`: the current global revision.
- `artifacts`: optional derived payloads stored as BLOBs. The native hosts use
  model-specific **Safetensors**, with model/prompt bindings and payload checksums.
  The advice-lifecycle check also stores derived decisions as JSON bytes. Legacy
  artifacts bind the global revision; tagged view artifacts bind selected record
  dependencies.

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

`NativeMemoryHost` includes every active record in one scope. The newer
`ViewMemoryHost` can include explicit keys, and `BM25Retriever` supplies a small
lexical selection baseline. There is no persistent retrieval index, learned
memory layer, automatic conversation extraction or unlimited context. The file
is persistent; its selected tensors still occupy working memory when used.
Model weights remain unchanged and are not in the file.

`TaskWorkflow` is a separate, CPU-only checkpoint state machine over the same
records. It does not call a model or execute tools by itself.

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

Run the original fixed real-model suite into a **new** output directory:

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

## Original host integration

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

The December 27 suite uses [exploration-models.example.json](exploration-models.example.json)
for Tacit-4B and Qwen3-14B. Its [results and reproduction commands](EXPLORATION_RESULTS.md)
include the fixed primary run, an explicitly post-observation Qwen retrieval
replication, the CPU handoff study and an independent receipt verifier.

## Selected views and dependency-bound caches

`build_view` captures selected records, their source labels and record revisions
in one database snapshot. Its prompt content excludes the global database
revision, so unrelated writes need not change that prefix. `keys=None` selects
the whole scope, `keys=[]` selects nothing, and named missing keys are represented
explicitly. A whole-scope view also depends on changes to that scope's membership.

This example needs only the standard library and the installed package:

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from attachable_memory import MemoryFile
from attachable_memory.views import build_view

with TemporaryDirectory() as directory:
    with MemoryFile(Path(directory) / "views.nmem") as memory:
        memory.put("launch_word", "cobalt", source="user")
        memory.put("base_city", "Porto", source="profile")
        first = build_view(memory, keys=["launch_word", "missing_key"])

        memory.put("base_city", "Rome", source="profile correction")
        second = build_view(memory, keys=["launch_word", "missing_key"])
        assert first.digest == second.digest
        assert second.revision > first.revision
        assert second.missing_keys == ["missing_key"]

        assumed = build_view(memory, keys=["launch_word"],
                             overrides={"launch_word": "violet"})
        assert assumed.ephemeral
        assert "cobalt" not in assumed.text
        print(assumed.text)
```

The original value remains in the view's audit dependencies, outside the active
hypothetical prompt. Overrides cannot introduce keys outside an explicit
selection. They never update stored facts and never admit a compiled artifact.
This representation differs from the original host's retained baseline format.

With the native dependencies installed and `models.local.json` configured, the
same view can back fresh, disk or RAM inference:

```python
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from attachable_memory import MemoryFile
from attachable_memory.views import ViewMemoryHost
from contextloft.mlx_backend import MLXBackend

config = json.loads(Path("models.local.json").read_text())
host = ViewMemoryHost(MLXBackend(config["models"][0]["path"]))
with TemporaryDirectory() as directory:
    with MemoryFile(Path(directory) / "native-views.nmem") as memory:
        memory.put("launch_word", "cobalt", source="user")
        memory.put("base_city", "Porto", source="profile")
        question = "What is my launch word? Reply with only the word."
        first = host.ask(memory, question, keys=["launch_word"], mode="disk")
        memory.put("base_city", "Rome", source="profile correction")
        second = host.ask(memory, question, keys=["launch_word"], mode="disk")
        print(first.cache_source, second.cache_source, second.text)
        print(second.to_dict()["citations"])
```

This demonstrates the API; model answer correctness still needs evaluation.
`mode="fresh"` recomputes the selected prefix. `mode="disk"` restores or compiles
it in the file. `mode="hot"` uses cloned process-local native states. All three
use the same selected prefix and numerical operation boundaries.

By default, view artifacts retain at most eight entries and 256 MiB of live
payload plus metadata; hot retention allows four entries and 128 MiB of backend
state. Constructor options `artifact_max_entries`, `artifact_max_bytes`,
`hot_max_entries` and `hot_max_bytes` change those bounds. Disk admission evicts
oldest inserted view artifacts; hot admission uses least recently used order.
An oversized prefix can still run but returns `compiled_unstored` or
`ram_unstored`, with `artifact_admitted=False`. These limits exclude active
inference, weights, temporary copies, legacy artifacts and SQLite allocated/free
pages. They are not total-memory or filesystem-size guarantees.

## Lexical retrieval over records

`BM25Retriever` ranks the current records in one scope using key, value and
source text. It rebuilds lexical statistics on every query. Ties are resolved by
key order; a query without positive term overlap returns an empty selection.
There is no answer oracle, embedding model or hidden source routing.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from attachable_memory import MemoryFile
from attachable_memory.views import BM25Retriever, build_view

with TemporaryDirectory() as directory:
    with MemoryFile(Path(directory) / "retrieval.nmem") as memory:
        memory.put("shipping_day", "Deliveries leave each Thursday.",
                   source="operations handbook")
        memory.put("build_tool", "The build uses Make.", source="developer guide")
        retriever = BM25Retriever(memory)
        ranked = retriever.rank("shipping deliveries", k=1)
        keys = [hit["key"] for hit in ranked]
        view = build_view(memory, keys=keys)
        print(ranked)  # Key, source, scope, revisions and lexical score.
        print(view.text)
        # With a configured native host:
        # answer = host.ask(memory, "When do deliveries leave?", keys=keys)
```

`select(query, k)` returns only the ranked keys. `rank(query, k)` also returns
source metadata and the retrieval snapshot revision. Each host request captures
a new selected-record snapshot; retrieval and generation are not one atomic
operation across concurrent writes. The host's answer identifies the revision
actually used. Applications needing a single retrieval/answer snapshot require
additional orchestration. Citations identify supplied records, not verified
support for every generated claim.

## Durable workflow checkpoints and handoff

`TaskWorkflow` stores a typed task record in a dedicated scope, with ordered
steps, an owner label, a handoff epoch and completion receipts. This runnable
example closes the first connection before another worker resumes. No model or
external service is involved. See [HANDOFF.md](HANDOFF.md) for the separate
restart/handoff experiment, durable-log baseline and effect-retry limits:

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from attachable_memory import MemoryFile
from attachable_memory.workflow import TaskWorkflow

with TemporaryDirectory() as directory:
    path = Path(directory) / "workflow.nmem"
    with MemoryFile(path) as memory:
        workflow = TaskWorkflow(memory, scope="tasks")
        task = workflow.create("report", [
            {"name": "collect", "kind": "local"},
            {"name": "summarize", "kind": "local"},
        ])
        task = workflow.claim(task, "worker-a")
        task = workflow.complete_local(task, "worker-a", "collect",
                                       {"records": ["example evidence"]})
        task = workflow.handoff(task, "worker-a", "worker-b")

    with MemoryFile(path) as memory:
        workflow = TaskWorkflow(memory, scope="tasks")
        task = workflow.read("report")
        assert task.state["owner"] == "worker-b"
        assert task.state["cursor"] == 1
        task = workflow.complete_local(task, "worker-b", "summarize",
                                       {"summary": "One example record."})
        assert task.state["status"] == "done"
```

Every transition uses `MemoryFile.compare_and_put(..., expected_revision=...)`
inside a write transaction. Stale transitions raise `StaleRevisionError`.
The comparison uses the **global** revision, so an unrelated fact or scope
update can also cause a safe false conflict. Re-read and validate the current
task before retrying. Worker names and epochs prevent mistaken stale callers;
they are not authentication or authorization credentials.

For a step with `kind="external"`, `prepare_effect` records its payload and a
stable idempotency key. The application then performs the effect and calls
`acknowledge_effect` with a matching receipt. Those are separate transactions:
a crash after the external action but before its checkpoint can cause a retry.
Only a downstream service honoring that idempotency key can deduplicate the
effect. The state machine does not provide exactly-once external execution,
and local work can also repeat if a crash precedes its checkpoint.

## Updates and consistency

- Every mutation advances the global revision. `NativeMemoryHost` artifacts
  still invalidate on every mutation, preserving the original behavior.
  `ViewMemoryHost` artifacts survive only while their selected dependencies
  match. A selected record's edit, deletion or reinsertion invalidates its view;
  adding a requested missing key also invalidates it. Changes elsewhere can
  preserve explicit-key artifacts. Whole-scope views depend on all changes in
  that scope, including membership changes, but not on other scopes.
- Cache keys include backend identity, the exact prefix token sequence and
  either the original snapshot binding or the selected dependency binding.
  Cache state is saved before query generation.
  RAM hits clone the prefix, so answers do not contaminate the shared state.
- An answer reflects the snapshot revision returned with it. A concurrent
  dependency change during view compilation raises `StaleRevisionError`;
  unrelated writes can still permit admission. The original host checks the
  global revision instead. This is snapshot consistency, not a promise that
  facts cannot change during inference.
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
assumptions. Selected dependency binding, lexical retrieval and durable task
checkpoints are now implemented as separate experimental paths; their value
must be measured against strong caching, retrieval and durable-log baselines.
Learned cache translation remains separate research. These small PoCs do not
establish novelty, broad generalization, improved reasoning or publication
readiness. See the separate [exploration results](EXPLORATION_RESULTS.md) and
[research directions](RESEARCH_DIRECTIONS.md) for the evaluation and next steps.

The subsequent [procedure-transfer study](transfer-study/RESULTS.md) tests saved
rules after fact edits, deletions and tool-version changes, with matched JSON,
actual Mem0/LangGraph storage controls and SEPM native applicability filtering.
It includes a separate real NumPy upgrade pilot, raw receipts, reproducible
figures and an offline verifier. The comparisons retain negative results and
do not establish a file-format reasoning advantage or main-track paper readiness.
