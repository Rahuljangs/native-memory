# Actual local memory-store baselines

These integrations call **Mem0 OSS `Memory`** and **LangGraph `SqliteStore`** from the installed packages. They accept the study's identical, explicit, verified JSON memories. They do not reimplement either system, and they do not ask either system to extract or learn procedures. This is a controlled comparison of explicit memory retention, retrieval and an application-supplied dependency filter. It is **not an end-to-end evaluation of autonomous Mem0 or LangGraph agents**, or evidence of superiority to their full capabilities.

## Frozen environment and provenance

Installed on 2026-12-27 in the separate `transfer-study/.venv`, using Python 3.12.14. The existing MLX environment was not changed. All 67 resolved Python distributions are pinned in [requirements.txt](requirements.txt), including:

- `mem0ai==2.2.1`, `qdrant-client==1.21.0`, `ollama==0.6.5`.
- `langgraph-checkpoint-sqlite==3.2.0`, `langgraph-checkpoint==4.4.2`, `langchain-core==1.9.7`, `sqlite-vec==0.1.9`.
- `fastembed==0.10.0`, `onnxruntime==1.32.0`.

Packages came from PyPI. Release provenance: [Mem0 2.2.1](https://pypi.org/project/mem0ai/2.2.1/), [LangGraph SQLite 3.2.0](https://pypi.org/project/langgraph-checkpoint-sqlite/3.2.0/), and [FastEmbed 0.10.0](https://pypi.org/project/fastembed/0.10.0/). `adapter.provenance()` returns the installed versions and hashes of the backend source files actually called; `model_provenance()` records all downloaded model files, sizes and SHA-256 values.

Both systems use the same dense embedding alias, `BAAI/bge-small-en-v1.5`, 384 dimensions. FastEmbed resolves it to the official [Qdrant ONNX export](https://huggingface.co/Qdrant/bge-small-en-v1.5-onnx-Q/tree/aa8f8b060edb00e03bfdd08813a2949946c8ba55). The retained revision is `aa8f8b060edb00e03bfdd08813a2949946c8ba55`; `model_optimized.onnx` is 66,465,124 bytes with SHA-256 `51f1bd0addd6e859e42c2c8021a5e5461385bb676a649f4b269aa445449f2431`.

Mem0 also uses its native sparse BM25 encoder, [Qdrant/bm25](https://huggingface.co/Qdrant/bm25/tree/22b8d2af71a76161e18dd432d2cee0eefa66e412), revision `22b8d2af71a76161e18dd432d2cee0eefa66e412`. Dense model, tokenizer and sparse assets together contain 67,204,405 bytes. They are kept under the ignored `.venv/fastembed-cache`; weights are not repository artifacts. CPU execution was verified. No MLX model is loaded by these adapters.

## Configuration and actual calls

`Mem0Adapter` uses `Memory.from_config` with the supported `fastembed` embedder, persistent **in-process Qdrant local mode**, and a separate SQLite history file. `put` calls `Memory.add(..., infer=False)` for a new study key and `Memory.update(..., text=...)` for an existing key. `get`, `get_all`, `delete`, and `search` are Mem0 methods. The study key is also stored as metadata so it can be recovered after reopening; there is no separate JSON truth store. `retrieve` calls native `Memory.search` with `top_k=limit`, the namespace filter, and native defaults `threshold=0.1`, `rerank=False`. In this version that retrieval combines dense similarity and BM25. Optional spaCy is absent, so no spaCy entity linking or lemmatization is evaluated.

Mem0 requires an LLM object at initialization even for explicit writes. The adapter configures its real Ollama client to `127.0.0.1:9` with an unused model name. There is no Ollama daemon or LLM invocation: `infer=False` bypasses fact extraction, and explicit updates/retrieval do not need it. Any accidental call would fail at the loopback endpoint instead of using a paid service. No LLM or embedder is replaced by a mock. See the official [FastEmbed configuration](https://docs.mem0.ai/components/embedders/models/fastembed), [OSS configuration](https://docs.mem0.ai/open-source/configuration), and [Mem0 implementation](https://github.com/mem0ai/mem0/blob/main/mem0/memory/main.py); the local source hashes disambiguate the tested release from changing upstream `main`.

`LangGraphAdapter` uses the actual `langgraph.store.sqlite.SqliteStore`, its `setup`, `put`, `get`, `delete`, and `search` methods. The SQLite connection uses autocommit, as the package's `from_conn_string` helper does. Its optional semantic index is enabled with 384 dimensions and the same canonical JSON text, embedded locally by FastEmbed. Retrieval is native `SqliteStore.search(query=..., limit=...)`, using its vector index. This evaluates the long-term store, **not a graph execution/checkpointer or an automatic memory-writing agent**. See the official [store API](https://reference.langchain.com/python/langgraph.store/base/BaseStore/put), [memory documentation](https://docs.langchain.com/oss/python/langgraph/add-memory), and [SQLite implementation](https://github.com/langchain-ai/langgraph/blob/main/libs/checkpoint-sqlite/langgraph/store/sqlite/base.py).

Both adapters preserve the same payload via a canonical JSON envelope containing `key` and `value`. Neither implements dependency filtering. Updating/deleting a fact record leaves another procedure record intact unless the application explicitly changes/deletes it. The raw arm should use this retained candidate; the filtered arm should apply the same published dependency rule to that same candidate and the same current manifest. Candidate retrieval failures must be retained in results, not replaced with a known correct note. Identical resulting prompts do not require duplicate quality inference; report that equality and avoid counting repeated prompts as independent evidence.

## API

`Mem0Adapter(directory, namespace="transfer-study")` and `LangGraphAdapter(directory, namespace="transfer-study")` share:

- `put(key: str, value: dict) -> None`: insert or explicitly replace one key.
- `get(key) -> dict | None`, `current() -> dict[str, dict]`.
- `list() -> list[dict]`: rows contain `key`, `value`, `backend_id`.
- `delete(key) -> bool`: whether a matching key existed.
- `retrieve(question, limit=4) -> list[dict]`: native ranked rows additionally contain `score`.
- `provenance() -> dict`, `close()`, and context-manager support.

Minimal example, run from this directory with `.venv/bin/python`:

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from baselines import Mem0Adapter, LangGraphAdapter

with TemporaryDirectory() as directory:
    for adapter_type in (Mem0Adapter, LangGraphAdapter):
        with adapter_type(Path(directory) / adapter_type.__name__) as memory:
            memory.put("procedure", {
                "text": "For urgent cargo use AIR.",
                "depends_on": {"routing-policy": {"revision": 1}},
            })
            memory.put("routing-policy", {"revision": 2})
            assert memory.get("procedure") is not None  # explicit retained note
            print(adapter_type.__name__, memory.retrieve("urgent cargo", limit=2))
```

The store directory is chosen by the caller. Use a temporary directory or an ignored local working directory for study databases. The study is serial: Mem0's key lookup followed by add/update is not a transactional multi-writer upsert. The list/current helper refuses a 10,000-record result instead of silently returning a potentially truncated snapshot. Retrieval scores are backend-specific and should not be directly compared across the two systems.

## Installation and verification

The setup commands require `uv` and Git. From the PoC root, create an isolated Python 3.12 environment and install the pinned requirements:

```sh
uv venv --python 3.12.14 transfer-study/.venv
uv pip install --python transfer-study/.venv/bin/python -r transfer-study/requirements.txt
```

Populate the small local model cache once, before importing `baselines`. This setup downloads public model files at the exact retained revisions and checks every file against the committed clean receipt. FastEmbed's Mem0 provider does not expose a revision option, so the snippet binds the `main` references **inside this isolated cache only** to those pinned snapshots. Task replay then stays offline:

```sh
HF_HUB_OFFLINE=0 HF_HUB_DISABLE_TELEMETRY=1 \
transfer-study/.venv/bin/python - <<'PY'
from pathlib import Path
import hashlib
import json
from huggingface_hub import snapshot_download

cache = Path("transfer-study/.venv/fastembed-cache").resolve()
expected = json.loads(Path("transfer-study/evidence/external-candidates.json").read_text())["provenance"]["models"]["files"]
assets = [
    ("Qdrant/bge-small-en-v1.5-onnx-Q", "aa8f8b060edb00e03bfdd08813a2949946c8ba55"),
    ("Qdrant/bm25", "22b8d2af71a76161e18dd432d2cee0eefa66e412"),
]
for repository, revision in assets:
    folder = "models--" + repository.replace("/", "--")
    prefix = f"{folder}/snapshots/{revision}/"
    filenames = [name[len(prefix):] for name in expected if name.startswith(prefix)]
    snapshot = Path(snapshot_download(repository, revision=revision,
                    cache_dir=str(cache), allow_patterns=filenames))
    assert snapshot.name == revision
    for filename in filenames:
        data = (snapshot / filename).read_bytes()
        recorded = expected[prefix + filename]
        assert len(data) == recorded["bytes"]
        assert hashlib.sha256(data).hexdigest() == recorded["sha256"]
    references = cache / folder / "refs"
    references.mkdir(exist_ok=True)
    (references / "main").write_text(revision)
print("Pinned embedding assets verified")
PY
```

This is public model-asset download only; no task data is sent. The installed package versions are pinned, but the requirements file is not a wheel-hash lock or a signed supply-chain attestation. `model_provenance()` records the files actually present. A different package build or snapshot is a different configuration and must be recorded, not silently treated as the original run.

Importing `baselines` disables Mem0 and LangSmith telemetry, sets Hugging Face offline mode, and points model caches and Mem0's auxiliary home to the ignored environment directory. Constructors and all task operations were tested with `socket.socket.connect` patched to reject any connection; **zero connection attempts** occurred. This check is a test of this pinned configuration, not a general claim about every provider or future release.

```sh
PYTHONDONTWRITEBYTECODE=1 transfer-study/.venv/bin/python \
  -m unittest discover -s transfer-study -p 'test_baselines.py' -v
```

All four integration tests passed on 2026-12-27, each exercising both real systems: exact nested JSON round-trip, explicit updates and retained dependent notes; native semantic retrieval and stable update identity; reopen/namespaces/delete/reinsert; invalid JSON/limits failing closed. This is functional integration evidence, not model-quality evidence. The dense embedder truncates inputs at 512 tokens; long procedure documents can lose retrieval features even though the exact stored JSON remains available.

Generate a new candidate receipt with the real stores and all three application policies:

```sh
PYTHONDONTWRITEBYTECODE=1 transfer-study/.venv/bin/python \
  transfer-study/external_candidates.py --output /tmp/new-external-candidates.json
```

The destination must not already exist. The script resets all three families before every case, records its protocol before replay, verifies stored state, blocks socket connections, and keeps databases in a temporary directory. The main candidates use explicit public-family routing; separate native semantic diagnostics use only family and public request. The diagnostics have three unique queries over three notes plus source bindings, repeated across 36 conditions per system. They do not measure broad retrieval quality. Per-case `update_seconds` is repeated in the three policy rows for joining; use `case_receipts` when summing actual update cost.

No old `.nmem` source files, model weights, or existing MLX environment were changed. The task runner must report storage/retrieval preparation cost separately from LLM execution, and preserve the distinction between this explicit-write configuration and a full system that learns or revises its own memories.
