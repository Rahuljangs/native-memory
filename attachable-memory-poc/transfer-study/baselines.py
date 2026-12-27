"""Actual, local explicit-write Mem0 and LangGraph store integrations.

These adapters do not extract procedures, infer updates, or filter dependencies.
Their JSON envelope only preserves the shared study key and exact payload. See
BASELINES.md for the pinned configuration and the limits of this comparison.
"""
from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import sqlite3
from typing import Any


STUDY_DIR = Path(__file__).resolve().parent
CACHE_DIR = STUDY_DIR / ".venv" / "fastembed-cache"
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
MAX_RECORDS = 10_000

# Set before importing either package. Model downloads are a separate setup step.
os.environ["MEM0_TELEMETRY"] = "False"
os.environ["MEM0_DIR"] = str(STUDY_DIR / ".venv" / "mem0-home")
os.environ["LANGSMITH_TRACING"] = "false"
os.environ["LANGCHAIN_TRACING_V2"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["FASTEMBED_CACHE_PATH"] = str(CACHE_DIR)


def canonical(value: Any) -> str:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def _envelope(key: str, value: dict) -> dict:
    if not isinstance(key, str) or not key.strip():
        raise ValueError("key must be a nonempty string")
    if not isinstance(value, dict):
        raise TypeError("value must be a JSON dictionary")
    # Copy through JSON so callers cannot mutate a retained reference.
    return json.loads(canonical({"key": key, "value": value}))


def _limit(limit: int) -> None:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1 or limit >= MAX_RECORDS:
        raise ValueError(f"limit must be between 1 and {MAX_RECORDS - 1}")


def _versions() -> dict[str, str]:
    names = ("mem0ai", "langgraph-checkpoint-sqlite", "langgraph-checkpoint",
             "langchain-core", "fastembed", "qdrant-client", "onnxruntime", "sqlite-vec", "ollama")
    return {name: importlib.metadata.version(name) for name in names}


def _file_receipt(path: Path) -> dict:
    return {"bytes": path.stat().st_size, "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def model_provenance() -> dict:
    """Record the actual downloaded revisions and file contents, not just aliases."""
    files = {}
    for path in sorted(CACHE_DIR.glob("models--*/snapshots/*/**/*")):
        if path.is_file():
            files[str(path.relative_to(CACHE_DIR))] = _file_receipt(path)
    return {"dense_model": EMBEDDING_MODEL, "dimension": 384, "files": files,
            "execution": "CPUExecutionProvider", "downloaded_model_bytes": sum(x["bytes"] for x in files.values())}


class _Adapter:
    def current(self) -> dict[str, dict]:
        return {row["key"]: row["value"] for row in self.list()}

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()


class Mem0Adapter(_Adapter):
    """Mem0 OSS Memory with infer=False, local Qdrant and its FastEmbed provider."""

    def __init__(self, directory: str | Path, namespace: str = "transfer-study"):
        from mem0 import Memory
        import mem0.memory.telemetry as telemetry

        if telemetry.MEM0_TELEMETRY:
            raise RuntimeError("Mem0 was imported with telemetry enabled; start a fresh process")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.namespace = namespace
        self.memory = Memory.from_config({
            "embedder": {"provider": "fastembed", "config": {"model": EMBEDDING_MODEL, "embedding_dims": 384}},
            "vector_store": {"provider": "qdrant", "config": {
                "path": str(self.directory / "qdrant"), "collection_name": "explicit_memories",
                "embedding_model_dims": 384, "on_disk": True}},
            # infer=False never invokes this client. An accidental LLM request fails
            # at a closed loopback port instead of reaching an external service.
            "llm": {"provider": "ollama", "config": {
                "model": "unused-explicit-writes", "ollama_base_url": "http://127.0.0.1:9"}},
            "history_db_path": str(self.directory / "history.sqlite"),
        })
        providers = self.memory.embedding_model.dense_model.model.model.get_providers()
        if providers != ["CPUExecutionProvider"]:
            self.close()
            raise RuntimeError(f"Expected CPU embeddings, got {providers!r}")

    def _rows(self, key: str | None = None) -> list[dict]:
        filters = {"user_id": self.namespace}
        if key is not None:
            filters["transfer_key"] = key
        rows = self.memory.get_all(filters=filters, top_k=MAX_RECORDS)["results"]
        if len(rows) >= MAX_RECORDS:
            raise RuntimeError("Study adapter capacity reached; refusing a truncated snapshot")
        return rows

    @staticmethod
    def _decode(row: dict) -> dict:
        envelope = json.loads(row["memory"])
        if set(envelope) != {"key", "value"} or not isinstance(envelope["value"], dict):
            raise ValueError("Stored memory is not a study JSON envelope")
        if row.get("metadata", {}).get("transfer_key") != envelope["key"]:
            raise ValueError("Stored key metadata does not match content")
        return {"key": envelope["key"], "value": envelope["value"], "backend_id": row["id"]}

    def put(self, key: str, value: dict) -> None:
        text = canonical(_envelope(key, value))
        matches = self._rows(key)
        if len(matches) > 1:
            raise RuntimeError("Duplicate explicit keys; adapter requires a single writer")
        if matches:
            self.memory.update(matches[0]["id"], text=text, metadata={"transfer_key": key})
        else:
            self.memory.add(text, user_id=self.namespace, metadata={"transfer_key": key}, infer=False)

    def get(self, key: str) -> dict | None:
        matches = self._rows(key)
        if len(matches) > 1:
            raise RuntimeError("Duplicate explicit keys")
        if not matches:
            return None
        return self._decode(self.memory.get(matches[0]["id"]))["value"]

    def list(self) -> list[dict]:
        rows = sorted((self._decode(row) for row in self._rows()), key=lambda row: row["key"])
        if len({row["key"] for row in rows}) != len(rows):
            raise RuntimeError("Duplicate explicit keys")
        return rows

    def delete(self, key: str) -> bool:
        matches = self._rows(key)
        for row in matches:
            self.memory.delete(row["id"])
        return bool(matches)

    def retrieve(self, question: str, limit: int = 4) -> list[dict]:
        _limit(limit)
        rows = self.memory.search(question, filters={"user_id": self.namespace}, top_k=limit,
                                  rerank=False)["results"]
        return [dict(self._decode(row), score=row.get("score")) for row in rows]

    def provenance(self) -> dict:
        import inspect
        import mem0.memory.main
        import mem0.embeddings.fastembed
        import mem0.vector_stores.qdrant
        modules = (mem0.memory.main, mem0.embeddings.fastembed, mem0.vector_stores.qdrant)
        return {"adapter": "Mem0Adapter", "class": "mem0.memory.main.Memory", "versions": _versions(),
                "explicit_write": "Memory.add(infer=False); Memory.update(text=...) for the same key",
                "retrieval": "Memory.search native dense plus BM25 fusion; threshold=0.1; rerank=False; no optional spaCy",
                "automatic_fact_extraction": False, "application_dependency_filter": False,
                "telemetry": False, "network_policy": "offline assets and local providers",
                "backend_source_files": {module.__name__: _file_receipt(Path(inspect.getfile(module))) for module in modules}}

    def close(self) -> None:
        # Memory.close closes its history DB, not Qdrant's local directory lock.
        if self.memory is not None:
            self.memory.vector_store.client.close()
            self.memory.close()
            self.memory = None


class LangGraphAdapter(_Adapter):
    """LangGraph's actual SqliteStore with a local FastEmbed semantic index."""

    def __init__(self, directory: str | Path, namespace: str = "transfer-study"):
        from fastembed import TextEmbedding
        from langgraph.store.sqlite import SqliteStore

        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.namespace = (namespace,)
        self.embedding = TextEmbedding(EMBEDDING_MODEL, cache_dir=str(CACHE_DIR),
                                       providers=["CPUExecutionProvider"], threads=1, local_files_only=True)
        self.connection = sqlite3.connect(str(self.directory / "store.sqlite"), check_same_thread=False,
                                          isolation_level=None)
        self.store = SqliteStore(self.connection, index={"dims": 384, "embed": self._embed, "fields": ["text"]})
        self.store.setup()

    def _embed(self, texts: list[str]) -> list[list[float]]:
        return [vector.tolist() for vector in self.embedding.embed(texts)]

    def put(self, key: str, value: dict) -> None:
        envelope = _envelope(key, value)
        self.store.put(self.namespace, key, {"payload": envelope["value"], "text": canonical(envelope)})

    def get(self, key: str) -> dict | None:
        row = self.store.get(self.namespace, key)
        return None if row is None else row.value["payload"]

    def list(self) -> list[dict]:
        rows = self.store.search(self.namespace, limit=MAX_RECORDS)
        if len(rows) >= MAX_RECORDS:
            raise RuntimeError("Study adapter capacity reached; refusing a truncated snapshot")
        return sorted(({"key": row.key, "value": row.value["payload"], "backend_id": row.key} for row in rows),
                      key=lambda row: row["key"])

    def delete(self, key: str) -> bool:
        existed = self.store.get(self.namespace, key) is not None
        self.store.delete(self.namespace, key)
        return existed

    def retrieve(self, question: str, limit: int = 4) -> list[dict]:
        _limit(limit)
        rows = self.store.search(self.namespace, query=question, limit=limit)
        return [{"key": row.key, "value": row.value["payload"], "score": row.score, "backend_id": row.key} for row in rows]

    def provenance(self) -> dict:
        import inspect
        import langgraph.store.sqlite.base
        return {"adapter": "LangGraphAdapter", "class": "langgraph.store.sqlite.SqliteStore", "versions": _versions(),
                "explicit_write": "SqliteStore.put; overwrite same key", "retrieval": "SqliteStore.search with dense semantic index",
                "automatic_fact_extraction": False, "application_dependency_filter": False,
                "telemetry": False, "network_policy": "offline assets and local providers",
                "backend_source_files": {"langgraph.store.sqlite.base": _file_receipt(Path(inspect.getfile(langgraph.store.sqlite.base)))}}

    def close(self) -> None:
        if self.connection is not None:
            self.connection.close()
            self.connection = None
