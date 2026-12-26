"""Supplementary real-model checks for compact export and incompatible KV rejection."""
import argparse
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import sqlite3
import tempfile

from attachable_memory import MemoryFile
from attachable_memory.host import NativeMemoryHost
from contextloft.mlx_backend import MLXBackend


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--run", required=True)
    args = parser.parse_args()
    run = Path(args.run)
    config = json.loads(Path(args.config).read_text())
    source = run / "transferred.nmem"
    compact = run / "compact.nmem"
    with MemoryFile(source) as memory:
        snapshots = {scope: memory.snapshot(scope).digest for scope in ("default", "bob")}
        memory.export(compact, include_artifacts=False)
    bytes_before_compile = compact.stat().st_size
    with MemoryFile(compact) as memory:
        identical = all(memory.snapshot(scope).digest == value for scope, value in snapshots.items())
    with sqlite3.connect(compact) as database:
        empty = database.execute("SELECT count(*) FROM artifacts").fetchone()[0] == 0
    rows = []
    incompatible_rejected = False
    with open(config["gpu_lock"], "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for index, item in enumerate(config["models"]):
            backend = MLXBackend(item["path"])
            host = NativeMemoryHost(backend)
            if index == 0:
                other_name = config["models"][1]["name"]
                other = json.loads((run / f"{other_name}-changed.json").read_text())
                key = other["rows"][0]["artifact_key"]
                with MemoryFile(source) as memory:
                    artifact = memory.get_artifact(key)
                with tempfile.TemporaryDirectory(prefix="nmem-mismatch-") as tmp:
                    path = Path(tmp) / "other-model.safetensors"
                    path.write_bytes(artifact["payload"])
                    try:
                        backend.load_state(path, artifact["metadata"]["binding"])
                    except ValueError as error:
                        incompatible_rejected = "identity" in str(error)
                        rejection = str(error)
                    else:
                        raise AssertionError("Incompatible model cache was accepted")
            with MemoryFile(compact) as memory:
                result = host.ask(memory, "What is my launch word? Reply with only the word.", max_tokens=24)
            expected = json.loads((run / f"{item['name']}-changed.json").read_text())["rows"][0]
            rows.append({"model": item["name"], "source": result.cache_source,
                         "answer": result.text, "token_parity_with_original_file": result.token_ids == expected["token_ids"]})
            backend.release_memory()
            del host, backend
            gc.collect()
    report = {"compact_facts_and_history_bytes": bytes_before_compile,
              "original_with_tensors_bytes": source.stat().st_size,
              "snapshots_identical": identical, "initially_no_artifacts": empty,
              "incompatible_model_tensor_rejected": incompatible_rejected,
              "rejection": rejection, "recompilation": rows,
              "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    (run / "portability.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
