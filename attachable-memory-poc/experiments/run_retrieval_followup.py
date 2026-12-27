"""Explicit post-observation replication of the frozen retrieval task.

The initial Tacit run exposed answer/citation format failures. This follow-up
uses the already-local Qwen3-14B without changing questions, prompts, scoring,
retrieval or cache implementation. It is exploratory follow-up, not held-out
confirmation or an independently preregistered benchmark.
"""
import argparse
import fcntl
import json
import os
from pathlib import Path
import time

from run_exploration import ROOT, append, check_sources, read, retrieval, sha, write


def run(args):
    original = Path(args.original)
    protocol = read(original / "protocol.json")
    check_sources(protocol)
    config = read(args.config)
    model = next(item for item in config["models"] if item["name"] == args.model)
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=False)
    write(output / "protocol.json", {
        "date": "2026-12-27", "design": "post-observation fixed-task model replication",
        "reason": "Tacit-4B produced answer/citation-format errors; test same task with Qwen3-14B.",
        "model": {"name": model["name"], "ref": model.get("ref", model["name"])},
        "original_protocol_sha256": sha(original / "protocol.json"),
        "source_hashes": protocol["source_hashes"],
        "followup_runner_sha256": sha(__file__),
        "unchanged": ["documents", "questions", "instructions", "scoring", "retrieval", "cache policies", "method order"],
        "measurement": protocol["measurement"], "limits": protocol["limits"],
    })
    append(output / "status.jsonl", {"status": "started", "pid": os.getpid()})
    try:
        with open(config["gpu_lock"], "a+") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            from contextloft.mlx_backend import MLXBackend
            from attachable_memory.host import NativeMemoryHost
            started = time.perf_counter()
            backend = MLXBackend(model["path"])
            startup = time.perf_counter()-started
            result = {"model": model["name"], "pid": os.getpid(), "startup_seconds": startup,
                      "model_identity": NativeMemoryHost(backend).model_identity,
                      "architecture": backend.identity["model_class"], "versions": backend.identity["versions"],
                      "retrieval": retrieval(backend, output)}
            check_sources(protocol)
            write(output / "results.json", result)
    except BaseException as error:
        append(output / "status.jsonl", {"status": "failed", "error_type": type(error).__name__})
        raise
    append(output / "status.jsonl", {"status": "completed", "pid": os.getpid()})


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--original", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--model", default="qwen3-14b")
    run(parser.parse_args())
