"""Fixed synthetic attach/restart/update experiment on existing local models.

Run from the project root with src and ContextLoft on PYTHONPATH. Each worker
is a new Python process and loads a real model. No model downloads or training.
"""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from attachable_memory import MemoryFile

FACTS = {"launch_word": "cobalt", "base_city": "Porto",
         "delivery_day": "Thursday", "project_name": "Juniper"}
QUESTIONS = {
    "launch_word": "What is my launch word? Reply with only the word.",
    "base_city": "What is my base city? Reply with only the city.",
    "delivery_day": "What is my delivery day? Reply with only the day.",
    "project_name": "What is my project name? Reply with only the name.",
}


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2) + "\n")


def correct(text, expected):
    return text.strip().strip('"\'').rstrip(".").casefold() == expected.casefold()


def worker(args):
    protocol = read(args.protocol)
    root = Path(__file__).resolve().parents[1]
    def check_sources():
        for relative, expected in protocol["source_hashes"].items():
            actual = hashlib.sha256((root / relative).read_bytes()).hexdigest()
            if actual != expected:
                raise RuntimeError(f"Source changed during frozen run: {relative}")
    check_sources()
    from contextloft.mlx_backend import MLXBackend
    from attachable_memory.host import NativeMemoryHost
    started = time.perf_counter()
    backend = MLXBackend(args.model)
    host = NativeMemoryHost(backend)
    loaded = time.perf_counter()
    rows = []
    with MemoryFile(args.memory) as memory:
        if args.stage == "baseline":
            for key, question in QUESTIONS.items():
                for mode in ("unattached", "disk", "fresh", "hot", "hot"):
                    result = host.ask(None if mode == "unattached" else memory,
                                      question, mode="fresh" if mode == "unattached" else mode,
                                      max_tokens=24)
                    row = {"case": key, "mode": mode, "expected": FACTS[key],
                           "exact_correct": correct(result.text, FACTS[key]), **result.to_dict()}
                    rows.append(row)
                    print(json.dumps({"stage": args.stage, "case": key, "mode": mode,
                                      "source": result.cache_source, "text": result.text}), flush=True)
        elif args.stage == "restart":
            for key, question in QUESTIONS.items():
                result = host.ask(memory, question, max_tokens=24)
                rows.append({"case": key, "mode": "restart", "expected": FACTS[key],
                             "exact_correct": correct(result.text, FACTS[key]), **result.to_dict()})
                print(json.dumps({"stage": args.stage, "case": key, "source": result.cache_source,
                                  "text": result.text}), flush=True)
        else:
            cases = [
                ("updated", QUESTIONS["launch_word"], "amber", "default", None),
                ("hypothetical", QUESTIONS["launch_word"], "violet", "default", {"launch_word": "violet"}),
                ("after_hypothetical", QUESTIONS["launch_word"], "amber", "default", None),
                ("deleted", QUESTIONS["base_city"], "UNKNOWN", "default", None),
                ("other_scope", QUESTIONS["launch_word"], "brass", "bob", None),
            ]
            before = memory.snapshot().digest
            for name, question, expected, scope, overrides in cases:
                result = host.ask(memory, question, scope=scope, overrides=overrides, max_tokens=24)
                rows.append({"case": name, "mode": "changed", "expected": expected,
                             "exact_correct": correct(result.text, expected), **result.to_dict()})
                print(json.dumps({"stage": args.stage, "case": name, "source": result.cache_source,
                                  "text": result.text}), flush=True)
            assert memory.snapshot().digest == before, "Inference/override modified saved facts"
    check_sources()
    write(args.result, {"stage": args.stage, "pid": os.getpid(), "model": args.model,
                        "model_identity": host.model_identity, "startup_seconds": loaded - started,
                        "architecture": backend.identity["model_class"],
                        "versions": backend.identity["versions"], "rows": rows})


def orchestrate(args):
    config = read(args.config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = {}
    for path in sorted(Path(__file__).resolve().parents[1].rglob("*.py")):
        if "runs" not in path.parts and "tests" not in path.parts:
            sources[str(path.relative_to(Path(__file__).resolve().parents[1]))] = hashlib.sha256(path.read_bytes()).hexdigest()
    write(output / "protocol.json", {"facts": FACTS, "questions": QUESTIONS, "max_new_tokens": 24,
          "models": config["models"], "source_hashes": sources,
          "scope": "Small fixed synthetic functional test, not a general-memory benchmark",
          "timing_scope": "Warm loaded model; snapshot/render/read or build plus GPU generation. Excludes final text decode/JSON encoding and model startup.",
          "controls": ["unattached", "identical-context fresh", "disk", "native hot RAM", "separate-process restart"]})
    original = output / "portable.nmem"
    copied = output / "transferred.nmem"
    with MemoryFile(original) as memory:
        for key, value in FACTS.items():
            memory.put(key, value, source="synthetic-functional-fixture")
        memory.put("launch_word", "brass", source="synthetic-other-scope", scope="bob")
    jobs = {}

    def run_model(item, stage, memory_path):
        dest = output / f"{item['name']}-{stage}.json"
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", "--model", item["path"],
                   "--stage", stage, "--memory", str(memory_path), "--result", str(dest),
                   "--protocol", str(output / "protocol.json")]
        subprocess.run(command, check=True)
        jobs[(item["name"], stage)] = read(dest)

    with open(config["gpu_lock"], "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for item in config["models"]:
            run_model(item, "baseline", original)
        with MemoryFile(original) as memory:
            memory.export(copied)
            revision_before = memory.revision
        for item in config["models"]:
            run_model(item, "restart", copied)
        with MemoryFile(copied) as memory:
            memory.put("launch_word", "amber", source="synthetic-user-correction")
            memory.delete("base_city")
            revision_after = memory.revision
            all_old_artifacts_invalidated = all(
                memory.get_artifact(row["artifact_key"]) is None
                for item in config["models"]
                for row in jobs[(item["name"], "baseline")]["rows"] if row["artifact_key"])
        for item in config["models"]:
            run_model(item, "changed", copied)
    summary = {"models": [], "revision_before": revision_before, "revision_after": revision_after,
               "old_artifacts_invalidated": all_old_artifacts_invalidated,
               "single_file_copy_bytes": copied.stat().st_size,
               "original_file": str(original), "updated_file": str(copied)}
    for item in config["models"]:
        base = jobs[(item["name"], "baseline")]
        restart = jobs[(item["name"], "restart")]
        changed = jobs[(item["name"], "changed")]
        disk = [r for r in base["rows"] if r["mode"] == "disk"]
        fresh = [r for r in base["rows"] if r["mode"] == "fresh"]
        # One actual warm RAM hit per question, matching the other means' mix.
        hot = [[r for r in base["rows"] if r["case"] == key and r["mode"] == "hot"][-1]
               for key in QUESTIONS]
        summary["models"].append({
            "name": item["name"], "architecture": base["architecture"],
            "base_process": base["pid"], "restart_process": restart["pid"],
            "different_process": base["pid"] != restart["pid"],
            "attached_correct": sum(r["exact_correct"] for r in disk), "attached_cases": len(disk),
            "unattached_correct": sum(r["exact_correct"] for r in base["rows"] if r["mode"] == "unattached"),
            "disk_fresh_token_parity": all(a["token_ids"] == b["token_ids"] for a, b in zip(disk, fresh)),
            "hot_fresh_token_parity": all(a["token_ids"] == b["token_ids"]
                         for a in fresh for b in base["rows"] if b["mode"] == "hot" and a["case"] == b["case"]),
            "restart_token_parity": all(a["token_ids"] == b["token_ids"] for a, b in zip(disk, restart["rows"])),
            "all_restarts_loaded_tensors": all(r["cache_source"] == "disk" for r in restart["rows"]),
            "changed_correct": sum(r["exact_correct"] for r in changed["rows"]),
            "changed_cases": len(changed["rows"]),
            "changed_details": [{"case": r["case"], "expected": r["expected"], "answer": r["text"],
                                 "correct": r["exact_correct"], "source": r["cache_source"]} for r in changed["rows"]],
            "mean_fresh_request_ms": 1000 * sum(r["timings"]["request_seconds"] for r in fresh) / len(fresh),
            "mean_disk_restart_request_ms": 1000 * sum(r["timings"]["request_seconds"] for r in restart["rows"]) / len(restart["rows"]),
            "mean_hot_request_ms": 1000 * sum(r["timings"]["request_seconds"] for r in hot) / len(hot),
        })
    summary["models_have_distinct_artifact_keys"] = len({r["artifact_key"] for item in config["models"]
                        for r in jobs[(item["name"], "baseline")]["rows"] if r["mode"] == "disk"}) == len(config["models"])
    write(output / "summary.json", summary)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--output")
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model")
    parser.add_argument("--memory")
    parser.add_argument("--result")
    parser.add_argument("--protocol")
    parser.add_argument("--stage", choices=["baseline", "restart", "changed"])
    args = parser.parse_args()
    worker(args) if args.worker else orchestrate(args)
