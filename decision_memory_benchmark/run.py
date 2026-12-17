"""Freeze first, then run compilation, reopened evaluation and timing processes."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def digest(path):
    hasher = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024**2), b""):
            hasher.update(block)
    return hasher.hexdigest()


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def sources():
    paths = [p for folder in ("decision_memory", "decision_memory_benchmark", "storage_bridge")
             for p in (ROOT / folder).glob("*.py")]
    paths += list((ROOT / "tests").glob("test_decision_memory*.py"))
    paths += [p for p in (ROOT / "decision_models/reference").glob("*") if p.is_file()]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def guard(root):
    protocol = json.loads((root / "protocol.json").read_text())
    if sources() != protocol["source_sha256"]:
        raise RuntimeError("Sources changed after freeze")
    for name, expected in protocol["frozen_files"].items():
        if digest(root / name) != expected:
            raise RuntimeError(f"Frozen metadata changed: {name}")
    manifest = json.loads((root / "measured_source/manifest.json").read_text())
    if manifest != protocol["source_sha256"]:
        raise RuntimeError("Source manifest changed")
    for relative, expected in manifest.items():
        if digest(root / "measured_source" / (relative + ".source")) != expected:
            raise RuntimeError("Source archive changed")
    return protocol


def verify_model(record):
    from decision_memory_benchmark.protocol import MODEL, REVISION
    if record["model"] != MODEL or record["revision"] != REVISION:
        raise ValueError("Use the pinned official Tacit checkpoint")
    local = Path(record["local_path"])
    for item in record["files"]:
        path = local / item["name"]
        if path.stat().st_size != item["bytes"] or digest(path) != item["sha256"]:
            raise RuntimeError(f"Model data changed: {item['name']}")


def freeze(root, record_path):
    from decision_memory_benchmark.fixtures import build_dataset
    from decision_memory_benchmark.protocol import accuracy_plan, timing_plan, CONDITIONS, WARMUP_QUESTION
    record = json.loads(record_path.read_text())
    verify_model(record)
    root.mkdir(parents=True)
    dataset, oracle = build_dataset()
    write_json(root / "dataset.json", dataset)
    write_json(root / "oracle.json", oracle)
    shutil.copy2(record_path, root / "model_record.json")
    hashes = sources()
    for relative in hashes:
        target = root / "measured_source" / (relative + ".source")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    write_json(root / "measured_source/manifest.json", hashes)
    protocol = {"schema": "decision-memory-protocol-v1", "source_sha256": hashes,
                "frozen_files": {name: digest(root / name) for name in
                                 ("dataset.json", "oracle.json", "model_record.json")},
                "accuracy_plan": accuracy_plan(dataset), "timing_plan": timing_plan(dataset),
                "conditions": list(CONDITIONS), "warmup_question": WARMUP_QUESTION,
                "cases": 48, "rotations": 4, "accuracy_calls": 768,
                "parity": "48 additional fresh replay calls, main order only; compare full float32 vocabulary log-probabilities with disk restore. Full one-forward context is separately measured; numerical equality is not assumed.",
                "inference_inputs": "Workers read dataset.json only; oracle.json is scoring-only. Source guards hash oracle bytes without parsing labels.",
                "timing": "Three balanced Latin rotations per case; alternate forward/reverse starting order. All 48 main-order cases, no log-probability capture. Equal excluded warmups per condition and memory version.",
                "timing_scope": "Public API plus completion synchronization; includes verification, native inference, API cleanup, and disk restore where applicable. Excludes caller reset/cleanup, packing, hashes, source guards and scoring. Fresh full and no-memory use previously tokenized prompt prefixes, avoiding repeated full-text tokenization; no-memory uses a fresh full forward, never empty-state KV restore.",
                "allocation_scope": "MLX active/peak allocations after per-call reset, including model weights; not OS RAM or cold SSD I/O.",
                "compile_scope": "One-time native prefix compilation and save, separately timed; no compilation cost hidden inside query speedup.",
                "probability_scope": "Restricted four-label softmax; empirical NLL, unhalved multiclass Brier and descriptive 10 fixed-bin ECE. No calibration guarantee.",
                "counterfactual_scope": "Question deliberately executed in another valid tenant session. Production wrong-tenant constructor separately must reject; no security bypass.",
                "warm_storage": "No filesystem cache flushing; repeated payload reads may be served by OS cache."}
    write_json(root / "protocol.json", protocol)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", type=Path)
    choice = parser.add_mutually_exclusive_group()
    choice.add_argument("--freeze-only", action="store_true")
    choice.add_argument("--execute-frozen", action="store_true")
    parser.add_argument("--stage", choices=("prepare", "evaluate", "timing", "report"),
                        help="Resume a frozen run at a single explicit stage; never overwrites completed output")
    args = parser.parse_args()
    root = args.output.resolve()
    with (ROOT / ".gpu-suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.execute_frozen:
            guard(root)
        else:
            if root.exists() or args.record is None or args.stage:
                parser.error("New run requires --record and a fresh output path; stages require --execute-frozen")
            freeze(root, args.record.resolve(strict=True))
        if args.freeze_only:
            print(json.dumps({"stage": "frozen", "root": str(root)})); return
        for stage in ([args.stage] if args.stage else ("prepare", "evaluate", "timing", "report")):
            guard(root)
            module = "decision_memory_benchmark.report" if stage == "report" else "decision_memory_benchmark.worker"
            command = [sys.executable, "-m", module, "--root", str(root)]
            if stage != "report":
                command += ["--mode", stage]
            subprocess.run(command, cwd=ROOT, check=True)
            guard(root)


if __name__ == "__main__":
    main()
