"""Freeze the independent length probe before launching any GPU worker."""
from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
import shutil
import subprocess
import sys

from decision_memory_benchmark.run import digest, verify_model, write_json

ROOT = Path(__file__).resolve().parents[1]


def sources():
    paths = [p for folder in ("decision_memory", "decision_memory_benchmark", "decision_memory_scaling", "storage_bridge")
             for p in (ROOT / folder).glob("*.py")]
    paths += [p for p in (ROOT / "decision_models/reference").glob("*") if p.is_file()]
    return {str(p.relative_to(ROOT)): digest(p) for p in sorted(paths)}


def guard(root):
    root = Path(root)
    protocol = json.loads((root / "protocol.json").read_text())
    if sources() != protocol["source_sha256"]:
        raise RuntimeError("Sources changed after length-probe freeze")
    manifest = json.loads((root / "measured_source/manifest.json").read_text())
    if manifest != protocol["source_sha256"]:
        raise RuntimeError("Source manifest differs")
    for relative, expected in manifest.items():
        if Path(relative).is_absolute() or ".." in Path(relative).parts:
            raise ValueError("Unsafe archive path")
        if digest(root / "measured_source" / (relative + ".source")) != expected:
            raise RuntimeError("Archived source changed")
    for name, expected in protocol["frozen_files"].items():
        if name not in ("dataset.json", "oracle.json", "model_record.json") or digest(root / name) != expected:
            raise RuntimeError("Frozen input changed")
    return protocol


def freeze(root, record_path):
    from transformers import AutoTokenizer
    from .fixtures import build_dataset
    from .protocol import accuracy_plan, timing_plan, CONDITIONS
    record = json.loads(Path(record_path).read_text())
    verify_model(record)
    tok = AutoTokenizer.from_pretrained(record["local_path"], local_files_only=True, trust_remote_code=False)
    dataset, oracle = build_dataset(tok)
    root.mkdir(parents=True)
    write_json(root / "dataset.json", dataset)
    write_json(root / "oracle.json", oracle)
    shutil.copy2(record_path, root / "model_record.json")
    manifest = sources()
    for relative in manifest:
        target = root / "measured_source" / (relative + ".source")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / relative, target)
    write_json(root / "measured_source/manifest.json", manifest)
    write_json(root / "protocol.json", {
        "schema": "decision-length-protocol-v1", "source_sha256": manifest,
        "frozen_files": {name: digest(root / name) for name in ("dataset.json", "oracle.json", "model_record.json")},
        "accuracy_plan": accuracy_plan(dataset), "timing_plan": timing_plan(dataset),
        "conditions": list(CONDITIONS), "accuracy_calls": 36, "replay_calls": 12, "timing_calls": 108,
        "targets": [350, 2048, 8192], "prefix_token_tolerance": 32,
        "disk_budget_per_store": 2 * 1024**3,
        "scope": "Prespecified stress probe: four identical semantic questions at three distractor lengths; separate from manufacturing evaluation, not twelve independent facts.",
        "timing_scope": "Three balanced repetitions, all cases, warm filesystem, resident model. Synchronized public API time includes verification, restore when applicable, forward and cleanup. Excludes packing, hashing, oracle scoring and caller cleanup. Fresh controls reuse prefix token IDs.",
        "probability_scope": "Restricted label softmax; empirical accuracy and proper scores are descriptive, not calibrated confidence. Full vocabulary parity compares identical prefill schedules, not full one-forward numerical equivalence.",
        "allocation_scope": "MLX active allocation peak, including model weights; not OS RAM. Compiled KV is loaded live on each disk query.",
        "position_scope": "Direct fact near front, two-hop chain near middle, three-hop chain late; extra records are unrelated inventory distractors, not adversarial near-duplicate routing rules.",
        "failure_policy": "Save partial evidence and fail on replay parity, identity or integrity errors. No silent truncation or lower precision fallback.",
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--record", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--freeze-only", action="store_true")
    group.add_argument("--execute-frozen", action="store_true")
    parser.add_argument("--stage", choices=("prepare", "evaluate", "timing", "report"))
    args = parser.parse_args()
    root = args.output.resolve()
    with (ROOT / ".gpu-suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.execute_frozen:
            guard(root)
        else:
            if root.exists() or args.record is None or args.stage:
                parser.error("New run requires --record and a fresh output; --stage requires --execute-frozen")
            freeze(root, args.record.resolve(strict=True))
        if args.freeze_only:
            print(json.dumps({"frozen": True, "root": str(root)})); return
        for stage in ([args.stage] if args.stage else ("prepare", "evaluate", "timing", "report")):
            guard(root)
            module = "decision_memory_scaling.report" if stage == "report" else "decision_memory_scaling.worker"
            command = [sys.executable, "-m", module, "--root", str(root)]
            if stage != "report":
                command += ["--mode", stage]
            subprocess.run(command, cwd=ROOT, check=True)
            guard(root)


if __name__ == "__main__":
    main()
