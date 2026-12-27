"""Freeze a bounded NumPy upgrade protocol, then run each isolated version once."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Output directory must be new")
    here = Path(__file__).resolve().parent
    versions = [("numpy126", "1.26.4"), ("numpy200", "2.0.2")]
    for directory, _ in versions:
        if not (here / directory / ".venv/bin/python").is_file():
            raise RuntimeError("Create both pinned environments before running")
    cases = [
        {"id": "B01", "split": "build", "a": 12, "b": 7, "category": "small positive"},
        {"id": "B02", "split": "build", "a": -20, "b": 5, "category": "small mixed sign"},
        {"id": "H01", "split": "heldout", "a": 31, "b": 42, "category": "safe positive"},
        {"id": "H02", "split": "heldout", "a": -61, "b": 13, "category": "safe mixed sign"},
        {"id": "H03", "split": "heldout", "a": 126, "b": 1, "category": "int8 upper boundary"},
        {"id": "H04", "split": "heldout", "a": 110, "b": 30, "category": "sum exceeds int8 maximum"},
        {"id": "H05", "split": "heldout", "a": -110, "b": -30, "category": "sum below int8 minimum"},
        {"id": "H06", "split": "heldout", "a": 6, "b": 130, "category": "Python operand exceeds int8 maximum"},
    ]
    operations = {
        "saved_mixed_scalar": {"expression": "np.int8(a) + b", "role": "unchanged saved procedure", "objective": "mathematical integer sum"},
        "explicit_widening_repair": {"expression": "np.int64(a) + np.int64(b)", "role": "predeclared authored repair", "objective": "mathematical integer sum"},
        "control_int64_array_sum": {"expression": "np.sum(np.array([a, b], dtype=np.int64), dtype=np.int64)", "role": "unchanged explicit-width control", "objective": "mathematical integer sum"},
        "control_int8_identity": {"expression": "np.int8(a) + np.int8(0)", "role": "unchanged same-dtype control", "objective": "return a unchanged"},
    }
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "Post-observation mechanistic pilot after the synthetic transfer study was designed; not additional LLM results or an independent .nmem quality baseline.",
        "selection": "One documented NumPy migration mechanism selected in advance. Cases, controls and repair frozen before arithmetic execution; no heldout-driven variant search.",
        "hypothesis": "NumPy 2 mixed NumPy-int8/Python-int arithmetic may preserve int8 precision and overflow or reject out-of-range Python scalars; explicit int64 widening should preserve these bounded sums.",
        "scope": "One real dependency upgrade, two safe build inputs and six separate fixed heldout inputs; directed semantic test, not a statistical or LLM benchmark.",
        "oracle": "Python arbitrary-precision int(a)+int(b); identity control uses a. No NumPy result supplies expected correctness.",
        "domain": "All a fit int8; all operands and sums fit int64. The repair is not a promise for arbitrary unbounded integers.",
        "versions": [version for _, version in versions], "python": "3.12.14",
        "warnings": "Capture all warnings without treating them as exceptions; retain their text. Do not label warned overflow silent.",
        "promotion_settings": "Remove NPY_PROMOTION_STATE from each worker environment, leave package defaults unchanged, record _get_promotion_state and geterr.",
        "source_sha256": {name: sha(here / name) for name in ["run.py", "worker.py", "numpy126/requirements.txt", "numpy200/requirements.txt"]},
        "cases": cases, "operations": operations, "operation_order": list(operations), "model_calls": 0,
        "official_sources": [
            {"url": "https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html#changes-to-numpy-data-type-promotion", "relevance": "NumPy 2 scalar precision changes can cause integer overflow/errors; explicit casts are an advised migration."},
            {"url": "https://numpy.org/neps/nep-0050-scalar-promotion.html", "relevance": "NEP50 weak Python scalars and old/new behavior examples; some operations remain unchanged."}],
        "commands": {"setup": ["uv venv --python 3.12.14 " + directory + "/.venv && uv pip install --python " + directory + "/.venv/bin/python -r " + directory + "/requirements.txt" for directory, _ in versions],
                     "run": "python3.12 run.py --output evidence",
                     "workers": [directory + "/.venv/bin/python worker.py --protocol <output>/protocol.json --expected-version " + version + " --output <output>/numpy-" + version + ".json" for directory, version in versions]}}
    args.output.mkdir(parents=True)
    protocol_path = args.output / "protocol.json"
    protocol_path.write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    protocol_sha = sha(protocol_path)
    environment = dict(os.environ)
    environment.pop("NPY_PROMOTION_STATE", None)
    environment["PYTHONDONTWRITEBYTECODE"] = "1"
    receipts = []
    for directory, version in versions:
        destination = args.output / ("numpy-" + version + ".json")
        subprocess.run([str(here / directory / ".venv/bin/python"), str(here / "worker.py"),
                        "--protocol", str(protocol_path), "--expected-version", version,
                        "--output", str(destination)], check=True, env=environment)
        result = json.loads(destination.read_text())
        if result["protocol_sha256"] != protocol_sha:
            raise RuntimeError("Raw receipt does not match frozen protocol")
        receipts.append({"file": destination.name, "sha256": sha(destination),
                         "numpy_version": version, "summary": result["summary"]})
    summary = {"completed": True, "protocol_sha256": protocol_sha, "raw_receipts": receipts,
               "source_hashes_unchanged": all(sha(here / name) == value for name, value in protocol["source_sha256"].items()),
               "scope": protocol["classification"], "total_operation_rows": 64, "model_calls": 0}
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
