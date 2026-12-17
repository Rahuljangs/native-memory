"""Export the public case-level data from a local copy of the original runs.

Use --manufacturing and --challenge to select runs and --output for new CSVs.
Only synthetic IDs, categories, option indices and API times are exported.
"""

import argparse
import csv
import json
from pathlib import Path


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def export(path, rows):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def primary(path):
    return [row for row in read(path)["rows"] if row["rotation"] == 0]


def manufacturing(path, output):
    labels = read(path / "oracle.json")["cases"]
    timed = read(path / "timing.json")["rows"]
    repetitions = {(r["case_id"], r["repetition"]): r["answers"] for r in timed}
    if len(repetitions) != len(timed) or len(repetitions) != 3 * len(labels):
        raise ValueError("Missing or duplicate timing rows")
    rows = []
    for row in primary(path / "evaluate.json"):
        case_id = row["case_id"]
        item = {"case_id": case_id, "expected": labels[case_id]["expected_index"]}
        for method in ("fresh_full", "disk_correct"):
            item[method] = row["answers"][method]["answer"]["index"]
            for i in range(3):
                call = repetitions[case_id, i][method]
                if not call["matches_evaluation"] or call["answer"]["index"] != item[method]:
                    raise ValueError(f"Timed output mismatch in {case_id}")
                item[f"{method}_s{i + 1}"] = call["seconds_api"]
        rows.append(item)
    export(output / "manufacturing.csv", rows)


def challenge(path, output):
    labels = read(path / "holdout_oracle.json")["cases"]
    cases = {c["id"]: c for c in read(path / "holdout_inputs.json")["cases"]}
    rows = []
    for row in primary(path / "holdout_evaluate.json"):
        case_id = row["case_id"]
        case = cases[case_id]
        item = {"case_id": case_id, "category": case["category"],
                "expected": labels[case_id]["expected_index"]}
        for method in ("baseline", "optimized", "fresh_optimized"):
            # Compiled runs present options in sorted order. Map each answer
            # back to the original question before comparing option indices.
            answer = row["answers"][method]["answer"]["answer"]
            item[method] = case["options"].index(answer)
        rows.append(item)
    export(output / "multidomain.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manufacturing", type=Path, required=True)
    parser.add_argument("--challenge", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True, help="New directory for the two CSVs")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a new directory to preserve existing results")
    args.output.mkdir(parents=True)
    manufacturing(args.manufacturing, args.output)
    challenge(args.challenge, args.output)
