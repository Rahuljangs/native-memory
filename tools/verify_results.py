"""Recompute published metrics from the included case data without running an LLM."""

import csv
import math
from pathlib import Path
from statistics import fmean

RESULTS = Path(__file__).resolve().parents[1] / "results"


def check(actual, expected, label):
    if actual != expected:
        raise ValueError(f"{label}: expected {expected}, got {actual}")


def load(name, count, methods):
    with (RESULTS / name).open(encoding="utf-8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    check(len(rows), count, name)
    check(len({row["case_id"] for row in rows if row["case_id"]}), count, "Unique IDs")
    for row in rows:
        for field in ("expected", *methods):
            if row[field] not in {"0", "1", "2", "3"}:
                raise ValueError(f"Invalid option in {row['case_id']}, column {field}")
    return rows


def score(rows, method):
    return sum(row[method] == row["expected"] for row in rows)


def warm_ms(rows, method):
    seconds = [float(row[f"{method}_s{i}"]) for row in rows for i in range(1, 4)]
    if not all(math.isfinite(t) and t > 0 for t in seconds):
        raise ValueError(f"Invalid duration for {method}")
    return round(fmean(seconds) * 1000, 1)


def main():
    print("Tacit-4B | recorded synthetic cases | no model execution\n")
    methods = ("fresh_full", "disk_correct")
    rows = load("manufacturing.csv", 48, methods)
    print("Manufacturing policies | 3 warm calls per case and method")
    for method, name, target in zip(methods, ("Full context", "Restored KV"), (621.1, 219.3)):
        correct, ms = score(rows, method), warm_ms(rows, method)
        check((correct, ms), (42, target), name)
        print(f"  {name:20} {correct}/48 correct    {ms:.1f} ms mean")

    rows = load("multidomain.csv", 96, ("baseline", "optimized", "fresh_optimized"))
    changes = [r for r in rows if "counterfactual" in r["category"]]
    defaults = [r for r in rows if "counterfactual" not in r["category"]]
    print("\nSix domains | original reader -> compiled pipeline")
    for name, subset, expected in [
        ("All held-out cases", rows, (96, 40, 62)),
        ("Default state", defaults, (60, 27, 55)),
        ("Counterfactual", changes, (36, 13, 7)),
    ]:
        n, before, after = len(subset), score(subset, "baseline"), score(subset, "optimized")
        check((n, before, after), expected, name)
        print(f"  {name:20} {before}/{n} -> {after}/{n} correct")
    fresh = score(rows, "fresh_optimized")
    check(fresh, 62, "Fresh compiled control")
    print(f"  Fresh context with the same compiled facts: {fresh}/96 correct.")
    print("\nAll reported metrics match the recorded cases.")


if __name__ == "__main__":
    main()
