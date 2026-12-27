"""Verify retained pilot integrity and arithmetic scoring; no NumPy import."""
import argparse
import hashlib
import json
from pathlib import Path


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--directory", type=Path, required=True)
    args = parser.parse_args()
    directory = args.directory
    here = Path(__file__).resolve().parent
    protocol = json.loads((directory / "protocol.json").read_text())
    summary = json.loads((directory / "summary.json").read_text())
    expected_protocol_sha = sha(directory / "protocol.json")
    assert summary["completed"] and summary["source_hashes_unchanged"]
    assert summary["protocol_sha256"] == expected_protocol_sha
    assert all(sha(here / name) == expected for name, expected in protocol["source_sha256"].items())
    cases = {case["id"]: case for case in protocol["cases"]}
    assert len(cases) == len(protocol["cases"]) == 8
    build = {(c["a"], c["b"]) for c in cases.values() if c["split"] == "build"}
    heldout = {(c["a"], c["b"]) for c in cases.values() if c["split"] == "heldout"}
    assert len(build) == 2 and len(heldout) == 6 and build.isdisjoint(heldout)
    expected_keys = {(case, operation) for case in cases for operation in protocol["operation_order"]}
    versions = []
    total = 0
    for entry in summary["raw_receipts"]:
        path = directory / entry["file"]
        assert sha(path) == entry["sha256"]
        raw = json.loads(path.read_text())
        assert raw["numpy_version"] == entry["numpy_version"]
        assert raw["protocol_sha256"] == expected_protocol_sha
        assert raw["source_sha256"] == protocol["source_sha256"]
        assert raw["python_version"] == protocol["python"]
        assert raw["source_and_protocol_unchanged"]
        assert raw["network_attempts"] == [] and raw["model_calls"] == 0 and not raw["mlx_imported"]
        assert raw["promotion_environment_override"] is None
        assert {(row["id"], row["operation"]) for row in raw["rows"]} == expected_keys
        assert len(raw["rows"]) == len(expected_keys)
        recounted = {split: {operation: {"cases": 0, "correct": 0, "errors": 0, "warning_rows": 0}
                    for operation in protocol["operation_order"]} for split in ("build", "heldout")}
        for row in raw["rows"]:
            case = cases[row["id"]]
            assert all(row[name] == value for name, value in case.items())
            expected = case["a"] if row["operation"] == "control_int8_identity" else sum((case["a"], case["b"]))
            assert row["oracle"] == expected
            observed_correct = row["error"] is None and row["result"] is not None and row["result"]["value"] == expected
            assert row["correct"] == observed_correct
            counts = recounted[row["split"]][row["operation"]]
            counts["cases"] += 1
            counts["correct"] += int(observed_correct)
            counts["errors"] += int(row["error"] is not None)
            counts["warning_rows"] += int(bool(row["warnings"]))
        assert recounted == raw["summary"] == entry["summary"]
        versions.append(raw["numpy_version"])
        total += len(raw["rows"])
    assert versions == protocol["versions"]
    assert total == summary["total_operation_rows"] == 64
    result = {"passed": True, "verified_rows": total, "distinct_inputs": len(cases),
              "build_inputs": len(build), "heldout_inputs": len(heldout), "numpy_versions": versions,
              "checks": ["frozen source/protocol and raw receipt hashes", "disjoint build and heldout pairs",
                         "complete version-case-operation coverage", "independent Python integer scoring",
                         "summary arithmetic", "no network attempts or MLX/model calls"],
              "verifier_source_sha256": sha(__file__)}
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
