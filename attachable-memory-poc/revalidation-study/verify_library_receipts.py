"""Offline structural/evaluator consistency checks; no third-party imports or execution."""
import argparse
import hashlib
import json
from pathlib import Path

from library_lab import ROOT, MANIFEST, canonical, load_manifest, validate_manifest
from library_worker import normalize


def verify(directory, *, require_old_valid=True):
    directory = Path(directory)
    manifest = load_manifest()
    validate_manifest(manifest)
    digest = hashlib.sha256(MANIFEST.read_bytes()).hexdigest()
    for name, expected in manifest["source_sha256"].items():
        assert hashlib.sha256((ROOT / name).read_bytes()).hexdigest() == expected, name
    protocol = json.loads((directory / "protocol.json").read_text())
    assert protocol["manifest_sha256"] == digest
    assert protocol["source_sha256"] == manifest["source_sha256"]
    environment = protocol["environment"]
    assert environment in {"old", "target"}
    totals = {"rows": 0, "correct": 0, "rejected": 0, "accepted_wrong": 0,
              "accepted_wrong_with_warnings": 0}
    for library in manifest["environments"]:
        receipt = json.loads((directory / (library + ".json")).read_text())
        specification = manifest["environments"][library][environment]
        assert receipt["package_versions"] == specification["packages"]
        assert receipt["python"] == specification["python"]
        assert receipt["manifest_sha256"] == digest
        assert receipt["network_attempts"] == [] and receipt["model_calls"] == 0
        assert receipt["mlx_imported"] is False
        assert receipt["worker_stderr"] == ""
        procedures = {p["id"]: p for p in manifest["procedures"] if p["library"] == library}
        expected = {(p["id"], variant, split, i) for p in procedures.values()
                    for variant in ("source", "repair_source")
                    for split, inputs in p["inputs"].items() for i in range(len(inputs))}
        actual = set()
        for row in receipt["rows"]:
            key = (row["procedure_id"], row["variant"], row["split"], row["index"])
            assert key in expected and key not in actual, key
            actual.add(key)
            procedure = procedures[row["procedure_id"]]
            assert row["environment"] == environment and row["library"] == library
            assert row["input"] == procedure["inputs"][row["split"]][row["index"]]
            observation, evaluation = row["observation"], row["evaluation"]
            assert observation["package_versions"] == specification["packages"]
            assert not ({"correct", "oracle", "private", "change_class"} & observation.keys())
            assert ("signatures" in observation) == (environment == "old")
            assert isinstance(observation["callable_trace"], list)
            assert "saved_procedure.solve" in observation["callable_trace"] or not observation["accepted"]
            assert row["seconds"] >= 0
            # Recompute only the independently authored standard-library oracle;
            # never rerun the saved procedure or target library in offline CI.
            scope = {"__name__": "receipt_oracle"}
            exec(compile(procedure["oracle_source"], "<frozen-oracle>", "exec"), scope)
            oracle = normalize(scope["solve"](json.loads(json.dumps(row["input"]))))
            assert evaluation["oracle_error"] is None
            assert canonical(evaluation["oracle"]) == canonical(oracle)
            correct = observation["accepted"] and canonical(observation["result"]) == canonical(oracle)
            assert evaluation["correct"] is correct
            assert observation["accepted"] == (observation["error"] is None)
            if environment == "old" and require_old_valid:
                assert correct, key
            totals["rows"] += 1
            totals["correct"] += correct
            totals["rejected"] += not observation["accepted"]
            totals["accepted_wrong"] += observation["accepted"] and not correct
            totals["accepted_wrong_with_warnings"] += observation["accepted"] and not correct and bool(observation["warnings"])
        assert actual == expected
    assert totals["rows"] == 480
    return {"environment": environment, "manifest_sha256": digest, **totals}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.directory), sort_keys=True))
