#!/usr/bin/env python3
"""Independently verify frozen revalidation receipts; stdlib only, no inference.

Recomputes task oracles, probe rankings, stopping, receipt hashes, fold choices
and metric numerators. Does not import the policy/runner or execute libraries.
"""
from __future__ import annotations

import argparse
import ast
from copy import deepcopy
import hashlib
import json
import math
from pathlib import Path
import random
import sys


BUDGETS = (1, 2, 4, 6)
LIBRARIES = ("numpy", "pandas", "pydantic")
POLICIES = ("raw", "retire", "full", "selective", "random_matched", "random_tuned")
METRICS = ("reuse", "correct_reuse", "unsafe_reuse", "accepted_wrong", "appropriate_abstention",
           "unnecessary_abstention", "probe_calls", "downstream_calls")
ORACLE_MODULES = {"csv", "datetime", "decimal", "io", "json", "math"}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


class Audit:
    def __init__(self):
        self.checks = 0
        self.errors = []

    def check(self, passed, message):
        self.checks += 1
        if not passed:
            self.errors.append(message)

    def equal(self, actual, expected, message):
        self.check(canonical(actual) == canonical(expected), message)


def flatten(value):
    """Independent iterative implementation of the frozen input representation."""
    features, pending = {}, [("$", value)]
    while pending:
        path, item = pending.pop()
        features[path + ":type=" + type(item).__name__] = 1.0
        if isinstance(item, dict):
            features[path + ":length"] = math.log1p(len(item))
            pending.extend((path + "." + key, child) for key, child in item.items())
        elif isinstance(item, list):
            features[path + ":length"] = math.log1p(len(item))
            pending.extend((path + "[" + str(i) + "]", child) for i, child in enumerate(item))
        elif type(item) in (int, float):
            features[path + ":number"] = math.copysign(math.log1p(abs(item)), item)
        elif isinstance(item, str):
            features[path + ":length"] = math.log1p(len(item))
            features[path + ":digits"] = sum(c.isdigit() for c in item) / max(1, len(item))
        elif isinstance(item, bool):
            features[path + ":bool"] = float(item)
    return features


def ranking(query, inputs, method):
    if len(inputs) != 6:
        raise ValueError("Expected six reference inputs")
    if method == "all":
        return list(range(6))
    if method == "random":
        indices = list(range(6))
        random.Random(271828).shuffle(indices)
        return indices
    if method != "nearest":
        raise ValueError("Unknown method")
    query_vector = flatten(query)
    bank_vectors = [flatten(value) for value in inputs]
    keys = sorted(set(query_vector).union(*(set(v) for v in bank_vectors)))
    scale = {key: max([1.0, abs(query_vector.get(key, 0))] + [abs(v.get(key, 0)) for v in bank_vectors])
             for key in keys}
    distances = [sum(abs(v.get(key, 0) - query_vector.get(key, 0)) / scale[key] for key in keys)
                 for v in bank_vectors]
    return sorted(range(6), key=lambda i: (distances[i], digest(inputs[i])))


def oracle_function(source):
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            modules = [alias.name.split(".")[0] for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            modules = [(node.module or "").split(".")[0]]
        else:
            continue
        if not all(name in ORACLE_MODULES for name in modules):
            raise ValueError("Oracle imports a module outside the frozen stdlib allowlist")
    namespace = {"__name__": "independent_fixture_oracle"}
    exec(compile(tree, "<frozen-stdlib-oracle>", "exec"), namespace)
    return namespace["solve"]


def score(reuse, row, count):
    correct = row["_verified_correct"]
    return {"reuse": reuse, "correct_reuse": reuse and correct, "unsafe_reuse": reuse and not correct,
            "accepted_wrong": reuse and row["observation"]["accepted"] and not correct,
            "appropriate_abstention": not reuse and not correct, "unnecessary_abstention": not reuse and correct,
            "probe_calls": count, "downstream_calls": int(reuse)}


def summarize(rows):
    return {"tasks": len(rows), **{key: sum(row[key] for row in rows) for key in METRICS}}


def public_procedure(procedure):
    result = {key: deepcopy(procedure[key]) for key in ("id", "library", "objective", "source", "public_features")}
    result["inputs"] = {split: deepcopy(values) for split, values in procedure["inputs"].items() if split != "downstream"}
    return result


def expected_row(procedure, index, method, budget, namespace, old, target, metadata, validator):
    query = procedure["inputs"]["downstream"][index]
    bank = [old[(procedure["id"], "source", split, i)] for split in ("build", "probes")
            for i in range(len(procedure["inputs"][split]))]
    document = {"procedure": public_procedure(procedure), "reference_bank": [
        {"input": row["input"], "result": row["observation"]["result"]} for row in bank],
        "observed_traces": sorted({entry for row in bank for entry in row["observation"]["callable_trace"]}),
        "dependency_limit": "Host-observed configured package environments; profiler trace is incomplete. No automatic dependency-discovery claim."}
    input_scope = {"schema": "exact-query-scope-v1", "input_sha256": digest(query), "method": method, "budget": budget}
    package = metadata[procedure["library"]]
    environments = {name: {"package": name, "version": version, "python": package["python"],
        "machine": package["machine"], "platform": package["platform"]}
        for name, version in package["package_versions"].items()}
    ranked = ranking(query, [row["input"] for row in bank], method)
    paid, probes = [], []
    for bank_index in ranked[:budget]:
        reference = bank[bank_index]
        current = target[(procedure["id"], "source", reference["split"], reference["index"])]
        observation = current["observation"]
        matches = observation["accepted"] and canonical(observation["result"]) == canonical(reference["observation"]["result"])
        paid.append({"index": bank_index, "split": reference["split"], "split_index": reference["index"],
                     "observation_sha256": digest(observation)})
        probes.append({"id": "probe-" + str(bank_index), "input": reference["input"],
                       "expected": reference["observation"]["result"], "observation": observation,
                       "matches_old_observation": matches})
        if not matches:
            break
    reuse = all(p["matches_old_observation"] for p in probes)
    receipt = {"schema": "scoped-procedure-validation-v1", "procedure_id": procedure["id"],
        "procedure_sha256": digest(document), "environments": environments, "input_scope": input_scope,
        "validator": validator, "probes": probes, "reuse": reuse,
        "claim": "Observed probe compatibility within host-declared scope; not a semantic proof"}
    return {"procedure_id": procedure["id"], "library": procedure["library"], "downstream_index": index,
        "namespace": namespace, "method": method, "budget": budget, "query": query,
        "input_scope": input_scope, "validator": validator, "procedure_sha256": digest(document),
        "environments": environments, "ranked_indices": ranked, "paid_probes": paid,
        "receipt_sha256": digest(receipt), "json_receipt_sha256": digest(receipt),
        "upgrade_expired_old_receipt": True,
        **score(reuse, target[(procedure["id"], "source", "downstream", index)], len(paid)),
        "reopen_receipt_hit": True, "repeat_probe_calls": 0}


def keyed(rows, fields):
    result = {}
    for row in rows:
        key = tuple(row[field] for field in fields)
        if key in result:
            raise ValueError("Duplicate result key: " + repr(key))
        result[key] = row
    return result


def resolve_source(root, name, expected):
    """Accept exact live bytes or a matching entry in the explicit archive index."""
    current = root.parent / name
    if current.is_file() and file_hash(current) == expected:
        return {"original_path": name, "sha256": expected, "resolution": "current"}
    index_path = root / "source-archive" / "index.json"
    if not index_path.is_file():
        raise ValueError("Current source differs and no explicit archive exists: " + name)
    index = json.loads(index_path.read_text())
    if index.get("schema") != "native-memory-source-archive-v1":
        raise ValueError("Unknown source archive schema")
    entries = [entry for entry in index["entries"]
               if entry.get("original_path") == name and entry.get("sha256") == expected]
    if len(entries) != 1:
        raise ValueError("No unique indexed archive for frozen source: " + name)
    entry = entries[0]
    archived = (root.parent / entry["archive_path"]).resolve()
    if not archived.is_relative_to(root.parent.resolve()) or not archived.is_file() or file_hash(archived) != expected:
        raise ValueError("Indexed archived source hash/path differs: " + name)
    return {"original_path": name, "sha256": expected, "resolution": "indexed_archive",
            "archive_path": entry["archive_path"], "reason": entry["reason"]}


def verify(root, check_current_sources=False):
    root = Path(root)
    required = [root / "library_manifest.json"] + [root / "evidence" / name for name in
        ("selection-freeze.json", "selection-run-protocol.json", "selection.json")]
    required += [root / "evidence" / (env + "-grid") / (lib + ".json")
                 for env in ("old", "target") for lib in LIBRARIES]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        return {"schema_version": 1, "status": "incomplete", "passed": False, "missing": missing, "checks": 0, "errors": []}
    audit = Audit()
    try:
        result = _verify(root, audit, check_current_sources)
    except (ValueError, KeyError, TypeError, IndexError, OSError, AssertionError) as error:
        audit.check(False, "Invalid evidence structure: " + str(error))
        result = {}
    return {"schema_version": 1, "status": "complete" if not audit.errors else "failed",
            "passed": not audit.errors, "checks": audit.checks, "errors": audit.errors, **result}


def _verify(root, audit, check_current_sources):
    evidence = root / "evidence"
    manifest = json.loads((root / "library_manifest.json").read_text())
    freeze = json.loads((evidence / "selection-freeze.json").read_text())
    protocol = json.loads((evidence / "selection-run-protocol.json").read_text())
    actual = json.loads((evidence / "selection.json").read_text())
    audit.equal(actual["schema"], "nmem-selective-revalidation-results-v1", "Unexpected result schema")
    audit.equal(actual["frozen_protocol_sha256"], file_hash(evidence / "selection-freeze.json"), "Freeze hash differs")
    audit.equal(freeze["sha256"]["revalidation-study/library_manifest.json"], file_hash(root / "library_manifest.json"), "Frozen manifest hash differs")
    policy_hash = freeze["sha256"]["revalidation-study/policy.py"]
    audit.equal(protocol["source_sha256"]["revalidation-study/policy.py"], policy_hash, "Runner used a different policy")
    audit.equal(protocol["source_sha256"]["src/attachable_memory/revalidation.py"],
                freeze["sha256"]["src/attachable_memory/revalidation.py"], "Runner used a different receipt runtime")
    resolutions = []
    if check_current_sources:
        sources = {**freeze["sha256"], **protocol["source_sha256"]}
        sources.update({"revalidation-study/" + name: checksum for name, checksum in manifest["source_sha256"].items()})
        for name, checksum in sources.items():
            resolution = resolve_source(root, name, checksum)
            resolutions.append(resolution)
            audit.equal(resolution["sha256"], checksum, "Frozen source resolution differs: " + name)
    for name, checksum in protocol["inputs"].items():
        audit.equal(file_hash(root.parent / name), checksum, "Raw grid hash differs: " + name)
    procedures = {p["id"]: p for p in manifest["procedures"]}
    audit.equal(len(procedures), 30, "Expected 30 unique procedures")
    audit.equal(len(manifest["procedures"]), 30, "Duplicate or missing manifest procedure")
    for library in LIBRARIES:
        audit.equal(sum(p["library"] == library for p in procedures.values()), 10, "Library procedure count differs")
    references, grids, metadata = {}, {}, {}
    for procedure in procedures.values():
        oracle = oracle_function(procedure["oracle_source"])
        values = []
        audit.equal({s: len(v) for s, v in procedure["inputs"].items()},
                    {"build": 2, "probes": 4, "downstream": 2}, "Fixture split count differs: " + procedure["id"])
        for split, inputs in procedure["inputs"].items():
            for index, value in enumerate(inputs):
                values.append(canonical(value))
                references[(procedure["id"], split, index)] = oracle(deepcopy(value))
        audit.equal(len(set(values)), 8, "Input split overlap: " + procedure["id"])
    for environment in ("old", "target"):
        grids[environment], metadata[environment] = {}, {}
        for library in LIBRARIES:
            package = json.loads((evidence / (environment + "-grid") / (library + ".json")).read_text())
            metadata[environment][library] = package
            audit.equal(package["manifest_sha256"], file_hash(root / "library_manifest.json"), "Raw grid manifest differs")
            audit.equal(package["package_versions"], manifest["environments"][library][environment]["packages"], "Raw package versions differ")
            audit.equal(package["python"], manifest["environments"][library][environment]["python"], "Raw Python version differs")
            audit.equal(package["network_attempts"], [], "Raw worker attempted network")
            audit.equal(package["model_calls"], 0, "Raw worker used a model")
            audit.equal(package["mlx_imported"], False, "Raw worker imported MLX")
            rows = keyed(package["rows"], ("procedure_id", "variant", "split", "index"))
            expected_keys = {(p["id"], variant, split, i) for p in procedures.values() if p["library"] == library
                for variant in ("source", "repair_source") for split, values in p["inputs"].items() for i in range(len(values))}
            audit.check(set(rows) == expected_keys, "Raw grid coverage differs: " + environment + "/" + library)
            for key, row in rows.items():
                procedure = procedures[key[0]]
                audit.equal(row["input"], procedure["inputs"][key[2]][key[3]], "Raw input differs: " + repr(key))
                audit.equal(row["environment"], environment, "Raw environment field differs")
                audit.equal(row["library"], library, "Raw library field differs")
                observation = row["observation"]
                audit.check(type(observation["accepted"]) is bool, "Raw accepted flag is not boolean")
                audit.check("result" in observation, "Raw observation lacks an explicit result field")
                audit.equal(observation["accepted"], observation["error"] is None, "Raw acceptance/error conflict")
                audit.check(not {"evaluation", "oracle", "correct", "private", "change_class", "expected"}.intersection(observation),
                            "Private evaluator field in target observation")
                oracle = references[(key[0], key[2], key[3])]
                audit.equal(row["evaluation"]["oracle"], oracle, "Raw oracle differs: " + repr(key))
                audit.equal(row["evaluation"]["oracle_error"], None, "Raw oracle execution failed")
                correct = observation["accepted"] and canonical(observation["result"]) == canonical(oracle)
                audit.equal(row["evaluation"]["correct"], correct, "Raw scoring differs: " + repr(key))
                row["_verified_correct"] = correct
                grids[environment][key] = row
        audit.equal(len(grids[environment]), 480, "Environment operation count differs")
    old, target = grids["old"], grids["target"]
    audit.check(all(row["_verified_correct"] for key, row in old.items() if key[1] == "source"), "Old saved source is not valid on every frozen input")
    validator = "nearest-revalidation-v1:" + policy_hash
    curves = []
    for procedure in procedures.values():
        library = procedure["library"]
        for method in ("nearest", "random"):
            for budget in BUDGETS:
                for index in range(2):
                    curves.append(expected_row(procedure, index, method, budget,
                        f"curve/{library}/{method}/{budget}", old, target, metadata["target"], validator))
    curve_fields = ("procedure_id", "downstream_index", "method", "budget")
    observed_curves, expected_curves = keyed(actual["curves"], curve_fields), keyed(curves, curve_fields)
    audit.check(set(observed_curves) == set(expected_curves), "All-budget curve coverage differs")
    for key, row in expected_curves.items():
        audit.equal(observed_curves.get(key), row, "Curve selection/receipt/metric differs: " + repr(key))
    folds, primary = [], []
    for library in LIBRARIES:
        tuning, chosen = {}, {}
        for method in ("nearest", "random"):
            scores = {}
            for budget in BUDGETS:
                train = [r for r in curves if r["library"] != library and r["method"] == method and r["budget"] == budget]
                audit.equal(len(train), 40, "Training coverage differs")
                scores[budget] = 10 * sum(r["unsafe_reuse"] for r in train) + sum(r["unnecessary_abstention"] for r in train) + .05 * sum(r["probe_calls"] for r in train)
            selected = min(BUDGETS, key=lambda b: (scores[b], b))
            chosen[method] = selected
            tuning[method] = {"training_libraries": sorted(set(LIBRARIES) - {library}), "training_tasks_per_budget": 40,
                              "loss_by_budget": {str(b): scores[b] for b in BUDGETS}, "chosen_budget": selected}
        folds.append({"held_out_library": library, "tuning": tuning})
        for procedure in procedures.values():
            if procedure["library"] != library:
                continue
            for index in range(2):
                for policy, method, budget in (("full", "all", 6), ("selective", "nearest", chosen["nearest"]),
                    ("random_matched", "random", chosen["nearest"]), ("random_tuned", "random", chosen["random"])):
                    row = expected_row(procedure, index, method, budget, f"fold/{library}/{policy}", old, target, metadata["target"], validator)
                    primary.append({**row, "policy": policy})
                for policy, reuse in (("raw", True), ("retire", False)):
                    primary.append({"procedure_id": procedure["id"], "library": library, "downstream_index": index,
                        "policy": policy, "query": procedure["inputs"]["downstream"][index],
                        **score(reuse, target[(procedure["id"], "source", "downstream", index)], 0)})
    audit.equal(sorted(actual["folds"], key=lambda r: r["held_out_library"]), folds, "Fold training families/losses/choices differ")
    primary_fields = ("procedure_id", "downstream_index", "policy")
    expected_primary, observed_primary = keyed(primary, primary_fields), keyed(actual["primary"], primary_fields)
    audit.check(set(expected_primary) == set(observed_primary), "Primary policy coverage differs")
    for key, row in expected_primary.items():
        audit.equal(observed_primary.get(key), row, "Primary selection/receipt/metric differs: " + repr(key))
    summary = {p: summarize([r for r in primary if r["policy"] == p]) for p in POLICIES}
    curve_summary = {m: {str(b): summarize([r for r in curves if r["method"] == m and r["budget"] == b])
                        for b in BUDGETS} for m in ("nearest", "random")}
    repairs = summarize([score(True, target[(p["id"], "repair_source", "downstream", i)], 0)
                         for p in procedures.values() for i in range(2)])
    audit.equal(actual["summary"], summary, "Primary aggregate differs")
    audit.equal(actual["curves_summary"], curve_summary, "Curve aggregate differs")
    audit.equal(actual["authored_repair_upper_bound"], repairs, "Authored repair aggregate differs")
    constants = {"independent_procedures": 30, "library_clusters": 3, "downstream_tasks": 60,
                 "old_source_validity_checks": 240, "old_reference_construction_calls": 180,
                 "old_introspection_calls": 30, "target_signature_introspection_calls": 0}
    for key, value in constants.items():
        audit.equal(actual[key], value, "Denominator/cost differs: " + key)
    old_inspections = sum(row["observation"].get("introspection_calls", 0) for row in old.values())
    target_inspections = sum(row["observation"].get("introspection_calls", 0) for row in target.values())
    audit.equal(old_inspections, 30, "Actual old signature inspection count differs")
    audit.equal(target_inspections, 0, "Actual target signature inspection count differs")
    return {"selection_sha256": file_hash(evidence / "selection.json"), "source_resolution": resolutions,
            "raw_operations_verified": 960,
            "curve_rows_verified": len(curves), "primary_rows_verified": len(primary),
            "summary": summary, "folds": folds, "curves_summary": curve_summary,
            "authored_repair_upper_bound": repairs, "accounting": constants,
            "limits": ["Reexecutes only frozen stdlib task oracles; does not rerun target libraries or models.",
                       "Reconstructs expected receipt bytes/hashes; lifecycle flags are frozen-runner assertions, not a replay of deleted SQLite histories.",
                       "Environment binding covers declared package versions/Python/platform, not complete transitive binaries/configuration.",
                       "Historical receipt API v1 predates stricter malformed-observation validation. Every recorded observation here has an explicit result and accepted boolean; exact archived sources preserve the original run.",
                       "180 reference calls are included in 240 old-source validity checks, not additional calls.",
                       "Probe counts are charged offline replay actions; raw materialization executed 960 library operations once."]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--check-current-sources", action="store_true",
                        help="Verify frozen bytes against current files or exact explicitly indexed source archives")
    args = parser.parse_args()
    result = verify(args.root, args.check_current_sources)
    if args.output and result["status"] != "incomplete":
        with args.output.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True)
            stream.write("\n")
    print(json.dumps({key: result[key] for key in ("status", "passed", "checks", "errors")}, indent=2))
    if result["status"] == "incomplete":
        print(json.dumps({"missing": result["missing"]}))
    return 0 if result["passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
