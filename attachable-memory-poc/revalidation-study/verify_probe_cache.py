"""Independent stdlib replay of cross-query probe-cache accounting.

Does not import the cache-control runner, policy, store, target libraries, or
model frameworks. Existing raw library evidence is checked by its independent
verifiers; this file reconstructs every cache read/acquisition and receipt.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from datetime import datetime
import json
from pathlib import Path

from verify_selection import (Audit, LIBRARIES, canonical, digest, file_hash,
    public_procedure, ranking, resolve_source, summarize, verify as verify_main)
from verify_stress import verify as verify_stress


STRATEGIES = {"nearest_1": ("nearest", 1), "random_4": ("random", 4),
              "full_nearest": ("nearest", 6), "full_fixed": ("all", 6)}
SCENARIOS = ("reopen", "irrelevant_environment", "changed_environment",
             "restored_environment", "changed_source", "changed_probe_input")
SOURCE_NAMES = {
    "revalidation-study/probe_cache_control.py", "revalidation-study/PROBE_CACHE_PROTOCOL.md",
    "revalidation-study/policy.py", "revalidation-study/json_memory.py",
    "revalidation-study/run_selection.py", "revalidation-study/library_lab.py",
    "src/attachable_memory/revalidation.py", "src/attachable_memory/store.py",
    "src/attachable_memory/__init__.py",
}


def read(path):
    return json.loads(path.read_text())


def bank_context(procedure, old, metadata):
    bank = [old[(procedure["id"], "source", split, index)]
            for split in ("build", "probes") for index in range(len(procedure["inputs"][split]))]
    document = {"procedure": public_procedure(procedure), "reference_bank": [
        {"input": row["input"], "result": row["observation"]["result"]} for row in bank],
        "observed_traces": sorted({trace for row in bank for trace in row["observation"]["callable_trace"]}),
        "dependency_limit": "Host-observed configured package environments; profiler trace is incomplete. No automatic dependency-discovery claim."}
    environment = {name: {"package": name, "version": version, "python": metadata["python"],
        "machine": metadata["machine"], "platform": metadata["platform"]}
        for name, version in metadata["package_versions"].items()}
    return bank, document, environment


def observation_key(identifier, document, environment, value):
    return "probe-observation:" + digest({"schema": "exact-deterministic-probe-observation-v1",
        "procedure_id": identifier, "document_sha256": digest(document),
        "environments": environment, "probe_input": value})


def dependencies(identifier, document, environment, procedure_order):
    """Reconstruct fresh-store selected record epochs, without reading SQLite."""
    names = ["environment:" + name for name in environment] + ["procedure:" + p for p in procedure_order]
    revisions = {name: index + 1 for index, name in enumerate(names)}
    records = [{"key": "environment:" + name, "value": value, "source": "host-observed",
                "scope": "procedure-revalidation-v1", "record_revision": revisions["environment:" + name]}
               for name, value in environment.items()]
    records.append({"key": "procedure:" + identifier,
        "value": {"id": identifier, "document": document, "observed_packages": sorted(environment),
                  "document_sha256": digest(document)},
        "source": "host-observed", "scope": "procedure-revalidation-v1",
        "record_revision": revisions["procedure:" + identifier]})
    records.sort(key=lambda row: row["key"])
    return {"schema": "memory-view-dependencies-v1", "scope": "procedure-revalidation-v1",
            "keys": [row["key"] for row in records], "records": records,
            "missing": [], "scope_revision": None}


def matches(observation, old_result):
    return observation["accepted"] is True and canonical(observation["result"]) == canonical(old_result)


def metrics(decision, downstream, consumed):
    correct = downstream["evaluation"]["correct"]
    return {"reuse": decision, "correct_reuse": decision and correct,
        "unsafe_reuse": decision and not correct,
        "accepted_wrong": decision and downstream["observation"]["accepted"] and not correct,
        "appropriate_abstention": not decision and not correct,
        "unnecessary_abstention": not decision and correct,
        "probe_calls": consumed, "downstream_calls": int(decision)}


def replay_library(corpus, strategy, queries, procedures, old, target, metadata, downstream, validator):
    method, budget = STRATEGIES[strategy]
    cache, entries, rows = {}, {}, []
    procedure_order = list(dict.fromkeys(q["procedure_id"] for q in queries))
    for query in queries:
        identifier = query["procedure_id"]
        bank, document, environment = bank_context(procedures[identifier], old, metadata)
        ranked = ranking(query["query"], [row["input"] for row in bank], method)
        input_scope = {"schema": "probe-cache-control-query-v1", "query_sha256": digest(query["query"]),
                       "strategy": strategy}
        cache_reads, used, probes = [], [], []
        new_calls = 0

        def lookup(index):
            key = observation_key(identifier, document, environment, bank[index]["input"])
            payload = cache.get(key)
            cache_reads.append({"bank_index": index, "key": key, "hit": payload is not None,
                                "payload_sha256": None if payload is None else digest(payload)})
            return key, payload

        all_cached = {index: lookup(index) for index in ranked} if budget == 6 else {}
        failures = [index for index in ranked if index in all_cached and all_cached[index][1] is not None
                    and not matches(all_cached[index][1]["observation"], bank[index]["observation"]["result"])]
        shortcut = failures[0] if failures else None
        for index in ([shortcut] if shortcut is not None else ranked[:budget]):
            key, payload = all_cached[index] if budget == 6 else lookup(index)
            from_cache = payload is not None
            reference = bank[index]
            if payload is None:
                observation = deepcopy(target[(identifier, "source", reference["split"], reference["index"])]["observation"])
                payload = {"schema": "cached-probe-observation-v1", "key": key,
                           "input": reference["input"], "observation": observation}
                cache[key] = payload
                entries[key] = {"procedure_id": identifier, "bank_index": index, "input": reference["input"],
                                "payload_sha256": digest(payload), "observation_sha256": digest(observation)}
                new_calls += 1
            observation = payload["observation"]
            matched = matches(observation, reference["observation"]["result"])
            used.append({"bank_index": index, "key": key, "from_cache": from_cache,
                         "observation_sha256": digest(observation), "matches_old": matched})
            probes.append({"id": "probe-" + str(index), "input": reference["input"],
                "expected": reference["observation"]["result"], "observation": observation,
                "matches_old_observation": matched})
            if not matched:
                break
        decision = all(probe["matches_old_observation"] for probe in probes)
        receipt = {"schema": "scoped-procedure-validation-v1", "procedure_id": identifier,
            "procedure_sha256": digest(document), "environments": environment, "input_scope": input_scope,
            "validator": validator, "probes": probes, "reuse": decision,
            "claim": "Observed probe compatibility within host-declared scope; not a semantic proof"}
        # The old count is recomputed without using the cache or downstream gold.
        uncached_count = 0
        for index in ranked[:budget]:
            reference = bank[index]
            observation = target[(identifier, "source", reference["split"], reference["index"])]["observation"]
            uncached_count += 1
            if not matches(observation, reference["observation"]["result"]):
                break
        rows.append({**deepcopy(query), "corpus": corpus, "strategy": strategy, "ranking": ranked,
            "budget": budget, "input_scope": input_scope, "validator": validator,
            "document_sha256": digest(document), "environments": environment,
            "dependency_sha256": digest(dependencies(identifier, document, environment, procedure_order)),
            "cache_reads": cache_reads, "used_probes": used, "failed_cache_short_circuit": shortcut,
            "new_probe_calls": new_calls, "cache_lookup_calls": len(cache_reads),
            "cache_hits": sum(row["hit"] for row in cache_reads),
            "consumed_cache_hits": sum(row["from_cache"] for row in used),
            "uncached_same_order_probe_calls": uncached_count,
            "native_receipt_sha256": digest(receipt), "json_receipt_sha256": digest(receipt),
            **metrics(decision, downstream[(identifier, query["downstream_index"])], len(used))})
    checks = []
    first = queries[0]["procedure_id"]
    for scenario in SCENARIOS:
        query_hits = sum(scenario not in ("changed_environment", "restored_environment")
                         and not (scenario == "changed_source" and row["procedure_id"] == first) for row in rows)
        probe_hits = sum(scenario not in ("changed_environment", "restored_environment", "changed_probe_input")
                         and not (scenario == "changed_source" and entry["procedure_id"] == first)
                         for entry in entries.values())
        checks.append({"library": queries[0]["library"], "scenario": scenario,
            "query_checks": len(rows), "query_hits": query_hits, "expected_query_hits": query_hits,
            "probe_checks": len(entries), "probe_hits": probe_hits, "expected_probe_hits": probe_hits, "passed": True})
    return rows, entries, checks


def verify(root, check_current_sources=False):
    root = Path(root)
    directory = root / "evidence/probe-cache"
    required = [directory / name for name in ("freeze.json", "run-protocol.json", "results.json")]
    missing = [str(path.relative_to(root)) for path in required if not path.is_file()]
    if missing:
        return {"status": "incomplete", "passed": False, "checks": 0, "errors": [], "missing": missing}
    audit = Audit()
    try:
        details = _verify(root, audit, check_current_sources)
    except (ValueError, TypeError, KeyError, IndexError, OSError, AssertionError) as exc:
        audit.check(False, "Malformed probe-cache evidence: " + str(exc))
        details = {}
    return {"status": "failed" if audit.errors else "complete", "passed": not audit.errors,
            "checks": audit.checks, "errors": audit.errors, **details}


def _verify(root, audit, check_sources):
    directory = root / "evidence/probe-cache"
    freeze, protocol, result = (read(directory / name) for name in ("freeze.json", "run-protocol.json", "results.json"))
    main, stress = read(root / "evidence/selection.json"), read(root / "evidence/stress/results.json")
    main_check, stress_check = verify_main(root, check_sources), verify_stress(root, check_sources)
    audit.check(main_check["passed"], "Independent main verification failed: " + repr(main_check["errors"]))
    audit.check(stress_check["passed"], "Independent stress verification failed: " + repr(stress_check["errors"]))
    audit.equal(result["schema"], "cross-query-probe-cache-results-v1", "Result schema differs")
    audit.equal(freeze["schema"], "post-result-cross-query-probe-cache-v1", "Freeze schema differs")
    audit.equal(freeze["strategies"], {k: list(v) for k, v in STRATEGIES.items()}, "Frozen strategies differ")
    audit.check(freeze["post_result"] is True and freeze["before_first_control_evaluation"] is True,
                "Post-result pre-control classification differs")
    audit.check(datetime.fromisoformat(freeze["frozen_at_utc"]) < datetime.fromisoformat(protocol["created_at_utc"]),
                "Control began before its freeze")
    audit.equal(result["freeze_sha256"], file_hash(directory / "freeze.json"), "Result freeze binding differs")
    audit.equal(protocol["freeze_sha256"], file_hash(directory / "freeze.json"), "Run freeze binding differs")
    audit.equal(result["new_library_executions"], 0, "Unexpected new library executions")
    audit.equal(result["model_calls"], 0, "Unexpected model calls")
    audit.equal(sorted(freeze["source_sha256"]), sorted(SOURCE_NAMES), "Frozen source coverage differs")
    input_names = {"revalidation-study/library_manifest.json", "revalidation-study/evidence/selection.json",
                   "revalidation-study/evidence/stress/results.json"}
    input_names.update("revalidation-study/evidence/" + environment + "-grid/" + library + ".json"
                       for environment in ("old", "target") for library in LIBRARIES)
    input_names.update("revalidation-study/evidence/" + environment + "-grid/protocol.json"
                       for environment in ("old", "target"))
    input_names.update("revalidation-study/evidence/stress/target-" + library + ".json" for library in LIBRARIES)
    audit.equal(sorted(freeze["inputs_sha256"]), sorted(input_names), "Frozen input coverage differs")
    resolutions = []
    for name, checksum in freeze["inputs_sha256"].items():
        audit.equal(file_hash(root.parent / name), checksum, "Frozen input differs: " + name)
    if check_sources:
        for name, checksum in freeze["source_sha256"].items():
            resolutions.append(resolve_source(root, name, checksum))
    old, target, metadata = {}, {}, {}
    for environment in ("old", "target"):
        for library in LIBRARIES:
            package = read(root / "evidence" / (environment + "-grid") / (library + ".json"))
            if environment == "target":
                metadata[library] = package
            for row in package["rows"]:
                (old if environment == "old" else target)[(row["procedure_id"], row["variant"], row["split"], row["index"])] = row
    procedures = {p["id"]: p for p in read(root / "library_manifest.json")["procedures"]}
    validator = "deterministic-probe-cache-control:" + freeze["source_sha256"]["revalidation-study/probe_cache_control.py"]
    summaries, row_count, lifecycle_count = {}, 0, 0
    audit.equal(sorted(result["datasets"]), ["main", "stress"], "Corpus coverage differs")
    for corpus, original_rows in (("main", main["primary"]), ("stress", stress["rows"])):
        queries = [{key: deepcopy(row[key]) for key in ("procedure_id", "library", "downstream_index", "query", "raw_index") if key in row}
                   for row in original_rows if row["policy"] == "selective"]
        audit.equal(freeze["query_order_sha256"][corpus], digest(queries), "Frozen original query order differs")
        dataset = result["datasets"][corpus]
        audit.equal(dataset["query_order_sha256"], digest(queries), "Recorded query order differs")
        if corpus == "main":
            downstream = {(q["procedure_id"], q["downstream_index"]): target[(q["procedure_id"], "source", "downstream", q["downstream_index"])] for q in queries}
        else:
            raw_stress = {(row["procedure_id"], row["index"]): row for library in LIBRARIES
                          for row in read(root / "evidence/stress" / ("target-" + library + ".json"))["rows"]}
            downstream = {(q["procedure_id"], q["downstream_index"]): raw_stress[(q["procedure_id"], q["raw_index"])] for q in queries}
        audit.equal(sorted(dataset["strategies"]), sorted(STRATEGIES), "Strategy coverage differs")
        summaries[corpus] = {}
        for strategy in STRATEGIES:
            expected_rows, entries, checks = [], {}, []
            for library in LIBRARIES:
                selected = [q for q in queries if q["library"] == library]
                rows, cached, lifecycle = replay_library(corpus, strategy, selected, procedures, old,
                    target, metadata[library], downstream, validator)
                expected_rows.extend(rows)
                audit.check(not set(entries).intersection(cached), "Cross-library observation key collision")
                entries.update(cached)
                checks.extend(lifecycle)
            recorded = dataset["strategies"][strategy]
            audit.equal(len(recorded["rows"]), len(expected_rows), "Ledger row coverage differs")
            for index, row in enumerate(expected_rows):
                policy = {"nearest_1": "selective", "random_4": "random_tuned", "full_fixed": "full", "full_nearest": "full"}[strategy]
                original = next(r for r in original_rows if r["policy"] == policy
                                and r["procedure_id"] == row["procedure_id"] and r["downstream_index"] == row["downstream_index"])
                row["original_uncached_probe_calls"] = original["probe_calls"]
                row["matches_original_decision"] = row["reuse"] == original["reuse"]
                audit.equal(recorded["rows"][index], row, "Cache read/acquisition/receipt/metric differs: " + corpus + "/" + strategy + "/" + str(index))
                for key in ("reuse", "correct_reuse", "unsafe_reuse", "accepted_wrong", "appropriate_abstention", "unnecessary_abstention", "downstream_calls"):
                    audit.equal(row[key], original[key], "Caching changed the logical policy decision: " + key)
            summary = {**summarize(expected_rows), **{key: sum(row[key] for row in expected_rows)
                       for key in ("new_probe_calls", "cache_lookup_calls", "cache_hits", "consumed_cache_hits", "original_uncached_probe_calls", "uncached_same_order_probe_calls")},
                       "unique_cached_observations": len(entries)}
            audit.equal(recorded["summary"], summary, "Cache summary differs")
            audit.equal(recorded["cache_entries"], entries, "Acquired cache contents differ")
            audit.equal(recorded["lifecycle"], checks, "Lifecycle scope/counts differ")
            audit.equal(summary["new_probe_calls"], len(entries), "A unique probe was acquired twice")
            audit.equal(summary["probe_calls"], summary["new_probe_calls"] + summary["consumed_cache_hits"], "Consumed observation accounting differs")
            summaries[corpus][strategy] = summary
            row_count += len(expected_rows)
            lifecycle_count += len(checks)
    return {"results_sha256": file_hash(directory / "results.json"), "freeze_sha256": file_hash(directory / "freeze.json"),
        "main_verifier_checks": main_check["checks"], "stress_verifier_checks": stress_check["checks"],
        "rows_verified": row_count, "lifecycle_ledgers_verified": lifecycle_count,
        "source_resolution": resolutions, "summary": summaries,
        "limits": [
            "Post-result fixed-order accounting control; no new library or model executions.",
            "New probe calls are replay acquisition costs, not total experiments or runtime speedups.",
            "Lifecycle operations were executed by the frozen runner; temporary databases are absent, so this replay checks recorded scope/counts and receipt hashes, not those deleted SQLite files.",
            "Cache validity assumes deterministic state-free calls under incomplete host-declared environment bindings.",
            "No automatic retirement after downstream failure is implemented.",
        ]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--check-current-sources", action="store_true")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.root, args.check_current_sources)
    if args.output:
        with args.output.open("x") as stream:
            stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: result[k] for k in ("status", "passed", "checks", "errors")}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
