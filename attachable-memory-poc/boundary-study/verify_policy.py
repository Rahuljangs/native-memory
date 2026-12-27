"""Read-only replay of frozen policy evidence without library calls or inference.

Reuse the frozen unit loader, budget tuner and ranking rules. Reconstruct the
cache, execution outcomes, payloads, control IDs and JSON byte counts separately.
The original temporary SQLite files are gone. Only allocation plausibility can
be checked for their sizes. A matching replay does not establish data provenance.
"""
from collections import Counter
import json

from collect import EV, check_freeze, sha
from experiment import HOST_ARMS, arms, tune, units
from selector import canonical, digest, plan
from replay_math import reference_features
import verify_grid
from verify_grid import check, read, timestamp


def equal(actual, expected, label):
    check(canonical(actual) == canonical(expected), label)


def compatible(expected, observation):
    return observation["accepted"] and canonical(expected) == canonical(observation["result"])


def outcome(expected, obs, admitted):
    if not admitted:
        return "unnecessary" if compatible(expected, obs) else "appropriate"
    if not obs["accepted"]:
        return "rejection"
    return "correct" if compatible(expected, obs) else "wrong"


def replay(unit, method, cap, seed):
    bank = unit["bank"]
    known = {}
    for i in unit["eligible"]:
        query = unit["proc"]["queries"][i - 6]
        order, fallback = ([], False) if method in ("raw", "retire") else plan(
            method, cap, seed, query, bank, unit["affected"])
        # A negative already in the cache short-circuits the entire plan.
        failed = next((j for j in order if j in known and not known[j]["matches_old_observation"]), None)
        used, new, probes = [], [], []
        for j in order if failed is None else [failed]:
            if j not in known:
                obs = unit["target"][int(bank[j]["id"])]["observation"]
                known[j] = {**bank[j], "observation": obs,
                            "matches_old_observation": compatible(bank[j]["expected"], obs)}
                new.append(j)
            probes.append(known[j])
            used.append(j)
            if not known[j]["matches_old_observation"]:
                break
        launch = method == "raw" or bool(probes and probes[-1]["matches_old_observation"])
        reference = unit["original"][i]["observation"]["result"]
        row = {"unit": unit["id"], "index": i, "plan": order, "fallback": fallback,
               "used": used, "new": new, "reuse": launch}
        for name, field in (("first", "target"), ("repeat", "repeat")):
            row[name] = outcome(reference, unit[field][i]["observation"], launch)
        yield row, probes, query


class HostEvidence:
    """Derive both host arms from a clean environment and procedure installation."""
    def __init__(self, unit, arm):
        family, identifier = unit["family"], unit["id"]
        doc = {"source": unit["proc"]["source"], "bank": unit["bank"]}
        self.env = {family: unit["env"]}
        self.validator = "boundary-study-v1/" + arm
        self.doc_hash = digest(doc)
        values = {"environment:" + family: unit["env"],
                  "procedure:" + identifier: {"id": identifier, "document": doc,
                    "document_sha256": self.doc_hash, "observed_packages": [family]}}
        self.versions = {key: n for n, key in enumerate(values, 1)}
        self.records = {k: {"value": v, "revision": self.versions[k]} for k, v in values.items()}
        scope = "procedure-revalidation-v1"
        self.binding = digest({
            "schema": "memory-view-dependencies-v1", "scope": scope, "keys": sorted(values),
            "records": [{"key": k, "value": values[k], "record_revision": self.versions[k],
                         "source": "host-observed", "scope": scope} for k in sorted(values)],
            "missing": [], "scope_revision": None,
        })
        self.cache, self.receipts = {}, {False: {}, True: {}}
        self.reads = 0

    def add(self, unit, row, probes, query):
        self.reads += len(probes)
        for probe in probes:
            value = probe["input"]
            key = "probe-observation:" + digest({
                "schema": "exact-deterministic-probe-observation-v1", "procedure_id": unit["id"],
                "document_sha256": self.doc_hash, "environments": self.env, "probe_input": value})
            self.cache[key] = {"versions": self.versions, "payload": {
                "schema": "cached-probe-observation-v1", "key": key,
                "input": value, "observation": probe["observation"]}}
        scope = {"schema": "boundary-query-v1", "query_sha256": digest(query)}
        identity = {"procedure_id": unit["id"], "input_scope": scope, "validator": self.validator}
        key = "validation:" + digest(identity)
        common = {**identity, "environments": self.env, "procedure_sha256": self.doc_hash}
        receipt = {**common, "schema": "scoped-procedure-validation-v1", "probes": probes,
                   "reuse": row["reuse"],
                   "claim": "Observed probe compatibility within host-declared scope; not a semantic proof"}
        first_hash = digest(receipt)
        marker = {**common, "schema": "scoped-procedure-retirement-v1", "retired": True,
                  "reuse": False, "retired_receipt_sha256": first_hash,
                  "dependencies_sha256": self.binding, "reason": "rejected"}
        retired = row["first"] == "rejection"
        reopened = marker if retired else receipt
        row["auto"] = "appropriate" if retired and row["repeat"] != "correct" else (
            "unnecessary" if retired else row["repeat"])
        row["plain"] = {"receipt_sha256": first_hash, "reopened_sha256": first_hash,
                        "retired": False}
        row["guarded"] = {"receipt_sha256": first_hash, "reopened_sha256": digest(reopened),
                          "retired": retired}
        for auto in (False, True):
            failed = auto and (retired or row["repeat"] == "rejection")
            self.receipts[auto][key] = {"versions": self.versions, "receipt": marker if failed else receipt}
        return {"id": digest([unit["family"], unit["id"], unit["env"], self.doc_hash,
                              self.validator, scope, True]),
                "payload": reopened, "dependencies_sha256": self.binding}

    def check_storage(self, stored, identifier, arm, auto):
        size = stored["nmem_bytes"]
        check(type(size) is int and size >= 7 * 4096 and size % 4096 == 0,
              "Implausible .nmem allocation")
        state = {"records": self.records, "revision": 2, "receipts": self.receipts[auto],
                 "probe_observations": self.cache}
        equal(stored, {"unit": identifier, "arm": arm, "auto": auto,
                       "cache_lookups": self.reads, "cache_puts": len(self.cache),
                       "json_bytes": len(canonical(state).encode()), "nmem_bytes": size},
              "Storage or probe ledger mismatch")


def audit(cases, chosen, results, snapshots):
    counts = Counter()
    controls, transient = [], []
    for unit in cases:
        if not unit["eligible"]:
            continue
        counts["eligible_units"] += 1
        counts["queries"] += len(unit["eligible"])
        for arm, method, cap, seed in arms(chosen):
            host = HostEvidence(unit, arm) if arm in HOST_ARMS else None
            injected = False
            for row, probes, query in replay(unit, method, cap, seed):
                row["arm"] = arm
                if host:
                    control = host.add(unit, row, probes, query)
                    counts["paired_queries"] += 1
                    counts["guarded_retirements"] += row["guarded"]["retired"]
                    if arm in ("boundary", "nearest_1"):
                        controls.append(control)
                if arm == "boundary" and not injected and row["first"] == row["repeat"] == "correct":
                    transient.extend({"unit": unit["id"], "index": row["index"], "auto": auto,
                                      "recovered": not auto, "retired": auto} for auto in (False, True))
                    injected = True
                equal(results["rows"][counts["rows"]], row,
                      f"Decision mismatch for {unit['id']} {arm} input {row['index']}")
                counts["rows"] += 1
            if host:
                for auto in (False, True):
                    host.check_storage(results["storage"][counts["storage"]], unit["id"], arm, auto)
                    counts["storage"] += 1
    for key in ("rows", "storage"):
        check(counts[key] == len(results[key]), "Extra " + key)
    equal(snapshots, controls, "Control snapshots differ from reconstructed guarded payloads")
    equal(results["transient"], transient, "Transient replay mismatch")
    return {**counts, "snapshots": len(controls), "transient_pairs": len(transient) // 2}


@reference_features()
def verify():
    if not __debug__:
        raise RuntimeError("The frozen tuning code requires assertions enabled")
    inputs = ("freeze.json", "dev-grid.json", "tuning.json", "eval-grid.json", "controls-input.json")
    hashes = {name: sha(EV / name) for name in (*inputs, "results.json")}
    grid_counts = verify_grid.verify()
    check_freeze()
    results = read(EV / "results.json")
    equal(results["inputs"], {name: hashes[name] for name in inputs}, "Result inputs changed")
    tuning = read(EV / "tuning.json")
    equal({k: v for k, v in tuning.items() if k != "created"}, tune(read(EV / "dev-grid.json")),
          "Budget selection or development curve mismatch")
    grid = read(EV / "eval-grid.json")
    check(timestamp(results["created"]) >= timestamp(grid["completed"]), "Results predate evaluation")
    counts = audit(units(grid), tuning["chosen"], results, read(EV / "controls-input.json"))
    check(counts["queries"] == grid_counts["eval"]["eligible_queries"], "Eligibility mismatch")
    check(all(sha(EV / name) == expected for name, expected in hashes.items()), "Evidence changed during audit")
    return {"passed": True, **counts, "chosen": tuning["chosen"], "inputs_sha256": hashes}


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
