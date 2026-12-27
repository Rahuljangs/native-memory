"""Audit saved upgrade grids offline without importing a study library or executing a fixture.

The verifier checks structure, binding and repeat agreement. It cannot prove the
recorded workers ran, or that anyone was unaware of the release notes.
"""
from collections import Counter
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path, PurePosixPath
import re

from families_a import FAMILIES as A
from families_b import FAMILIES as B
from setup_lab import PINS


ROOT = Path(__file__).resolve().parent
EVIDENCE = ROOT / "evidence"
FAMILIES = {**A, **B}
SPLITS = {"dev": ["packaging", "werkzeug", "click"],
          "eval": ["marshmallow", "networkx", "babel"]}


def check(condition, label):
    if not condition:
        raise ValueError(label)


def unique_object(pairs):
    result = dict(pairs)
    check(len(result) == len(pairs), "Duplicate JSON field")
    return result


def serialized(data):
    # Canonical text distinguishes true, 1 and 1.0, unlike Python equality.
    return json.dumps(data, sort_keys=True, allow_nan=False)


def read(path):
    data = json.loads(path.read_bytes(), object_pairs_hook=unique_object)
    serialized(data)  # Reject nonfinite floats, including overflow.
    return data


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def timestamp(value):
    moment = datetime.fromisoformat(value)
    check(moment.utcoffset() == timedelta(0), "Expected UTC timestamps")
    return moment


def review_fixtures(manifest):
    check(not set(A) & set(B), "Two fixtures declare the same library")
    check(manifest["splits"] == SPLITS, "Library split changed")
    check(set(FAMILIES) == set(PINS) == set(sum(SPLITS.values(), [])), "Family coverage")
    expected = hashlib.sha256(serialized(FAMILIES).encode()).hexdigest()
    check(manifest["cases_sha256"] == expected, "Frozen corpus differs")
    for file in ("families_a.py", "families_b.py", "lab_worker.py", "setup_lab.py", "collect.py"):
        check(manifest["source_sha256"][file] == sha(ROOT / file), "Stale source " + file)
    for family, spec in FAMILIES.items():
        versions, requires = PINS[family]
        check(spec["versions"] == versions and len(set(versions)) == len(versions) == 3
              and spec["requires"] == requires, "Pins differ for " + family)
        procedures = spec["procedures"]
        check(len(procedures) == len({p["name"] for p in procedures}) == 10, family + " procedures")
        for p in procedures:
            values = p["bank"] + p["queries"]
            check(len(p["bank"]) == 6 and len(p["queries"]) == 4
                  and len(set(map(serialized, values))) == 10, family + " / " + p["name"])


def review_run(run, family, version, repeat):
    label = f"{family} {version}, pass {repeat}"
    check(set(run) == {"family", "version", "pass", "installed", "python", "machine",
                       "platform", "sources", "results"}, label + " worker fields")
    check((run["family"], run["version"], run["pass"]) == (family, version, repeat)
          and type(run["pass"]) is int, label + " ordering")
    expected = dict(req.lower().split("==") for req in PINS[family][1])
    expected[family] = version
    check(run["installed"] == expected, label + " environment mismatch")
    check(re.fullmatch(r"3\.12\.\d+", run["python"])
          and all(isinstance(run[k], str) and run[k] for k in ("machine", "platform")),
          label + " host identity")
    sources = run["sources"]
    check(isinstance(sources, dict) and sources, label + " missing library sources")
    for name, value in sources.items():
        path = PurePosixPath(name)
        check(not path.is_absolute() and ".." not in path.parts and path.suffix == ".py"
              and path.as_posix() == name and re.fullmatch(r"[0-9a-f]{64}", value),
              label + " invalid source digest or path")
    results = run["results"]
    check(set(results) == {p["name"] for p in FAMILIES[family]["procedures"]},
          label + " procedure names")
    counts = Counter(workers=1)
    for name, rows in results.items():
        check(isinstance(rows, list) and len(rows) == 10, label + " inputs for " + name)
        for index, row in enumerate(rows):
            place = f"{label} / {name}[{index}]"
            check(set(row) == {"observation", "trace", "warnings"}, place + " fields")
            obs = row["observation"]
            check(type(obs.get("accepted")) is bool, place + " acceptance")
            if obs["accepted"]:
                check(set(obs) == {"accepted", "result"}, place + " result")
            else:
                check(set(obs) == {"accepted", "error"} and isinstance(obs["error"], str)
                      and obs["error"], place + " rejection")
            for key in ("trace", "warnings"):
                values = row[key]
                check(isinstance(values, list) and all(isinstance(v, str) for v in values)
                      and values == sorted(set(values)), place + " " + key)
            check(all(v.isidentifier() for v in row["warnings"]), place + " warning categories")
            check(set(row["trace"]) <= sources.keys(), place + " unknown trace file")
            counts["executions"] += 1
            counts["rejected_executions"] += not obs["accepted"]
            counts["executions_with_warnings"] += bool(row["warnings"])
            counts["empty_traces"] += not row["trace"]
    return counts


def transition_counts(old, target):
    """Eligibility depends only on the older release. Count each exclusion once."""
    counts = Counter(old_rejected_queries=0, old_valid_queries_without_bank=0,
                     eligible_queries=0, target_rejected=0, target_changed=0, target_same=0)
    for name, rows in old["results"].items():
        counts["procedure_transitions"] += 1
        bank = sum(row["observation"]["accepted"] for row in rows[:6])
        counts["old_rejected_bank"] += 6 - bank
        counts["excluded_transitions"] += bank < 2
        for i in range(6, 10):
            before = rows[i]["observation"]
            if not before["accepted"]:
                counts["old_rejected_queries"] += 1
                continue
            if bank < 2:
                counts["old_valid_queries_without_bank"] += 1
                continue
            counts["eligible_queries"] += 1
            after = target["results"][name][i]["observation"]
            if not after["accepted"]:
                counts["target_rejected"] += 1
            elif serialized(before["result"]) != serialized(after["result"]):
                counts["target_changed"] += 1
            else:
                counts["target_same"] += 1
    check(counts["eligible_queries"] + counts["old_rejected_queries"]
          + counts["old_valid_queries_without_bank"] == 40, "Downstream coverage")
    return counts


def review_split(grid, split, freeze_hash, identity):
    check(grid["split"] == split and grid["freeze_sha256"] == freeze_hash, split + " binding")
    runs = grid["runs"]
    check(isinstance(runs, list) and len(runs) == 18, split + " workers")
    counts = Counter()
    workers = iter(runs)
    for family in SPLITS[split]:
        releases = []
        for version in PINS[family][0]:
            first, second = next(workers), next(workers)
            for repeat, run in enumerate((first, second)):
                counts.update(review_run(run, family, version, repeat))
                host = tuple(run[k] for k in ("python", "platform", "machine"))
                check(host == identity, "Host changed in " + family + " " + version)
            check(first["sources"] == second["sources"], family + " source mismatch")
            for name, rows in first["results"].items():
                for i, row in enumerate(rows):
                    other = second["results"][name][i]
                    for field in row:
                        check(serialized(row[field]) == serialized(other[field]),
                              f"{family} {version} / {name}[{i}] repeated {field} differs")
                    counts["matched_pairs"] += 1
            releases.append(first)
        for old, target in zip(releases, releases[1:]):
            counts.update(transition_counts(old, target))
    check(counts["executions"] == 1800 and counts["matched_pairs"] == 900, split + " coverage")
    return dict(counts)


def verify():
    freeze = read(EVIDENCE / "freeze.json")
    review_fixtures(freeze["manifest"])
    freeze_hash = sha(EVIDENCE / "freeze.json")
    dev, evaluation = (read(EVIDENCE / (s + "-grid.json")) for s in SPLITS)
    tuning = read(EVIDENCE / "tuning.json")
    check(evaluation["tuning_sha256"] == sha(EVIDENCE / "tuning.json")
          and tuning["freeze_sha256"] == freeze_hash
          and tuning["dev_sha256"] == sha(EVIDENCE / "dev-grid.json"), "Tuning chain differs")
    chronology = [freeze["created"], dev["started"], dev["completed"], tuning["created"],
                  evaluation["started"], evaluation["completed"]]
    times = list(map(timestamp, chronology))
    check(times == sorted(times), "Freeze / collection / tuning chronology")
    host = tuple(dev["runs"][0][k] for k in ("python", "platform", "machine"))
    return {s: review_split(grid, s, freeze_hash, host)
            for s, grid in (("dev", dev), ("eval", evaluation))}


if __name__ == "__main__":
    print(json.dumps(verify(), sort_keys=True))
