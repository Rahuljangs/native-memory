"""Store reopened .nmem snapshots in the prior SEPM and LangGraph workers.

Run without flags to create systems.json. Use --check for offline replay of
the comparison from saved rows. No fresh library calls or inference are used.

This tests recovery of the supplied payload and rejection on a changed public
binding. It gives both systems the final retirement marker, so it cannot test
whether either would detect the original failure or retire a receipt itself.
SEPM uses direct SOP insertion and its native context filter. LangGraph uses
its SQLite store and the same application-supplied binding filter as before.
"""
from collections import Counter
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess


HERE = Path(__file__).resolve().parent
PRIOR = HERE.parent / "revalidation-study"
TRANSFER = HERE.parent / "transfer-study"
WORKER = PRIOR / "existing_controls.py"
INPUT = HERE / "evidence/controls-input.json"
OUTPUT = HERE / "evidence/systems.json"
EXECUTABLES = {
    "sepm": TRANSFER / "sepm/.venv/bin/python",
    "langgraph": TRANSFER / ".venv/bin/python",
}
BATCH = 48


def check(condition, message):
    if not condition:
        raise ValueError(message)


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, allow_nan=False,
                                     sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def bindings():
    return {"adapter": sha(__file__), "worker": sha(WORKER), "input": sha(INPUT),
            "prior": {system: sha(PRIOR / f"evidence/existing-controls/{system}.json")
                      for system in EXECUTABLES}}


def prepare(items):
    check(isinstance(items, list) and items, "Missing native control inputs")
    counts = Counter()
    records, expected, seen = [], {}, set()
    for item in items:
        identity, payload, binding = item["id"], item["payload"], item["dependencies_sha256"]
        check(isinstance(identity, str) and identity and identity not in seen, "Bad or repeated control id")
        seen.add(identity)
        check(re.fullmatch(r"[0-9a-f]{64}", binding), "Invalid dependencies digest")
        check(type(payload["reuse"]) is bool, "Missing decision")
        if payload["schema"] == "scoped-procedure-retirement-v1":
            check(payload["retired"] is True and payload["reuse"] is False
                  and payload["dependencies_sha256"] == binding, "Inconsistent retirement marker")
            kind = "retired"
        else:
            check(payload["schema"] == "scoped-procedure-validation-v1"
                  and "retired" not in payload, "Unexpected receipt type")
            kind = "positive" if payload["reuse"] else "negative"
        counts[kind] += 1
        key = digest(identity)
        conditions = ["id:" + key, "binding:" + binding]
        scenarios = []
        for label, current in (("reopen", binding), ("changed", digest(["changed", binding]))):
            check_id = key + ":" + label
            scenarios.append({"id": check_id, "scenario": label,
                              "context_facts": ["id:" + key, "binding:" + current]})
            expected[check_id] = ({"payload_sha256": digest(payload), "reuse": payload["reuse"]}
                                  if label == "reopen" else {"payload_sha256": None, "reuse": None})
        records.append({"id": key, "payload": payload, "context_conditions": conditions,
                        "scenarios": scenarios})
    return records, expected, dict(counts)


def run_batch(system, records):
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", LANGSMITH_TRACING="false",
               LANGCHAIN_TRACING_V2="false", MEM0_TELEMETRY="False",
               HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONOPTIMIZE="0")
    proc = subprocess.run([str(EXECUTABLES[system]), str(WORKER), "--worker", system],
                          input=json.dumps({"records": records}), text=True, env=env,
                          stdout=subprocess.PIPE, check=True, timeout=180)
    result = json.loads(proc.stdout)
    # Store the payload and decision comparison fields. Timing and native
    # ranking internals are outside this control and are not benchmarked.
    result["rows"] = [{k: row[k] for k in ("id", "payload_sha256", "reuse")}
                      for row in result["rows"]]
    return result


def audit(data, items, hashes):
    check(data["schema"] == "nmem-boundary-controls-v1" and data["bindings"] == hashes,
          "Stale input, adapter, worker or prior evidence")
    records, expected, counts = prepare(items)
    check(data["records_sha256"] == digest(records), "Context or scenario mismatch")
    check(set(data["systems"]) == set(EXECUTABLES), "System coverage differs")
    summary = {"snapshots": len(records), "kinds": counts, "systems": {}}
    for system, batches in data["systems"].items():
        previous = json.loads((PRIOR / f"evidence/existing-controls/{system}.json").read_text())
        provenance = previous["provenance"]
        def stable(p):
            return {k: v for k, v in p.items() if k != "write_seconds"}
        check(len(batches) == (len(records) + BATCH - 1) // BATCH, "Incomplete batches")
        matches = 0
        for index, batch in enumerate(batches):
            check(batch["system"] == system and batch["python"] == previous["python"]
                  and stable(batch["provenance"]) == stable(provenance), "Changed worker provenance")
            check(batch["network_attempts"] == [] and batch["model_calls"] == 0
                  and batch["mlx_imported"] is False and batch["temporary_database_bytes"] > 0,
                  "Unexpected worker execution")
            subset = records[index * BATCH:(index + 1) * BATCH]
            ids = [s["id"] for record in subset for s in record["scenarios"]]
            check([row["id"] for row in batch["rows"]] == ids, "Missing or duplicate scenario")
            for row in batch["rows"]:
                target = expected[row["id"]]
                matches += (row["reuse"] is target["reuse"]
                            and row["payload_sha256"] == target["payload_sha256"])
        summary["systems"][system] = {"matches": matches, "comparisons": len(expected)}
    return summary


def verify():
    data = json.loads(OUTPUT.read_text())
    summary = audit(data, json.loads(INPUT.read_text()), bindings())
    check(summary == data["summary"], "Control summary mismatch")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        check(not OUTPUT.exists(), "Refusing to overwrite control evidence")
        hashes = bindings()
        items = json.loads(INPUT.read_text())
        records, _, _ = prepare(items)
        data = {"schema": "nmem-boundary-controls-v1", "bindings": hashes,
                "records_sha256": digest(records), "systems": {}}
        for system in EXECUTABLES:
            data["systems"][system] = [run_batch(system, records[i:i + BATCH])
                                       for i in range(0, len(records), BATCH)]
        data["summary"] = audit(data, items, bindings())
        with OUTPUT.open("x") as file:
            json.dump(data, file, indent=2, sort_keys=True, allow_nan=False)
            file.write("\n")
    print(json.dumps(verify(), sort_keys=True))


if __name__ == "__main__":
    main()
