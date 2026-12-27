"""Post-result demonstration of two selected upgrade failures with a real .nmem host.

Default mode launches the pinned worker once per admitted probe or request.
--check replays the lifecycle in temporary files from the frozen observations
without launching a library worker. Neither case is an additional test sample.
"""
import argparse
from hashlib import sha256
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

from collect import EV, ROOT, check_freeze, read, sha
from experiment import units
from selector import canonical, digest, plan
from setup_lab import PINS, executable
from attachable_memory.retirement import RetiringProcedureMemory
from attachable_memory.store import MemoryFile


CASES = (
    ("marshmallow/3.26.1/4.0.1/local-appointment", 8, "nearest_1",
     "bbddd9eb1933a0c105b19b895970cb48a86eeadbc28312a76d908767f6d583d5"),
    ("babel/2.10.3/2.14.0/money-display", 9, "boundary",
     "71b73d5efdcdd8499a42f0d4b012e4ee2ca463030b5c9a415a6833e4ff1d301e"),
)
OUTPUT = EV / "live.json"


def require(value, label):
    if not value:
        raise ValueError(label)


def call_worker(unit, source, value):
    family = unit["family"]
    version = unit["env"]["version"]
    name = unit["proc"]["name"]
    payload = {"family": family, "pins": [family + "==" + version, *PINS[family][1]],
               "procedures": [{"name": name, "source": source, "bank": [], "queries": [value]}]}
    process = subprocess.run(
        [executable(family, version), ROOT / "lab_worker.py"],
        input=canonical(payload), text=True, capture_output=True, timeout=90, check=True,
        env={"PATH": os.defpath, "PYTHONHASHSEED": "0", "TZ": "UTC", "LANG": "C",
             "PYTHONUTF8": "1", "PYTHONNOUSERSITE": "1", "PYTHONDONTWRITEBYTECODE": "1"})
    fresh = json.loads(process.stdout)
    env = {k: fresh[k] for k in ("family", "version", "installed", "python", "platform", "machine")}
    env["sources_sha256"] = digest(fresh["sources"])
    require(env == unit["env"], "Live library environment differs from frozen target")
    only, = fresh["results"][name]
    return only["observation"]


def demonstrate(directory, unit, index, arm, allowed, baseline, cap, live):
    document = {"source": unit["proc"]["source"], "bank": unit["bank"]}
    query = unit["proc"]["queries"][index - 6]
    scope = {"schema": "boundary-query-v1", "query_sha256": digest(query)}
    validator = "boundary-study-v1/" + arm
    file = directory / "demo.nmem"
    calls, attempts = [], []

    def capture(memory):
        ticket = memory.capture(unit["id"], input_scope=scope, validator=validator)
        require(canonical(ticket["procedure"]["document"]) == canonical(document), "Document drift")
        require(ticket["environments"] == {unit["family"]: unit["env"]}, "Target binding drift")
        return ticket

    def invoke(ticket, role, value, row):
        source = ticket["procedure"]["document"]["source"]
        require(source.encode() == unit["proc"]["source"].encode()
                and sha256(source.encode()).hexdigest() == allowed, "Source is outside the allowlist")
        expected = unit["target"][row]["observation"]
        observed = call_worker(unit, source, value) if live else expected
        require(canonical(observed) == canonical(expected), "Live output differs from frozen target")
        calls.append({"role": role, "input": value, "observation": observed, "grid_index": row})
        return observed

    with MemoryFile(file) as store:
        memory = RetiringProcedureMemory(store)
        memory.set_environment(unit["family"], unit["env"])
        memory.install(unit["id"], document, [unit["family"]])

    # Start cold. Even formerly cached probes must come from the target worker.
    with MemoryFile(file) as store:
        memory = RetiringProcedureMemory(store)
        ticket = capture(memory)
        bank = ticket["procedure"]["document"]["bank"]
        method = "nearest" if arm == "nearest_1" else "boundary"
        indices, fallback = plan(method, cap, None, query, bank, unit["affected"])
        require(indices == baseline["plan"] == baseline["used"] and fallback == baseline["fallback"],
                "Selected case no longer has the same successful probe plan")
        probes = []
        for i in indices:
            probe = bank[i]
            observed = invoke(ticket, "probe", probe["input"], int(probe["id"]))
            probes.append({**probe, "observation": observed})
        receipt = memory.record(ticket, probes)
        require(receipt["reuse"] and digest(receipt) == baseline["guarded"]["receipt_sha256"],
                "Live validation did not reproduce the original positive receipt")

    def request(memory, ticket, role):
        before = memory.lookup(ticket)
        n = len(calls)
        result = memory.execute(ticket, lambda: invoke(ticket, role, query, index))
        after = memory.lookup(ticket)
        require(len(calls) - n == int(before["reuse"]) and (result is not None) == before["reuse"],
                "Callback admission mismatch")
        attempts.append({"role": role, "before_sha256": digest(before), "launched": result is not None,
                         "after_sha256": digest(after), "retired": after.get("retired", False),
                         "reason": after.get("reason")})
        return result, after

    with MemoryFile(file) as store:
        memory = RetiringProcedureMemory(store)
        first, state = request(memory, capture(memory), "first")
        require(digest(state) == baseline["guarded"]["reopened_sha256"], "First feedback drift")

    assisted = None
    with MemoryFile(file) as store:
        memory = RetiringProcedureMemory(store)
        ticket = capture(memory)
        require(memory.lookup(ticket) == state, "State lost across close and reopen")
        retry, final = request(memory, ticket, "automatic_retry")
        if arm == "nearest_1":
            require(not first["accepted"] and state["reason"] == "rejected" and retry is None,
                    "A visible failure must block the repeated operation")
        else:
            require(first["accepted"] and retry == first and final["reuse"],
                    "A successful call must survive automatic feedback")
            # Only now may an external host compare the accepted answer with the
            # old downstream reference. This oracle was absent in the main study.
            reference = unit["original"][index]["observation"]["result"]
            require(canonical(reference) != canonical(retry["result"]), "No changed result")
            final = memory.retire(ticket, "host-confirmed-postcondition")
            assisted = {"external_reference": reference, "reason": final["reason"],
                        "marker_sha256": digest(final)}

    if assisted is not None:
        with MemoryFile(file) as store:
            memory = RetiringProcedureMemory(store)
            ticket = capture(memory)
            require(memory.lookup(ticket) == final, "Postcondition marker lost on reopen")
            blocked, _ = request(memory, ticket, "after_host_confirmation")
            require(blocked is None, "Host-confirmed failure still executed")

    return {"unit": unit["id"], "arm": arm, "index": index, "source_sha256": allowed,
            "environment": unit["env"], "document_sha256": digest(document), "query": query,
            "probes": indices, "calls": calls, "attempts": attempts, "assisted": assisted}


def build(live):
    frozen = check_freeze()
    grid, results, tuning = (read(k + ".json") for k in ("eval-grid", "results", "tuning"))
    require(grid["freeze_sha256"] == frozen and grid["tuning_sha256"] == sha(EV / "tuning.json"),
            "Evaluation grid binding mismatch")
    for key, expected in results["inputs"].items():
        require(sha(EV / key) == expected, "Main evidence binding mismatch")
    by_id = {u["id"]: u for u in units(grid)}
    examples = []
    for name, index, arm, allowed in CASES:
        baseline, = [r for r in results["rows"]
                     if (r["unit"], r["index"], r["arm"]) == (name, index, arm)]
        cap = 1 if arm == "nearest_1" else tuning["chosen"]["boundary"]
        with TemporaryDirectory() as tmp:
            examples.append(demonstrate(Path(tmp), by_id[name], index, arm, allowed, baseline, cap, live))
    calls = [call for e in examples for call in e["calls"]]
    return {"schema": "nmem-live-demonstration-v1", "script_sha256": sha(Path(__file__)),
            "freeze_sha256": frozen, "results_sha256": sha(EV / "results.json"),
            "examples": examples, "counts": {
                "selected_examples": len(examples), "target_calls": len(calls),
                "probe_calls": sum(c["role"] == "probe" for c in calls),
                "downstream_calls": sum(c["role"] != "probe" for c in calls),
                "blocked_by_automatic_feedback": sum(
                    a["role"] == "automatic_retry" and not a["launched"]
                    for e in examples for a in e["attempts"]),
                "blocked_by_external_postcondition": sum(
                    a["role"] == "after_host_confirmation" and not a["launched"]
                    for e in examples for a in e["attempts"])}}


def verify():
    expected = build(False)
    require(canonical(read(OUTPUT.name)) == canonical(expected), "Live receipt replay differs")
    return expected["counts"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    if not args.check:
        require(not OUTPUT.exists(), "Refusing to overwrite recorded demonstration")
        result = build(True)
        require(canonical(result) == canonical(build(False)), "Offline lifecycle differs from live")
        with OUTPUT.open("x") as stream:
            json.dump(result, stream, indent=2, sort_keys=True, allow_nan=False)
            stream.write("\n")
    print(json.dumps({"offline_check": args.check, "recorded_counts": verify()}, sort_keys=True))
