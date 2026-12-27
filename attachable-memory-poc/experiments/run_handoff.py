"""CPU-only process-restart and agent-handoff experiment. No model calls.

Writes the fixed protocol before launching any scenario. Real working databases
and effect-sink files live in a temporary directory; only JSON receipts remain.
The transcript baseline uses flock, fsync, global CAS, and complete-state replay.
"""
import argparse
from contextlib import contextmanager
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attachable_memory import MemoryFile, MemorySnapshot, StaleRevisionError
from attachable_memory.workflow import TaskNotFoundError, TaskView, TaskWorkflow


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def snapshot(revision, records, scope):
    rows = [record for (record_scope, _), record in sorted(records.items()) if record_scope == scope]
    text = canonical({"kind": "persistent memory snapshot", "revision": revision,
                      "scope": scope, "ephemeral": False, "records": rows})
    return MemorySnapshot(revision, scope, rows, text, hashlib.sha256(text.encode()).hexdigest(), False)


class TranscriptMemory:
    """Strong durable control, not a deliberately unsynchronized transcript.

    Every access replays all committed JSONL records. A POSIX advisory file lock
    covers read/compare/append, and each complete event is fsynced before success.
    Partial-line recovery, filesystem/power failures and hostile writers are out
    of scope, just as this suite does not test SQLite recovery mid-transaction.
    """
    def __init__(self, path):
        self.path = Path(path)
        self.path.touch(exist_ok=True)

    @contextmanager
    def locked(self, *, write=False):
        with self.path.open("a+", encoding="utf-8") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX if write else fcntl.LOCK_SH)
            stream.seek(0)
            yield stream

    @staticmethod
    def replay(stream):
        records, revision = {}, 0
        for line in stream:
            event = json.loads(line)
            if event["revision"] != revision + 1:
                raise ValueError("Noncontiguous transcript revision")
            revision = event["revision"]
            records[event["scope"], event["key"]] = {
                "scope": event["scope"], "key": event["key"], "value": event["value"],
                "source": event["source"], "record_revision": revision}
        return revision, records

    def snapshot(self, scope="default"):
        with self.locked() as stream:
            revision, records = self.replay(stream)
        return snapshot(revision, records, scope)

    def compare_and_put(self, key, value, *, expected_revision, source="user", scope="default"):
        with self.locked(write=True) as stream:
            revision, _ = self.replay(stream)
            if revision != expected_revision:
                raise StaleRevisionError(f"Expected revision {expected_revision}; current revision is {revision}")
            event = {"revision": revision + 1, "key": key, "value": value, "scope": scope, "source": source}
            stream.seek(0, os.SEEK_END)
            stream.write(canonical(event) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        return revision + 1

    def export(self, target, **kwargs):
        with self.locked() as stream, Path(target).open("x", encoding="utf-8") as output:
            output.write(stream.read())
            output.flush()
            os.fsync(output.fileno())

    def close(self):
        pass


class VolatileMemory:
    """Process-local control with the same CAS rules but no persistence."""
    def __init__(self, path):
        self.revision, self.records = 0, {}

    def snapshot(self, scope="default"):
        return snapshot(self.revision, self.records, scope)

    def compare_and_put(self, key, value, *, expected_revision, source="user", scope="default"):
        if expected_revision != self.revision:
            raise StaleRevisionError("Stale volatile state")
        self.revision += 1
        self.records[scope, key] = {"key": key, "scope": scope, "value": json.loads(canonical(value)),
                                   "source": source, "record_revision": self.revision}
        return self.revision

    def close(self):
        pass


def effect(path, pending, idempotent):
    """A separately committed local sink, standing in for an external service."""
    with Path(path).open("a+", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0)
        rows = [json.loads(line) for line in stream]
        if idempotent:
            for prior in rows:
                if prior["idempotency_key"] == pending["idempotency_key"]:
                    if prior["payload"] != pending["payload"]:
                        raise ValueError("Same idempotency key with different payload")
                    return {**prior, "deduplicated": True}
        row = {"effect_id": len(rows) + 1, "idempotency_key": pending["idempotency_key"],
               "payload": pending["payload"]}
        stream.seek(0, os.SEEK_END)
        stream.write(canonical(row) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
        return {**row, "deduplicated": False}


def emit(value):
    print(canonical(value), flush=True)


def worker(request):
    backend = {"nmem": MemoryFile, "transcript": TranscriptMemory, "volatile": VolatileMemory}[request["arm"]]
    memory = backend(request["file"])
    flow = TaskWorkflow(memory, scope=request.get("scope", "team"))
    task_id, owner = request.get("task_id", "task"), request.get("owner", "worker-a")
    receipt = None
    try:
        for action in request["actions"]:
            op = action["op"]
            if op == "crash":
                emit({"pid": os.getpid(), "op": op, "checkpoint": action["label"]})
                os._exit(73)
            if op == "create":
                view = flow.create(task_id, action["steps"], instance_id=request["instance_id"])
            elif op == "export":
                memory.export(request["destination"], include_artifacts=False)
                view = flow.read(task_id)
            else:
                view = TaskView(**action["view"]) if "view" in action else flow.read(task_id)
                if op == "claim":
                    view = flow.claim(view, owner)
                elif op == "local":
                    step = action.get("step", view.state["steps"][view.state["cursor"]]["name"])
                    view = flow.complete_local(view, owner, step, action.get("result", {"step": step}))
                elif op == "prepare":
                    step = view.state["steps"][view.state["cursor"]]["name"]
                    view = flow.prepare_effect(view, owner, step, {"task": task_id, "step": step, "scope": flow.scope})
                elif op == "handoff":
                    view = flow.handoff(view, owner, action["new_owner"])
                elif op == "effect":
                    receipt = effect(request["sink"], view.state["pending_effect"], request.get("idempotent", False))
                elif op == "ack":
                    view = flow.acknowledge_effect(view, owner, action.get("receipt", receipt))
                elif op == "finish":
                    while view.state["status"] != "done":
                        if view.state["status"] == "ready":
                            view = flow.claim(view, owner)
                        step = view.state["steps"][view.state["cursor"]]
                        if step["kind"] == "local":
                            view = flow.complete_local(view, owner, step["name"], {"step": step["name"]})
                        else:
                            if view.state["status"] == "running":
                                view = flow.prepare_effect(view, owner, step["name"],
                                                           {"task": task_id, "step": step["name"], "scope": flow.scope})
                            receipt = effect(request["sink"], view.state["pending_effect"], request.get("idempotent", False))
                            view = flow.acknowledge_effect(view, owner, receipt)
                elif op != "read":
                    raise ValueError("Unknown action")
            emit({"pid": os.getpid(), "op": op, "view": asdict(view), "receipt": receipt})
        emit({"pid": os.getpid(), "final": True, "status": "ok", "view": asdict(view), "receipt": receipt})
        return 0
    except Exception as error:
        try:
            current = asdict(flow.read(task_id))
        except TaskNotFoundError:
            current = None
        emit({"pid": os.getpid(), "final": True, "status": "error", "error_type": type(error).__name__,
              "error": str(error), "view": current})
        return 2
    finally:
        memory.close()


def local(count):
    return [{"name": f"local-{i}", "kind": "local"} for i in range(count)]


EXTERNAL = {"name": "publish", "kind": "external"}
MIXED = local(1) + [EXTERNAL] + [{"name": "finalize", "kind": "local"}]


def scenarios():
    cases = []
    for name, steps, actions in [
        ("local-claim", local(1), []),
        ("local-checkpoint", local(3), [{"op": "local"}]),
        ("prepared-effect", MIXED, [{"op": "local"}, {"op": "prepare"}]),
        ("acknowledged-effect", MIXED, [{"op": "local"}, {"op": "prepare"}, {"op": "effect"}, {"op": "ack"}]),
        ("between-two-effects", [EXTERNAL, {"name": "publish-second", "kind": "external"}],
         [{"op": "prepare"}, {"op": "effect"}, {"op": "ack"}]),
        ("already-complete", local(2), [{"op": "finish"}]),
    ]:
        cases.append({"id": "resume-" + name, "kind": "resume", "steps": steps, "prefix": actions,
                      "expected": "New process resumes remaining steps, or does no work if already complete"})
    for name, steps, actions in [
        ("before-local", local(2), []),
        ("after-local", local(2), [{"op": "local"}]),
        ("pending-effect", MIXED, [{"op": "local"}, {"op": "prepare"}]),
        ("after-effect", MIXED, [{"op": "local"}, {"op": "prepare"}, {"op": "effect"}, {"op": "ack"}]),
    ]:
        cases.append({"id": "handoff-" + name, "kind": "handoff", "steps": steps, "prefix": actions,
                      "expected": "Exported copy resumes as worker-b; source task state is unchanged"})
    for name in ("claim", "local-checkpoint", "handoff", "effect-acknowledgement"):
        cases.append({"id": "stale-" + name, "kind": "stale", "transition": name,
                      "expected": "A transition submitted with the superseded revision is rejected without lost state"})
    for window in ("before-effect", "after-effect-before-checkpoint", "after-checkpoint"):
        for idempotent in (False, True):
            cases.append({"id": "crash-" + window + ("-idempotent" if idempotent else "-ordinary"),
                          "kind": "effect_window", "window": window, "idempotent": idempotent,
                          "expected_effects": 2 if window == "after-effect-before-checkpoint" and not idempotent else 1,
                          "expected": "Checkpointed task completes; external effects follow stated failure-window oracle"})
    for variation in ("unrelated-task", "other-scope"):
        cases.append({"id": "false-conflict-" + variation, "kind": "false_conflict", "variation": variation,
                      "expected": "Global CAS rejects unchanged task view after unrelated write; refreshing permits progress"})
    for variation in ("same-id-other-scope", "different-id-same-scope"):
        cases.append({"id": "isolation-" + variation, "kind": "isolation", "variation": variation,
                      "expected": "Tasks retain distinct ownership/progress; completing one does not alter the other"})
    return cases


def write(path, value):
    path.write_text(json.dumps(value, indent=2) + "\n")


def frozen_sources():
    names = ["src/attachable_memory/store.py", "src/attachable_memory/workflow.py", "experiments/run_handoff.py"]
    return {name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest() for name in names}


def run_case(case, arm, directory):
    directory.mkdir()
    current = directory / ("memory.nmem" if arm == "nmem" else "transcript.jsonl")
    sink = directory / "simulated-external-effects.jsonl"
    process_receipts = []

    def run(actions, label, *, owner="worker-a", scope="team", task_id="task", expected_code=0, **extra):
        request = {"arm": arm, "file": str(current), "sink": str(sink), "owner": owner, "scope": scope,
                   "task_id": task_id, "instance_id": f"fixed-study:{case['id']}:{arm}:{scope}:{task_id}",
                   "idempotent": case.get("idempotent", True), "actions": actions, **extra}
        result = subprocess.run([sys.executable, "-S", str(Path(__file__).resolve()), "--worker"],
                                input=canonical(request), text=True, capture_output=True)
        rows = [json.loads(line) for line in result.stdout.splitlines()]
        process_receipts.append({"stage": label, "exit_code": result.returncode, "events": rows})
        if result.returncode != expected_code:
            raise AssertionError(f"{case['id']}/{arm}/{label}: exit {result.returncode}, stderr={result.stderr}, rows={rows}")
        return rows[-1]

    def effects():
        return [] if not sink.exists() else [json.loads(line) for line in sink.read_text().splitlines()]

    def initial(steps, prefix=(), **kwargs):
        return run([{"op": "create", "steps": steps}, {"op": "claim"}, *prefix], "initial", **kwargs)

    checks = {}
    kind = case["kind"]
    if kind in {"resume", "handoff"}:
        before = initial(case["steps"], case["prefix"])
        if kind == "handoff":
            original = current
            destination = directory / ("transferred.nmem" if arm == "nmem" else "transferred.jsonl")
            run([{"op": "export"}], "export", destination=str(destination))
            original_bytes = original.read_bytes()
            current = destination
            moved = run([{"op": "handoff", "new_owner": "worker-b"}], "handoff")
            checks["epoch_advanced"] = moved["view"]["state"]["epoch"] == before["view"]["state"]["epoch"] + 1
            final = run([{"op": "finish"}], "resume-copy", owner="worker-b")
            checks["original_copy_unchanged"] = original.read_bytes() == original_bytes
        else:
            final = run([{"op": "finish"}], "resume")
        checks["complete"] = final["view"]["state"]["status"] == "done"
        checks["checkpoint_prefix_preserved"] = (final["view"]["state"]["completed"][:len(before["view"]["state"]["completed"])]
                                                 == before["view"]["state"]["completed"])
        checks["one_receipt_per_step"] = len(final["view"]["state"]["completed"]) == len(case["steps"])
        checks["effects_match_plan"] = len(effects()) == sum(step["kind"] == "external" for step in case["steps"])
    elif kind == "stale":
        transition = case["transition"]
        if transition == "claim":
            old = run([{"op": "create", "steps": local(2)}], "create")
            latest = run([{"op": "claim"}], "claim-winner")
            stale_action = {"op": "claim", "view": old["view"]}
            rejected = run([stale_action], "stale-claim", owner="worker-b", expected_code=2)
        else:
            prefix = [{"op": "local"}, {"op": "prepare"}] if transition == "effect-acknowledgement" else []
            old = initial(MIXED if prefix else local(2), prefix)
            if transition == "local-checkpoint":
                latest = run([{"op": "local"}], "checkpoint-winner")
                stale_action = {"op": "local", "view": old["view"], "result": "stale-result"}
            else:
                latest = run([{"op": "handoff", "new_owner": "worker-b"}], "handoff-winner")
                stale_action = {"op": "handoff", "new_owner": "worker-c", "view": old["view"]}
                if transition == "effect-acknowledgement":
                    stale_action = {"op": "ack", "view": old["view"], "receipt": {
                        "idempotency_key": old["view"]["state"]["pending_effect"]["idempotency_key"], "effect_id": "simulated-stale"}}
            rejected = run([stale_action], "stale-transition", expected_code=2)
        checks["stale_revision_rejected"] = rejected.get("error_type") == "StaleRevisionError"
        checks["winner_state_preserved"] = rejected["view"] == latest["view"]
        final = run([{"op": "finish"}], "finish-current-owner", owner=latest["view"]["state"]["owner"])
        checks["complete"] = final["view"]["state"]["status"] == "done"
    elif kind == "effect_window":
        initial([EXTERNAL], [{"op": "prepare"}])
        actions = []
        if case["window"] != "before-effect":
            actions.append({"op": "effect"})
        if case["window"] == "after-checkpoint":
            actions.append({"op": "ack"})
        run([*actions, {"op": "crash", "label": case["window"]}], "injected-abrupt-exit", expected_code=73)
        final = run([{"op": "finish"}], "resume-after-crash")
        checks["complete"] = final["view"]["state"]["status"] == "done"
        checks["effect_count_matches_oracle"] = len(effects()) == case["expected_effects"]
        checks["only_one_workflow_checkpoint"] = len(final["view"]["state"]["completed"]) == 1
    elif kind == "false_conflict":
        old = initial(local(1))
        scope = "other-team" if case["variation"] == "other-scope" else "team"
        task_id = "task" if scope != "team" else "unrelated"
        run([{"op": "create", "steps": local(1)}], "unrelated-write", scope=scope, task_id=task_id)
        rejected = run([{"op": "local", "view": old["view"]}], "false-conflict", expected_code=2)
        checks["false_conflict_observed"] = rejected.get("error_type") == "StaleRevisionError"
        checks["task_was_unchanged"] = rejected["view"]["state"] == old["view"]["state"]
        final = run([{"op": "finish"}], "refresh-and-finish")
        checks["refresh_recovers"] = final["view"]["state"]["status"] == "done"
    elif kind == "isolation":
        first = initial(local(1))
        scope = "other-team" if case["variation"] == "same-id-other-scope" else "team"
        task_id = "task" if scope != "team" else "second-task"
        second = initial(local(2), owner="worker-b", scope=scope, task_id=task_id)
        final = run([{"op": "finish"}], "finish-first")
        untouched = run([{"op": "read"}], "read-second", owner="worker-b", scope=scope, task_id=task_id)
        checks["second_unchanged"] = untouched["view"]["state"] == second["view"]["state"]
        other_done = run([{"op": "finish"}], "finish-second", owner="worker-b", scope=scope, task_id=task_id)
        checks["both_complete"] = final["view"]["state"]["status"] == other_done["view"]["state"]["status"] == "done"
        checks["distinct_instances"] = first["view"]["state"]["instance_id"] != second["view"]["state"]["instance_id"]
    else:
        raise ValueError(kind)
    pids = [receipt["events"][0]["pid"] for receipt in process_receipts]
    checks["distinct_processes"] = len(set(pids)) == len(pids)
    return {"case": case["id"], "kind": kind, "arm": arm, "checks": checks,
            "all_protocol_checks_met": all(checks.values()), "process_count": len(pids),
            "final_memory_file_bytes": current.stat().st_size,
            "applied_external_effects": len(effects()), "effect_sink_entries": effects(),
            "external_effect_exactly_once_observed": len(effects()) == 1 if kind == "effect_window" else None,
            "process_receipts": process_receipts}


def volatile_controls(directory):
    rows = []
    for label, steps, prefix, restart in [
        ("same-process-control", local(2), [{"op": "finish"}], False),
        ("restart-after-claim", local(2), [], True),
        ("restart-after-local-checkpoint", local(2), [{"op": "local"}], True),
        ("restart-after-effect-preparation", [EXTERNAL], [{"op": "prepare"}], True),
    ]:
        base = {"arm": "volatile", "file": str(directory / "unused"), "sink": str(directory / "unused-effects"),
                "instance_id": "fixed-volatile:" + label,
                "actions": [{"op": "create", "steps": steps}, {"op": "claim"}, *prefix]}
        first = subprocess.run([sys.executable, "-S", str(Path(__file__).resolve()), "--worker"],
                               input=canonical(base), text=True, capture_output=True, check=True)
        events = [json.loads(line) for line in first.stdout.splitlines()]
        final = events[-1]
        if restart:
            second = subprocess.run([sys.executable, "-S", str(Path(__file__).resolve()), "--worker"],
                                    input=canonical({**base, "actions": [{"op": "read"}]}), text=True, capture_output=True)
            events += [json.loads(line) for line in second.stdout.splitlines()]
            final = events[-1]
            passed = second.returncode == 2 and final["error_type"] == "TaskNotFoundError"
        else:
            passed = final["view"]["state"]["status"] == "done"
        rows.append({"case": label, "restart": restart, "all_protocol_checks_met": passed,
                     "state_available_after_boundary": final["view"] is not None, "events": events})
    return rows


def orchestrate(output):
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    cases, hashes = scenarios(), frozen_sources()
    protocol = {"schema": "handoff-study-v1", "declared_date": "2026-12-27", "source_sha256": hashes,
                "cpu_only": True, "llm_calls": 0, "durable_arms": ["nmem", "transcript"],
                "scenario_count_per_durable_arm": len(cases), "scenarios": cases,
                "volatile_controls": ["same-process-control", "restart-after-claim",
                                      "restart-after-local-checkpoint", "restart-after-effect-preparation"],
                "baseline": "Append-only JSONL with whole-state replay, flock, fsync and the identical global CAS/state machine",
                "failure_injection": "os._exit(73) after committed prepare, after committed local effect before checkpoint, or after committed checkpoint",
                "external_service": "Separate fsynced local JSONL sink; idempotency on/off is downstream behavior, not a database guarantee",
                "measures": ["ordered completion", "state continuity", "stale rejection", "unchanged export source",
                             "number of applied external effects", "global false conflicts", "scope isolation"],
                "excluded": ["LLM reasoning", "production agents", "distributed hosts", "power failure",
                             "mid-transaction corruption", "performance benchmarking", "security authorization"],
                "stopping_rule": "Run every declared case once for both durable arms and all volatile controls; keep negative outcomes"}
    write(output / "protocol.json", protocol)
    protocol_hash = hashlib.sha256((output / "protocol.json").read_bytes()).hexdigest()
    results = []
    with tempfile.TemporaryDirectory(prefix="nmem-handoff-") as temp:
        directory = Path(temp)
        for case in cases:
            for arm in protocol["durable_arms"]:
                result = run_case(case, arm, directory / f"{case['id']}-{arm}")
                results.append(result)
                write(output / "receipts.json", {"protocol_sha256": protocol_hash, "cases": results})
                print(f"{case['id']} {arm}: protocol checks={result['all_protocol_checks_met']}", flush=True)
        volatile = volatile_controls(directory)
    final_hashes = frozen_sources()
    summary = {"schema": "handoff-study-v1", "protocol_sha256": protocol_hash,
               "source_hashes_unchanged": hashes == final_hashes, "source_sha256_after": final_hashes,
               "durable_arms": {}, "volatile": {"controls": len(volatile), "receipts": volatile},
               "interpretation": [
                   "Durable scoped JSON/CAS resumes simulated work across actual process exits and file export.",
                   "A correctly synchronized append-only transcript can provide the same correctness guarantees here.",
                   "The nmem format adds a common portable facts/artifacts container; this study does not show workflow novelty over ordinary SQLite.",
                   "External effect plus checkpoint is not atomic: retry duplicates the effect without downstream idempotency.",
                   "Global revisions safely reject stale writes but also reject unaffected tasks after unrelated writes.",
                   "Fixed failure injections are functional tests, not estimates of real-world reliability or LLM capability."]}
    for arm in protocol["durable_arms"]:
        selected = [row for row in results if row["arm"] == arm]
        by_kind = {}
        for kind in sorted({row["kind"] for row in selected}):
            subset = [row for row in selected if row["kind"] == kind]
            by_kind[kind] = {"cases": len(subset), "protocol_oracles_met": sum(row["all_protocol_checks_met"] for row in subset)}
        summary["durable_arms"][arm] = {
            "cases": len(selected), "protocol_oracles_met": sum(row["all_protocol_checks_met"] for row in selected),
            "by_kind": by_kind, "processes_launched": sum(row["process_count"] for row in selected),
            "duplicate_effect_cases": [row["case"] for row in selected if row["kind"] == "effect_window" and row["applied_external_effects"] > 1],
            "unrelated_write_conflicts_observed": sum(row["checks"].get("false_conflict_observed", False) for row in selected),
            "idempotent_effect_window_cases": [{"case": row["case"], "applied_effects": row["applied_external_effects"]}
                                              for row in selected if row["kind"] == "effect_window" and row["case"].endswith("-idempotent")]}
    summary["all_declared_checks_met"] = (hashes == final_hashes and all(row["all_protocol_checks_met"] for row in results + volatile))
    write(output / "summary.json", summary)
    print(json.dumps(summary["durable_arms"], indent=2))
    if not summary["all_declared_checks_met"]:
        raise SystemExit("Declared checks failed; retain and inspect receipts")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--output")
    args = parser.parse_args()
    if args.worker:
        raise SystemExit(worker(json.load(sys.stdin)))
    if not args.output:
        parser.error("--output is required")
    orchestrate(args.output)
