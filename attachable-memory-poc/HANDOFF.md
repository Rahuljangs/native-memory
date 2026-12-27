# Durable task handoff experiment

This CPU-only experiment uses `.nmem` as a portable checkpoint container for
simulated workers. It makes no LLM calls and tests no agent reasoning. A small
state machine stores one versioned JSON task record per scope/task. Steps are
declared as local work or external effects; ownership, progress, effect intent,
and receipts survive process exit. Updates use the store's atomic global-revision
compare-and-swap. No SQLite table or file-format change is required.

## What ran

The fixed protocol was saved before execution, with hashes of the store, workflow
implementation, and runner. All three hashes remained unchanged through the run.
There were **24 scenarios for each of two durable arms**, with **80 actual Python
worker processes per arm**:

- Six restart/resume scenarios, including completed work and pending effects.
- Four file export/reopen handoffs to a different worker.
- Four stale claim/checkpoint/handoff/acknowledgement attempts.
- Six abrupt-exit cases: three effect/checkpoint boundaries, with and without
  downstream idempotency.
- Two unrelated-write conflicts and two task/scope isolation scenarios.

The baseline is a **properly synchronized append-only JSONL transcript**. It uses
the identical state machine and global CAS, an advisory POSIX file lock, `fsync`
after each event, and complete-state replay. It is not an unsynchronized or
deliberately broken transcript. Four additional controls use only volatile
process-local state: one continuity control and three restart boundaries.

## Results and limits

Both durable arms met all **24/24 declared scenario oracles**. This means the
observed behavior matched the protocol, including its negative predictions;
it does not mean every external action executed exactly once.

- Both resumed six workloads and completed four exported handoffs. All four
  stale transition attempts were rejected without replacing the winning state.
- A process killed **after the simulated external effect but before its
  checkpoint** applied the effect **twice** after retry when the sink did not
  deduplicate. With the same stable idempotency key and a deduplicating sink,
  that scenario applied the effect once. Both storage arms behaved identically.
- Both rejected **2/2 unrelated-write attempts** because the revision is global.
  The task itself had not changed; refreshing the view allowed progress.
- Volatile state completed the same-process control, but none of its three
  checkpointed states remained available in the new process.

The local effect sink is a separate fsynced file, not a real network service.
Failures use actual `os._exit(73)` at declared committed-operation boundaries.
These are deterministic functional cases, not estimates of production failure
rates. There is no power-loss, mid-transaction corruption, distributed-host,
latency, scale, or concurrent-agent intelligence benchmark.

**No correctness advantage over the synchronized transcript was established.**
Ordinary SQLite can provide the same task-state transactions. The `.nmem` benefit
demonstrated here is reuse of a common scoped records/history/export container;
it is not a novel workflow engine or evidence for a new memory architecture.

## API and safety boundaries

```python
from attachable_memory import MemoryFile
from attachable_memory.workflow import TaskWorkflow

with MemoryFile("tasks.nmem") as memory:
    flow = TaskWorkflow(memory, scope="team")
    task = flow.create("unique-task-id", [
        {"name": "prepare", "kind": "local"},
        {"name": "publish", "kind": "external"},
    ])
    task = flow.claim(task, "worker-a")
    task = flow.complete_local(task, "worker-a", "prepare", {"prepared": True})
    task = flow.prepare_effect(task, "worker-a", "publish", {"message": "example"})
    task = flow.handoff(task, "worker-a", "worker-b")
    # A new process reads flow.read("unique-task-id") and resumes worker-b's work.
    # The downstream effect must accept task.state["pending_effect"]["idempotency_key"].
    # Only after that effect returns its receipt may acknowledge_effect checkpoint it.
```

`TaskView` contains a point-in-time global revision. A stale transition raises
`StaleRevisionError`; read again and deliberately decide whether to retry. The
workflow never retries external work automatically. Its experiment runner does
so explicitly to expose the crash window.

Task ownership and epochs are coordination data, not authenticated permissions.
They reject stale **checkpoints**; they do not revoke in-flight external actions.
Scopes are namespaces, not access controls. Local work can also repeat after a
crash before its checkpoint. Copying a file does not stop its original worker:
the caller must coordinate which copy is active, or rely on a downstream system
that enforces fencing/idempotency. This experiment runs exported copies serially.
Explicit `instance_id` values must be unique for independent task instances;
the default generates a fresh ID. Retained task history is not secure deletion.

## Reproduce

From `attachable-memory-poc`, using Python 3.12:

```bash
PYTHONPATH=src python3.12 -S -m unittest discover -s tests -p test_workflow.py -v
python3.12 -S experiments/run_handoff.py --output runs/my-new-handoff-run
```

The output directory must not already exist. The runner creates the protocol
first and retains every scenario receipt. Working memory databases, transcript
files, and effect sinks live in temporary storage and are removed after the run.
No model weights, credentials, local paths, or tensor files are needed.

Recorded evidence: [protocol](runs/2026-12-27-handoff/protocol.json),
[process receipts](runs/2026-12-27-handoff/receipts.json), and
[summary](runs/2026-12-27-handoff/summary.json).
