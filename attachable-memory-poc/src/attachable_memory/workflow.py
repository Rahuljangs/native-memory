"""Trusted-host workflow state stored as scoped JSON records in a MemoryFile.

This is a small state machine, not an agent framework or an exactly-once effect
executor. Every transition is a global-revision compare-and-swap. Ownership and
epochs reject mistaken stale callers; they are not authorization credentials.
An external effect and its acknowledgement are deliberately separate commits.
"""
from dataclasses import dataclass
import hashlib
import json
from typing import Any
from uuid import uuid4


SCHEMA = "attachable-memory-workflow-v1"


class InvalidTransitionError(ValueError):
    """The requested step, owner, or state transition is not valid."""


class TaskNotFoundError(KeyError):
    pass


@dataclass(frozen=True)
class TaskView:
    task_id: str
    scope: str
    revision: int
    state: dict[str, Any]


def _text(value, label):
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{label} must be nonempty text")
    return value


def _copy(value):
    return json.loads(json.dumps(value, sort_keys=True, allow_nan=False))


class TaskWorkflow:
    """Explicit checkpoint/resume over the store's public snapshot/CAS methods.

    Local work may also run more than once after a crash before its checkpoint.
    Effect idempotency keys are stable across retries/handoffs, but only a
    downstream service implementing those keys can deduplicate external work.
    """

    def __init__(self, memory, *, scope="workflow"):
        self.memory = memory
        self.scope = _text(scope, "scope")

    @staticmethod
    def _key(task_id):
        return "workflow/task/" + _text(task_id, "task_id")

    def read(self, task_id) -> TaskView:
        snapshot = self.memory.snapshot(scope=self.scope)
        key = self._key(task_id)
        for record in snapshot.records:
            if record["key"] == key:
                state = record["value"]
                if not isinstance(state, dict) or state.get("schema") != SCHEMA:
                    raise InvalidTransitionError("Unsupported task schema")
                return TaskView(task_id, self.scope, snapshot.revision, state)
        raise TaskNotFoundError(task_id)

    def create(self, task_id, steps, *, instance_id=None) -> TaskView:
        key = self._key(task_id)
        if not isinstance(steps, list) or not steps:
            raise ValueError("steps must be a nonempty list")
        names = []
        for step in steps:
            if not isinstance(step, dict) or set(step) != {"name", "kind"}:
                raise ValueError("each step needs exactly name and kind")
            names.append(_text(step["name"], "step name"))
            if step["kind"] not in {"local", "external"}:
                raise ValueError("step kind must be local or external")
        if len(set(names)) != len(names):
            raise ValueError("step names must be unique within a task")
        snapshot = self.memory.snapshot(scope=self.scope)
        if any(record["key"] == key for record in snapshot.records):
            raise InvalidTransitionError("Task already exists")
        state = {"schema": SCHEMA, "instance_id": _text(instance_id or uuid4().hex, "instance_id"),
                 "task_id": task_id, "steps": _copy(steps), "status": "ready", "owner": None,
                 "epoch": 0, "cursor": 0, "completed": [], "pending_effect": None}
        revision = self.memory.compare_and_put(key, state, expected_revision=snapshot.revision,
                                              source="workflow:create", scope=self.scope)
        return TaskView(task_id, self.scope, revision, state)

    def _state(self, view, *, owner=None, statuses=()):
        if view.scope != self.scope or view.state.get("task_id") != view.task_id:
            raise InvalidTransitionError("Task view belongs to another scope/task")
        if view.state.get("schema") != SCHEMA or view.state["status"] not in statuses:
            raise InvalidTransitionError("Transition is not allowed from this task state")
        if owner is not None and view.state["owner"] != _text(owner, "worker"):
            raise InvalidTransitionError("Worker does not own this task")
        return _copy(view.state)

    def _save(self, view, state, action):
        revision = self.memory.compare_and_put(self._key(view.task_id), state,
                                              expected_revision=view.revision,
                                              source="workflow:" + action, scope=self.scope)
        return TaskView(view.task_id, self.scope, revision, state)

    def claim(self, view, worker) -> TaskView:
        state = self._state(view, statuses=("ready",))
        state.update(status="running", owner=_text(worker, "worker"), epoch=state["epoch"] + 1)
        return self._save(view, state, "claim")

    def handoff(self, view, worker, new_worker) -> TaskView:
        state = self._state(view, owner=worker, statuses=("running", "effect_pending"))
        _text(new_worker, "new_worker")
        if new_worker == worker:
            raise InvalidTransitionError("Handoff must select a different worker")
        state.update(owner=new_worker, epoch=state["epoch"] + 1)
        return self._save(view, state, "handoff")

    @staticmethod
    def _step(state, name, kind):
        step = state["steps"][state["cursor"]]
        if step != {"name": name, "kind": kind}:
            raise InvalidTransitionError("Step is out of order or has the wrong kind")

    @staticmethod
    def _finish(state, receipt):
        step = state["steps"][state["cursor"]]
        state["completed"].append({**step, "receipt": _copy(receipt)})
        state["cursor"] += 1
        state["pending_effect"] = None
        state["status"] = "done" if state["cursor"] == len(state["steps"]) else "running"
        if state["status"] == "done":
            state["owner"] = None

    def complete_local(self, view, worker, step, result) -> TaskView:
        state = self._state(view, owner=worker, statuses=("running",))
        self._step(state, step, "local")
        self._finish(state, result)
        return self._save(view, state, "local_checkpoint")

    def prepare_effect(self, view, worker, step, payload) -> TaskView:
        state = self._state(view, owner=worker, statuses=("running",))
        self._step(state, step, "external")
        binding = [SCHEMA, self.scope, state["instance_id"], view.task_id, state["cursor"], step]
        key = hashlib.sha256(json.dumps(binding, separators=(",", ":")).encode()).hexdigest()
        state.update(status="effect_pending", pending_effect={"idempotency_key": key,
                     "step": step, "payload": _copy(payload)})
        return self._save(view, state, "prepare_effect")

    def acknowledge_effect(self, view, worker, receipt) -> TaskView:
        state = self._state(view, owner=worker, statuses=("effect_pending",))
        if not isinstance(receipt, dict) or receipt.get("idempotency_key") != state["pending_effect"]["idempotency_key"]:
            raise InvalidTransitionError("Receipt does not match the pending effect")
        self._finish(state, receipt)
        return self._save(view, state, "effect_checkpoint")
