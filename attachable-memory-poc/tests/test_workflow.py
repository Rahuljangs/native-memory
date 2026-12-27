"""State-machine tests; separate-process failure evidence is in run_handoff.py."""
from pathlib import Path
import tempfile
import unittest

from attachable_memory import MemoryFile, StaleRevisionError
from attachable_memory.workflow import InvalidTransitionError, TaskNotFoundError, TaskWorkflow


STEPS = [{"name": "prepare", "kind": "local"}, {"name": "publish", "kind": "external"}]


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "tasks.nmem"
        self.memory = MemoryFile(self.path)
        self.addCleanup(self.memory.close)
        self.flow = TaskWorkflow(self.memory, scope="team-a")

    def active(self):
        created = self.flow.create("task", STEPS)
        claimed = self.flow.claim(created, "worker-a")
        self.assertEqual(created.state["status"], "ready")
        return claimed

    def pending(self):
        view = self.flow.complete_local(self.active(), "worker-a", "prepare", {"prepared": True})
        return self.flow.prepare_effect(view, "worker-a", "publish", {"message": "fixture"})

    def test_complete_ordered_workflow_with_effect_receipt(self):
        pending = self.pending()
        key = pending.state["pending_effect"]["idempotency_key"]
        done = self.flow.acknowledge_effect(pending, "worker-a", {"idempotency_key": key, "effect_id": 1})
        self.assertEqual(done.state["status"], "done")
        self.assertEqual(done.state["cursor"], 2)
        self.assertIsNone(done.state["owner"])
        self.assertEqual([r["name"] for r in done.state["completed"]], ["prepare", "publish"])
        self.assertIsNone(done.state["pending_effect"])
        with self.assertRaises(InvalidTransitionError):
            self.flow.claim(done, "worker-b")

    def test_pending_handoff_retains_idempotency_binding_and_rejects_old_owner(self):
        pending = self.pending()
        handed = self.flow.handoff(pending, "worker-a", "worker-b")
        self.assertEqual(handed.state["pending_effect"], pending.state["pending_effect"])
        self.assertEqual(handed.state["epoch"], pending.state["epoch"] + 1)
        receipt = {"idempotency_key": handed.state["pending_effect"]["idempotency_key"]}
        with self.assertRaises(StaleRevisionError):
            self.flow.acknowledge_effect(pending, "worker-a", receipt)
        with self.assertRaises(InvalidTransitionError):
            self.flow.acknowledge_effect(handed, "worker-a", receipt)
        self.assertEqual(self.flow.acknowledge_effect(handed, "worker-b", receipt).state["status"], "done")

    def test_competing_claims_and_stale_checkpoints_are_rejected(self):
        ready = self.flow.create("task", STEPS)
        claimed = self.flow.claim(ready, "worker-a")
        with self.assertRaises(StaleRevisionError):
            self.flow.claim(ready, "worker-b")
        advanced = self.flow.complete_local(claimed, "worker-a", "prepare", 1)
        with self.assertRaises(StaleRevisionError):
            self.flow.complete_local(claimed, "worker-a", "prepare", 2)
        self.assertEqual(self.flow.read("task"), advanced)

    def test_wrong_order_kind_owner_and_receipt_cannot_advance(self):
        view = self.active()
        original_revision = self.memory.revision
        actions = [lambda: self.flow.complete_local(view, "worker-b", "prepare", {}),
                   lambda: self.flow.complete_local(view, "worker-a", "publish", {}),
                   lambda: self.flow.prepare_effect(view, "worker-a", "prepare", {}),
                   lambda: self.flow.acknowledge_effect(view, "worker-a", {}),
                   lambda: self.flow.handoff(view, "worker-a", "worker-a")]
        for action in actions:
            with self.assertRaises(InvalidTransitionError):
                action()
        self.assertEqual(self.memory.revision, original_revision)
        view = self.flow.complete_local(view, "worker-a", "prepare", {})
        view = self.flow.prepare_effect(view, "worker-a", "publish", {})
        with self.assertRaises(InvalidTransitionError):
            self.flow.acknowledge_effect(view, "worker-a", {"idempotency_key": "wrong"})

    def test_export_reopen_resumes_independently(self):
        pending = self.pending()
        exported_path = self.path.with_name("handoff.nmem")
        self.memory.export(exported_path, include_artifacts=False)
        with MemoryFile(exported_path) as reopened:
            flow = TaskWorkflow(reopened, scope="team-a")
            restored = flow.read("task")
            self.assertEqual(restored, pending)
            restored = flow.handoff(restored, "worker-a", "worker-b")
            done = flow.acknowledge_effect(restored, "worker-b", {
                "idempotency_key": restored.state["pending_effect"]["idempotency_key"]})
            self.assertEqual(done.state["status"], "done")
        self.assertEqual(self.flow.read("task"), pending)

    def test_other_scope_write_is_safe_but_causes_global_false_conflict(self):
        view = self.active()
        other = TaskWorkflow(self.memory, scope="team-b")
        other.create("task", STEPS)
        with self.assertRaises(StaleRevisionError):
            self.flow.complete_local(view, "worker-a", "prepare", {})
        refreshed = self.flow.read("task")
        self.assertEqual(refreshed.state, view.state)
        self.assertEqual(self.flow.complete_local(refreshed, "worker-a", "prepare", {}).state["cursor"], 1)
        self.assertEqual(other.read("task").state["status"], "ready")

    def test_invalid_plans_duplicate_ids_and_missing_tasks(self):
        for steps in ([], [{"name": "a", "kind": "unknown"}],
                      [{"name": "a", "kind": "local"}, {"name": "a", "kind": "local"}],
                      [{"name": "a", "kind": "local", "extra": True}]):
            with self.assertRaises(ValueError):
                self.flow.create("task", steps)
        with self.assertRaises(TaskNotFoundError):
            self.flow.read("missing")
        self.flow.create("task", STEPS)
        with self.assertRaises(InvalidTransitionError):
            self.flow.create("task", STEPS)

    def test_new_instances_get_distinct_effect_keys(self):
        keys = []
        for task in ("first", "second"):
            view = self.flow.create(task, [{"name": "publish", "kind": "external"}])
            view = self.flow.claim(view, "worker-a")
            view = self.flow.prepare_effect(view, "worker-a", "publish", {})
            keys.append(view.state["pending_effect"]["idempotency_key"])
        self.assertNotEqual(keys[0], keys[1])


if __name__ == "__main__":
    unittest.main()
