"""Failure-aware execution of trusted host callbacks over a .nmem file.

Ordinary procedure receipts are evictable. A downstream rejection is a durable
record for that procedure generation, declared environment, input scope and
validator. A new validator or a changed dependency starts a new scope for
validation. Old records remain in the file and consume space.

All callers using this policy must go through RetiringProcedureMemory. Plain
ProcedureMemory has its own artifact namespace and cannot enforce this policy.
Callbacks run outside the SQLite transaction. Concurrent executions can both
start before either reports failure, and a crash between execution and the
failure write can lose feedback. Host operations must tolerate this.
"""
from copy import deepcopy

from .revalidation import ProcedureMemory, SCOPE, canonical, digest
from .store import StaleRevisionError


class RetiringProcedureMemory(ProcedureMemory):
    """Keep a scoped refusal after an observed downstream failure."""

    def capture(self, procedure_id, *, input_scope, validator):
        ticket = super().capture(procedure_id, input_scope=input_scope, validator=validator)
        # The new dependency set is incompatible with the old artifact namespace.
        ticket["artifact_key"] = "guarded:" + ticket["artifact_key"]
        return ticket

    @staticmethod
    def _marker(ticket, receipt_hash, reason):
        return {
            "schema": "scoped-procedure-retirement-v1",
            "procedure_id": ticket["procedure_id"],
            "procedure_sha256": ticket["procedure"]["document_sha256"],
            "environments": ticket["environments"],
            "input_scope": ticket["input_scope"],
            "validator": ticket["validator"],
            "dependencies_sha256": digest(ticket["dependencies"]),
            "retired_receipt_sha256": receipt_hash,
            "reuse": False,
            "retired": True,
            "reason": reason,
        }

    def _binding(self, ticket):
        """Observe the marker and the original procedure bindings atomically."""
        base = ticket["dependencies"]
        key = "retirement:" + digest([ticket["artifact_key"], base])
        revision, view = self.memory.view_snapshot(scope=SCOPE, keys=[*base["keys"], key])
        # Check every original record revision, including changes that restored
        # an older value. Unrelated memory writes do not change this comparison.
        original = {**view, "keys": [k for k in view["keys"] if k != key]}
        for field in ("records", "missing"):
            original[field] = [item for item in view[field] if item["key"] != key]
        if canonical(original) != canonical(base):
            raise StaleRevisionError("Procedure or environment changed before feedback")
        marker = next((r for r in view["records"] if r["key"] == key), None)
        if marker is not None:
            value = marker["value"]
            if not isinstance(value, dict) or canonical(value) != canonical(
                    self._marker(ticket, value.get("retired_receipt_sha256"), value.get("reason"))):
                raise ValueError("Invalid procedure retirement record")
            return revision, key, None, value
        # The artifact now depends on the marker's absence. Writing feedback
        # invalidates it and rejects any concurrent stale probe publication.
        return revision, key, {**ticket, "dependencies": view}, None

    def lookup(self, ticket):
        _, _, bound, marker = self._binding(ticket)
        return marker if marker is not None else super().lookup(bound)

    def record(self, ticket, probes):
        """Fresh probes cannot revive an already failed scope."""
        _, _, bound, marker = self._binding(ticket)
        return marker if marker is not None else super().record(bound, probes)

    def _persist_failure(self, ticket, receipt, reason):
        # A valid in-flight invocation can outlive eviction of its receipt.
        # Persist that observation even if the artifact has since disappeared.
        marker = self._marker(ticket, digest(receipt), reason)
        for _ in range(8):
            revision, key, _, existing = self._binding(ticket)
            if existing is not None:
                return existing
            try:
                self.memory.compare_and_put(key, marker, expected_revision=revision,
                                            scope=SCOPE, source="host-execution")
                return marker
            except StaleRevisionError:
                # Recheck exact dependencies before retrying an unrelated edit.
                continue
        raise StaleRevisionError("Memory kept changing during failure retirement")

    def retire(self, ticket, reason):
        """Report a host-confirmed failure of an active receipt, e.g. a postcondition.

        Pass a short reason code safe to retain in the file and its history.
        This method does not infer whether an accepted output was correct.
        """
        if not isinstance(reason, str) or not reason.strip():
            raise ValueError("A nonempty failure reason is required")
        receipt = self.lookup(ticket)
        if receipt is not None and receipt.get("retired"):
            return receipt
        if receipt is None or not receipt["reuse"]:
            raise ValueError("Retirement requires a positive receipt")
        return self._persist_failure(ticket, receipt, reason)

    def execute(self, ticket, operation):
        """Run a zero-argument callback only for a positive stored receipt.

        Return None if blocked, otherwise return the host's observation. A
        rejected observation, malformed response or ordinary exception retires
        the receipt. Accepted results need an explicit result field. The host
        can report later postcondition failures separately with retire().
        """
        if not callable(operation):
            raise TypeError("Expected a callable host operation")
        ticket = deepcopy(ticket)
        receipt = self.lookup(ticket)
        if receipt is None or not receipt["reuse"]:
            return None
        try:
            observation = operation()
        except Exception as error:
            try:
                self._persist_failure(ticket, receipt, "exception")
            except Exception as feedback_error:
                raise error from feedback_error
            raise
        if (not isinstance(observation, dict)
                or type(observation.get("accepted")) is not bool
                or (observation["accepted"] and "result" not in observation)):
            self._persist_failure(ticket, receipt, "malformed_observation")
            raise ValueError("Expected accepted boolean and explicit result on success")
        if not observation["accepted"]:
            self._persist_failure(ticket, receipt, "rejected")
        return observation
