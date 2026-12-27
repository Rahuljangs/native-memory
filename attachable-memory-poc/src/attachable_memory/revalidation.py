"""Scoped procedure-validation receipts stored in a portable .nmem file.

This module does not execute stored code, discover dependencies, or prove
semantic compatibility. A host supplies observed dependencies and executable
probe observations. Receipts are disposable artifacts bound to procedure,
environment, validation policy and explicit input scope.
"""
from copy import deepcopy
import hashlib
import json

from .store import MemoryFile, StaleRevisionError


SCOPE = "procedure-revalidation-v1"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def _name(value):
    if not isinstance(value, str) or not value:
        raise ValueError("Identifiers must be nonempty strings")
    return value


class ProcedureMemory:
    """Host API over existing MemoryFile transactions; no new file-format version.

    Input scopes and probe banks are explicit host policy, not inferred proof.
    File access is trusted. Concurrent mutations reject stale receipt writes.
    """

    def __init__(self, memory: MemoryFile):
        self.memory = memory

    def _put_changed(self, key, value):
        _, view = self.memory.view_snapshot(scope=SCOPE, keys=[key])
        if view["records"] and canonical(view["records"][0]["value"]) == canonical(value):
            return self.memory.revision
        # A concurrent writer may change this record after the read. put itself
        # is atomic; no multi-writer compare-and-set guarantee is claimed here.
        return self.memory.put(key, value, scope=SCOPE, source="host-observed")

    def set_environment(self, package, fingerprint):
        _name(package)
        if not isinstance(fingerprint, dict) or not fingerprint:
            raise ValueError("An environment fingerprint must be a nonempty JSON object")
        canonical(fingerprint)
        return self._put_changed("environment:" + package, fingerprint)

    def install(self, procedure_id, document, observed_packages):
        _name(procedure_id)
        if not isinstance(document, dict) or not document:
            raise ValueError("A procedure document must be a nonempty JSON object")
        if not isinstance(observed_packages, (list, tuple)) or not observed_packages:
            raise ValueError("Explicit observed package dependencies are required")
        packages = sorted({_name(p) for p in observed_packages})
        value = {"id": procedure_id, "document": document, "observed_packages": packages,
                 "document_sha256": digest(document)}
        return self._put_changed("procedure:" + procedure_id, value)

    def capture(self, procedure_id, *, input_scope, validator):
        """Capture procedure and observed environment bindings consistently."""
        key = "procedure:" + _name(procedure_id)
        _name(validator)
        if not isinstance(input_scope, dict) or not input_scope:
            raise ValueError("A nonempty explicit input scope is required")
        canonical(input_scope)
        keys = [key]
        for _ in range(4):
            revision, dependencies = self.memory.view_snapshot(scope=SCOPE, keys=keys)
            records = {r["key"]: r["value"] for r in dependencies["records"]}
            if key not in records:
                raise KeyError(procedure_id)
            procedure = records[key]
            required = sorted([key] + ["environment:" + p for p in procedure["observed_packages"]])
            if sorted(keys) != required:
                keys = required
                continue
            if dependencies["missing"]:
                raise ValueError("Current environment is missing an observed package")
            return {"procedure_id": procedure_id, "procedure": deepcopy(procedure),
                    "environments": {p: deepcopy(records["environment:"+p]) for p in procedure["observed_packages"]},
                    "revision": revision, "dependencies": dependencies,
                    "input_scope": deepcopy(input_scope), "validator": validator,
                    "artifact_key": "validation:" + digest({"procedure_id": procedure_id,
                        "input_scope": input_scope, "validator": validator})}
        raise StaleRevisionError("Procedure dependency membership kept changing during capture")

    def record(self, ticket, probes):
        """Persist actual observations against a captured environment.

        expected is an old successful observation, not a downstream gold label.
        Every supplied probe is retained; an error or mismatch rejects reuse.
        """
        if not isinstance(probes, list) or not probes:
            raise ValueError("At least one executed probe is required")
        seen = set()
        normalized = []
        for probe in probes:
            if not isinstance(probe, dict) or set(probe) != {"id", "input", "expected", "observation"}:
                raise ValueError("Probe must contain id, input, expected and observation only")
            identifier = _name(probe["id"])
            if identifier in seen:
                raise ValueError("Duplicate probe ID")
            seen.add(identifier)
            observation = probe["observation"]
            if not isinstance(observation, dict) or type(observation.get("accepted")) is not bool:
                raise ValueError("Probe observation requires accepted boolean")
            if observation["accepted"] and "result" not in observation:
                raise ValueError("Accepted probe observation requires an explicit result")
            matched = observation["accepted"] and canonical(observation.get("result")) == canonical(probe["expected"])
            normalized.append({**deepcopy(probe), "matches_old_observation": matched})
        receipt = {"schema": "scoped-procedure-validation-v1", "procedure_id": ticket["procedure_id"],
                   "procedure_sha256": ticket["procedure"]["document_sha256"],
                   "environments": ticket["environments"], "input_scope": ticket["input_scope"],
                   "validator": ticket["validator"], "probes": normalized,
                   "reuse": all(p["matches_old_observation"] for p in normalized),
                   "claim": "Observed probe compatibility within host-declared scope; not a semantic proof"}
        admitted = self.memory.put_view_artifact(ticket["artifact_key"], canonical(receipt).encode(),
            {"receipt_type": "procedure-validation"}, ticket["dependencies"],
            max_entries=1024, max_bytes=32*1024**2)
        if not admitted:
            raise RuntimeError("Validation receipt exceeded artifact retention budget")
        return receipt

    def lookup(self, ticket):
        result = self.memory.get_view_artifact(ticket["artifact_key"], ticket["dependencies"])
        if result is None:
            return None
        receipt = json.loads(result["payload"])
        if (receipt.get("schema") != "scoped-procedure-validation-v1"
                or receipt.get("procedure_id") != ticket["procedure_id"]
                or receipt.get("procedure_sha256") != ticket["procedure"]["document_sha256"]
                or receipt.get("input_scope") != ticket["input_scope"]
                or receipt.get("validator") != ticket["validator"]
                or receipt.get("environments") != ticket["environments"]):
            raise ValueError("Validation receipt does not match the requested scope")
        return receipt
