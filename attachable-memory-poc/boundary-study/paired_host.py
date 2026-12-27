"""Two-pass host replay using real .nmem and persisted JSON control files.

The selector supplies the consumed probe sequence. Only the callback for
an admitted execution can access a recorded downstream observation. The
JSON control receives the same observation and computes its own marker
from its persisted records. It models a single writer with no eviction.
"""
from copy import deepcopy
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "revalidation-study"))
from probe_cache_control import Pair
from attachable_memory.retirement import RetiringProcedureMemory
from attachable_memory.revalidation import SCOPE, canonical, digest
from attachable_memory.store import VIEW_DEPENDENCY_SCHEMA


def _json_binding(control, ticket):
    """Reconstruct the host's declared dependency snapshot from JSON alone."""
    keys = sorted(ticket["versions"])
    records = control.state["records"]
    return {
        "schema": VIEW_DEPENDENCY_SCHEMA, "scope": SCOPE, "keys": keys,
        "records": [{"key": key, "value": records[key]["value"],
                     "source": "host-observed", "scope": SCOPE,
                     "record_revision": records[key]["revision"]} for key in keys],
        "missing": [], "scope_revision": None,
    }


def _json_reject(control, ticket, dependencies):
    original = control.lookup(ticket)
    if original is None or not original["reuse"]:
        raise ValueError("JSON control attempted retirement without an active receipt")
    marker = {
        "schema": "scoped-procedure-retirement-v1",
        "procedure_id": ticket["procedure_id"],
        "procedure_sha256": ticket["procedure"]["document_sha256"],
        "environments": ticket["environments"],
        "input_scope": ticket["input_scope"],
        "validator": ticket["validator"],
        "dependencies_sha256": digest(dependencies),
        "retired_receipt_sha256": digest(original),
        "reuse": False, "retired": True, "reason": "rejected",
    }
    # JSON has no automatic eviction. Replace the persisted version-bound
    # receipt with the negative, then use its ordinary lookup after reopening.
    control.state["receipts"][ticket["artifact_key"]]["receipt"] = marker
    control._save()


def _lookup(pair, tickets):
    native = pair.native.lookup(tickets[0])
    control = pair.json.lookup(tickets[1])
    if native is None or canonical(native) != canonical(control):
        raise ValueError("Missing receipt or JSON disagreement")
    return native


def _request(pair, tickets, case, phase, auto):
    receipt = _lookup(pair, tickets)
    binding = _json_binding(pair.json, tickets[1])
    if canonical(binding) != canonical(tickets[0]["dependencies"]):
        raise ValueError("Host dependency mismatch")

    def operation():
        # No reads of rejected queries or superseded downstream observations.
        observed = case[phase]
        if (not isinstance(observed, dict) or type(observed.get("accepted")) is not bool
                or (observed["accepted"] and "result" not in observed)):
            raise ValueError("Malformed raw observation")
        return deepcopy(observed)

    if auto:
        observed = pair.native.execute(tickets[0], operation)
    else:
        observed = operation() if receipt["reuse"] else None
    if (observed is not None) != receipt["reuse"]:
        raise ValueError("Unexpected callback admission")
    if auto and observed is not None and not observed["accepted"]:
        _json_reject(pair.json, tickets[1], binding)
    final = _lookup(pair, tickets)
    return receipt, observed, final


def _open(directory):
    pair = Pair(directory)
    pair.native = RetiringProcedureMemory(pair.memory)
    return pair


def run_host(directory: Path, *, family: str, procedure_id: str, environment: dict,
             document: dict, validator: str, cases: list, auto: bool):
    """Return aligned query rows, pre-repeat control payloads and file/cache costs."""
    if not __debug__:
        raise RuntimeError("Pair requires assertions enabled for cache parity checks")
    directory = Path(directory)
    if any((directory / name).exists() for name in ("memory.nmem", "control.json")):
        raise FileExistsError("Host replay requires new files")
    scopes = [{"schema": "boundary-query-v1", "query_sha256": digest(c["query"])}
              for c in cases]
    if len({s["query_sha256"] for s in scopes}) != len(scopes):
        raise ValueError("The first pass requires distinct queries")
    rows, controls = [], []
    stats = {"cache_lookups": 0, "cache_puts": 0}
    pair = _open(directory)
    try:
        pair.environment(family, environment)
        pair.install(procedure_id, document, [family])
        for case, scope in zip(cases, scopes, strict=True):
            tickets = pair.capture(procedure_id, scope, validator)
            probes = []
            acquisitions = 0
            for probe in case["probes"]:
                _, cached = pair.get(tickets, probe["input"])
                stats["cache_lookups"] += 1
                if cached is None:
                    cached = pair.put(tickets, probe["input"], probe["observation"])
                    stats["cache_puts"] += 1
                    acquisitions += 1
                probes.append({"id": probe["id"], "input": probe["input"],
                               "expected": probe["expected"],
                               "observation": cached["observation"]})
            recorded = pair.record(tickets, probes)
            receipt, first, final = _request(pair, tickets, case, "first", auto)
            if canonical(receipt) != canonical(recorded):
                raise ValueError("Initial receipt changed before admission")
            rows.append({"first": first, "receipt_sha256": digest(recorded),
                         "reopened_sha256": digest(final), "acquisitions": acquisitions})
    finally:
        pair.close()

    # A fresh Pair reconstructs both runtimes solely from the two closed files.
    pair = _open(directory)
    try:
        for row, case, scope in zip(rows, cases, scopes, strict=True):
            tickets = pair.capture(procedure_id, scope, validator)
            receipt, repeated, final = _request(pair, tickets, case, "repeat", auto)
            if digest(receipt) != row["reopened_sha256"]:
                raise ValueError("Persisted receipt changed across reopen")
            row.update(repeat=repeated, retired=receipt.get("retired", False),
                       final_retired=final.get("retired", False), json_match=True)
            controls.append({
                "id": digest([family, procedure_id, environment, digest(document),
                              validator, scope, auto]),
                "payload": receipt,
                "dependencies_sha256": digest(tickets[0]["dependencies"]),
            })
    finally:
        pair.close()
    stats["nmem_bytes"] = (directory / "memory.nmem").stat().st_size
    stats["json_bytes"] = (directory / "control.json").stat().st_size
    return rows, controls, stats
