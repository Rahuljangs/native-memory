"""Replay explicit memory updates through actual Mem0 and LangGraph stores.

The routed candidate comparison isolates retention/filter policy. A separate
native semantic-retrieval diagnostic uses only the public family and request.
No language-model inference, hidden answers, or private source values are used.
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import socket
import tempfile
import time
from unittest.mock import patch

from baselines import LangGraphAdapter, Mem0Adapter, model_provenance
from fixtures import build_memories, calibration_tasks, canonical, public_manifest, public_task, tasks


POLICIES = ("raw", "whole", "components")
SYSTEMS = (("mem0", Mem0Adapter), ("langgraph", LangGraphAdapter))


def source_hashes() -> dict[str, str]:
    here = Path(__file__).resolve().parent
    return {name: hashlib.sha256((here / name).read_bytes()).hexdigest()
            for name in ("external_candidates.py", "baselines.py", "fixtures.py", "requirements.txt")}


def _exact(left, right) -> bool:
    return canonical(left) == canonical(right)


def _matches(dependencies, lookup) -> bool:
    # Dependencies in this fixture are explicit, present source bindings. A
    # deleted source returns None and therefore cannot satisfy an old binding.
    return (isinstance(dependencies, dict) and bool(dependencies)
            and all(isinstance(key, str) and isinstance(expected, dict)
                    and _exact(lookup(key), expected) for key, expected in dependencies.items()))


def application_candidate(note: dict | None, policy: str, lookup) -> dict | None:
    """Application logic shared across storage systems, never native policy."""
    if policy not in POLICIES:
        raise ValueError(f"Unknown policy: {policy}")
    if note is None:
        return None
    components = note["components"]
    if policy == "whole" and not _matches(note["depends_on"], lookup):
        return None
    if policy == "components":
        components = {name: component for name, component in components.items()
                      if _matches(component.get("depends_on"), lookup)}
    if not components:
        return None
    return deepcopy({"id": note["id"], "family": note["family"], "text": note["text"],
                     "components": components})


def json_reference(note: dict, manifest: dict, policy: str) -> dict | None:
    """Independent plain-JSON selection, for exact external-store parity."""
    selected = []
    for name, component in note["components"].items():
        invalid = [key for key, binding in component["depends_on"].items()
                   if key not in manifest or canonical(binding) != canonical(manifest[key])]
        if not invalid:
            selected.append(name)
    if policy == "raw":
        selected = list(note["components"])
    elif policy == "whole" and set(selected) != set(note["components"]):
        selected = []
    elif policy not in {"whole", "components"}:
        raise ValueError(policy)
    if not selected:
        return None
    return {"id": note["id"], "family": note["family"], "text": note["text"],
            "components": {name: deepcopy(note["components"][name]) for name in selected}}


def self_checks() -> dict:
    """Check independent retention/retirement semantics without fixture gold."""
    first = {"status": "present", "revision": 1, "digest": "one"}
    newer = {"status": "present", "revision": 2, "digest": "two"}
    note = {"id": "note", "family": "test", "text": "procedure",
            "depends_on": {"contract": first, "fact": first}, "components": {
                "procedure": {"depends_on": {"contract": first}, "code": "old-contract"},
                "parameters": {"depends_on": {"fact": first}, "value": "old-fact"}}}
    stable = {"contract": first, "fact": first, "irrelevant": newer}
    changed = {"contract": first, "fact": newer}
    deleted = {"contract": first}
    assert set(application_candidate(note, "components", stable.get)["components"]) == {"procedure", "parameters"}
    assert set(application_candidate(note, "components", changed.get)["components"]) == {"procedure"}
    assert set(application_candidate(note, "components", deleted.get)["components"]) == {"procedure"}
    assert application_candidate(note, "whole", changed.get) is None
    assert application_candidate(note, "whole", deleted.get) is None
    assert set(application_candidate(note, "raw", deleted.get)["components"]) == {"procedure", "parameters"}
    assert application_candidate(note, "components", {}.get) is None
    assert application_candidate(None, "raw", stable.get) is None
    assert not _matches({}, stable.get)
    assert not _matches({"fact": first}, {"fact": {**first, "revision": True}}.get)
    for manifest in (stable, changed, deleted, {}):
        for policy in POLICIES:
            assert _exact(application_candidate(note, policy, manifest.get), json_reference(note, manifest, policy))
    return {"passed": True, "covered": ["irrelevant change", "partial retirement", "deletion",
            "whole retirement", "raw retention", "all dependencies absent", "missing note", "strict JSON binding types"]}


@contextmanager
def block_network(attempts: list):
    def blocked(_socket, address):
        attempts.append(str(address))
        raise RuntimeError(f"Network access is prohibited during this local replay: {address}")
    with patch.object(socket.socket, "connect", blocked), patch.object(socket.socket, "connect_ex", blocked):
        yield


def run(output: Path) -> dict:
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite an existing receipt: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    frozen = source_hashes()
    build_cases = calibration_tasks()
    heldout_cases = tasks()
    notes = {note["family"]: note for note in build_memories()}
    base_manifests = {case["family"]: public_manifest(case) for case in build_cases}
    protocol = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(), "source_sha256": frozen,
        "calibration_cases": len(build_cases), "heldout_cases": len(heldout_cases),
        "systems": [name for name, _ in SYSTEMS], "policies": list(POLICIES),
        "model_calls": 0, "procedure_origin": "identical explicit notes verified on build inputs only",
        "candidate_route": "public family maps to its saved note key; actual adapter.get",
        "policy_implementation": "application exact-binding comparison, not a native Mem0 or LangGraph feature",
        "indexed_corpus": "three procedure notes and nine public source-binding records, minus explicit deletions",
        "updates": "reset all three families to base before every case, then real put/delete for the target family's differing public bindings",
        "semantic_query": "public_task.family + newline + public_task.request; no condition, oracle, or private snapshot",
        "diagnostic": "native top-3 search over all stored records; top-1 is its first returned record",
        "timing": {"read_seconds": "routed note read + dependency reads needed by that policy + filtering",
                   "update_seconds": "target put/delete events only; excludes base reset, setup, and subsequent verification",
                   "setup_reset_seconds": "recorded separately in case/storage receipts",
                   "scope": "single serial pass; no LLM or performance-significance claim"},
        "network": "socket connect and connect_ex blocked throughout task replay",
    }
    pilot = output.with_name("external-candidates-pilot-family-reset.json")
    if pilot.exists():
        protocol["superseded_pilot"] = {"file": pilot.name, "sha256": hashlib.sha256(pilot.read_bytes()).hexdigest(),
            "reason": "The pilot reset only the target family; prior-family deletes could change the distractor corpus. This replay resets every family before each case."}
    failed = output.with_name("external-candidates-failed-reset-placement.json")
    if failed.exists():
        protocol["failed_replay"] = {"file": failed.name, "sha256": hashlib.sha256(failed.read_bytes()).hexdigest(),
            "reason": "A corrective edit placed the full reset in setup rather than the per-case loop; the full-corpus consistency assertion stopped the run. Corrected before this replay."}
    result = {"status": "running", "protocol": protocol, "checks": self_checks(), "rows": [],
              "case_receipts": [], "retrieval_diagnostics": [], "provenance": {}, "network_attempts": []}
    # Preserve the declared configuration before the first storage replay.
    output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    try:
        with block_network(result["network_attempts"]), tempfile.TemporaryDirectory(prefix="transfer-memory-") as temporary:
            for system, adapter_type in SYSTEMS:
                started = time.perf_counter()
                with adapter_type(Path(temporary) / system) as adapter:
                    for family, note in notes.items():
                        for key, binding in base_manifests[family].items():
                            adapter.put(key, binding)
                        adapter.put(note["id"], note)
                    result["provenance"][system] = {**adapter.provenance(), "setup_seconds": time.perf_counter() - started}
                    for task in build_cases + heldout_cases:
                        public = public_task(task)
                        family = public["family"]
                        note = notes[family]
                        target = public_manifest(task)
                        started = time.perf_counter()
                        for reset_family, reset_note in notes.items():
                            for key, binding in base_manifests[reset_family].items():
                                adapter.put(key, binding)
                            adapter.put(reset_note["id"], reset_note)
                        reset_seconds = time.perf_counter() - started
                        events = []
                        started = time.perf_counter()
                        for key, binding in target.items():
                            if binding["status"] == "missing":
                                removed = adapter.delete(key)
                                events.append({"operation": "delete", "key": key, "existed": removed})
                            elif not _exact(binding, base_manifests[family].get(key)):
                                adapter.put(key, binding)
                                events.append({"operation": "put", "key": key, "binding": binding})
                        update_seconds = time.perf_counter() - started

                        expected_stored = {key: binding for manifest in base_manifests.values()
                                           for key, binding in manifest.items()}
                        expected_stored.update({key: None if binding["status"] == "missing" else binding
                                                for key, binding in target.items()})
                        stored = {key: adapter.get(key) for key in expected_stored}
                        if not _exact(stored, expected_stored):
                            raise AssertionError(f"{system}: actual stored bindings disagree for {task['id']}")
                        if not _exact(adapter.get(note["id"]), note):
                            raise AssertionError(f"{system}: note was unexpectedly rewritten by source updates")
                        result["case_receipts"].append({"id": task["id"], "public_id": public["id"],
                            "split": task["split"], "system": system, "reset_seconds": reset_seconds,
                            "update_seconds": update_seconds, "events": events,
                            "stored_bindings_equal_target": True, "stored_note_unchanged": True})

                        for policy in POLICIES:
                            started = time.perf_counter()
                            candidate = application_candidate(adapter.get(note["id"]), policy, adapter.get)
                            read_seconds = time.perf_counter() - started
                            reference = json_reference(note, target, policy)
                            parity = _exact(candidate, reference)
                            row = {"id": task["id"], "public_id": public["id"], "split": task["split"],
                                   "system": system, "policy": policy, "memory": candidate,
                                   "read_seconds": read_seconds, "update_seconds": update_seconds,
                                   "json_reference_equal": parity}
                            result["rows"].append(row)
                            if not parity:
                                raise AssertionError(f"{system}/{policy}: JSON candidate mismatch for {task['id']}")

                        if task["split"] == "heldout":
                            query = public["family"] + "\n" + public["request"]
                            started = time.perf_counter()
                            hits = adapter.retrieve(query, limit=3)
                            retrieval_seconds = time.perf_counter() - started
                            keys = [hit["key"] for hit in hits]
                            result["retrieval_diagnostics"].append({"id": task["id"], "public_id": public["id"],
                                "system": system, "family": family, "query": query, "routed_note_key": note["id"],
                                "top1_hit": bool(keys) and keys[0] == note["id"], "top3_hit": note["id"] in keys,
                                "retrieval_seconds": retrieval_seconds,
                                "hits": [{"key": hit["key"], "backend_id": hit["backend_id"], "score": hit["score"]}
                                         for hit in hits]})

            result["provenance"]["models"] = model_provenance()
        if result["network_attempts"]:
            raise AssertionError("An external package attempted a network connection")
        if source_hashes() != frozen:
            raise AssertionError("A frozen source file changed during the replay")
        result["summary"] = {"candidate_rows": len(result["rows"]), "exact_json_matches": sum(row["json_reference_equal"] for row in result["rows"]),
            "case_replays": len(result["case_receipts"]), "semantic_diagnostic_rows": len(result["retrieval_diagnostics"]),
            "model_calls": 0, "source_hashes_unchanged": True,
            "native_retrieval": {name: {"cases": sum(row["system"] == name for row in result["retrieval_diagnostics"]),
                "top1_hits": sum(row["system"] == name and row["top1_hit"] for row in result["retrieval_diagnostics"]),
                "top3_hits": sum(row["system"] == name and row["top3_hit"] for row in result["retrieval_diagnostics"])}
                for name, _ in SYSTEMS}}
        result["status"] = "complete"
    except Exception as error:
        result["status"] = "failed"
        result["error"] = {"type": type(error).__name__, "message": str(error)}
        raise
    finally:
        result["finished_at_utc"] = datetime.now(timezone.utc).isoformat()
        output.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    receipt = run(args.output)
    print(json.dumps({"status": receipt["status"], "output": str(args.output), **receipt["summary"]}, indent=2))
