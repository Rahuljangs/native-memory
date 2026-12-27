#!/usr/bin/env python3
"""Seed and query the pinned, actual SEPM core; CPU only, no inference.

JSON stdin: {notes: [...], tasks: [{id, public_task, manifest}],
             modes: ["whole", "components"]}. JSON stdout contains per-case
selected notes, actual native retrieval receipts, provenance and timings.
See SEPM_BASELINE.md for the explicitly disabled causal gate during seeding.
"""
from __future__ import annotations

import argparse
from copy import deepcopy
from dataclasses import asdict
import hashlib
from importlib import metadata
import json
from pathlib import Path
import platform
import sys
import tempfile
from time import perf_counter

from sepm import MemoryConfig, SEPMService
from sepm.models import (ProcedureGraph, ProcedureStep, ReproductionTrial,
                         SOPCandidate, SOPMetadata, Workspace)


PIN = "c26a545cf135d219a97340fbb7a139e0dba70a2e"
REPOSITORY = "https://github.com/cookieApril/SEPM"


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False)


def digest(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def condition(key, stamp):
    # Opaque digest preserves exact equality despite SEPM's casefolding of facts.
    return "source-binding:" + digest([key, stamp])


def facts_for(public_task, manifest):
    return {"task-family:" + digest(public_task["family"])} | {
        condition(key, stamp) for key, stamp in manifest.items()
        if stamp.get("status") == "present"
    }


def provenance():
    distribution = metadata.distribution("sepm")
    direct = json.loads(distribution.read_text("direct_url.json") or "{}")
    commit = direct.get("vcs_info", {}).get("commit_id")
    if commit != PIN:
        raise RuntimeError(f"Expected pinned SEPM {PIN}; installed provenance is {direct!r}")
    return {"system": "SEPM seeded native applicability baseline", "repository": REPOSITORY,
            "commit": commit, "package_version": distribution.version,
            "python": platform.python_version(), "pydantic": metadata.version("pydantic"),
            "embedder": "SEPM default HashingEmbedder (256-dimensional deterministic features)",
            "retrieval": "native SOPRetriever: context_conditions filter, then hybrid BM25/hash-vector ranking",
            "seeding_override": {"require_causal_gate": False},
            "reward_annotation": "baseline_reward = candidate_reward = supplied calibration correctness; cost = 0; no measured causal gain",
            "causal_supported": False, "learned_or_synthesized_by_model": False,
            "automatic_dependency_discovery": False,
            "heldout_information_used": "public_task and public manifest only",
            "apis": ["SEPMService.create_workspace", "SEPMService.propose_sop",
                     "SEPMService.record_reproduction", "SEPMService.promote_candidate",
                     "SEPMService.retrieve_sops", "SQLiteStore.list_active_sops"],
            "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def seed(notes, mode, database):
    start = perf_counter()
    config = MemoryConfig(database_path=database, require_causal_gate=False)
    service = SEPMService(config=config)
    publications = []
    for note in notes:
        receipts = note.get("verification", {}).get("receipts", [])
        if not receipts or not all(r.get("accepted") and r.get("correct") for r in receipts):
            raise ValueError(f"Refusing unverified seed note: {note['id']}")
        if not note.get("components"):
            raise ValueError("A note must have components")
        union = {}
        for value in note["components"].values():
            for key, stamp in value["depends_on"].items():
                if stamp.get("status") != "present":
                    raise ValueError("Cannot seed a dependency on a missing source")
                if key in union and union[key] != stamp:
                    raise ValueError("Conflicting source bindings inside one note")
                union[key] = stamp
        if union != note["depends_on"]:
            raise ValueError("Top-level dependencies must equal the component union")
        for receipt in receipts:
            service.create_workspace(Workspace(
                workspace_id=note["id"] + ":" + receipt["calibration_id"],
                main_goal="Supplied deterministic calibration for " + note["family"]))
        groups = [list(sorted(note["components"]))] if mode == "whole" else [
            [key] for key in sorted(note["components"])]
        for group in groups:
            sop_id = mode + ":" + note["id"] + ":" + "+".join(group)
            depends = {key: stamp for name in group
                       for key, stamp in note["components"][name]["depends_on"].items()}
            conditions = ["task-family:" + digest(note["family"])] + [
                condition(key, stamp) for key, stamp in sorted(depends.items())]
            header = {k: deepcopy(note[k]) for k in ("id", "family", "kind", "text")}
            steps = [ProcedureStep(step_id=name, instruction=canonical({
                "note": header, "component_name": name, "component": note["components"][name]}))
                for name in group]
            candidate = SOPCandidate(
                candidate_id=sop_id, operation="create", procedure=ProcedureGraph(steps=steps),
                metadata=SOPMetadata(title=sop_id, description=note["text"],
                    task_family=note["family"], applicability=[note["family"]],
                    context_conditions=conditions, tags=["provided-verified-seed", mode]),
                source_workspace_ids=[note["id"] + ":" + r["calibration_id"] for r in receipts],
                state_verified=True, causal_confidence=0, claimed_benefit=0, claimed_cost=0)
            persisted, safety = service.propose_sop(candidate)
            if not safety.allowed:
                raise RuntimeError(f"Native safety rejection for {sop_id}: {safety}")
            for index, receipt in enumerate(receipts):
                service.record_reproduction(ReproductionTrial(
                    trial_id=sop_id + ":calibration:" + str(index), candidate_id=persisted.candidate_id,
                    workspace_id=note["id"] + ":" + receipt["calibration_id"],
                    task_family=note["family"], environment_fingerprint=digest(note["depends_on"]),
                    success=bool(receipt["correct"]), baseline_reward=float(receipt["correct"]),
                    candidate_reward=float(receipt["correct"]), cost=0,
                    state_verified=bool(receipt["accepted"]), causal_supported=False))
            decision = service.promote_candidate(sop_id)
            if not decision.promoted:
                raise RuntimeError(f"Native publication failed: {decision}")
            publications.append({"sop_id": sop_id, "components": group,
                "context_conditions": conditions, "native_decision": decision.model_dump(mode="json"),
                "supplied_calibration_receipts": deepcopy(receipts)})
    return service, {"mode": mode, "sop_count": len(publications), "seed_seconds": perf_counter() - start,
                     "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(config).items()
                                if k != "database_path"}, "publications": publications}


def reconstruct(results):
    notes = {}
    for result in results:
        for step in result.sop.procedure.steps:
            stored = json.loads(step.instruction)
            header = stored["note"]
            note = notes.setdefault(header["id"], {**header, "components": {}, "depends_on": {}})
            name = stored["component_name"]
            if name in note["components"]:
                raise ValueError("Duplicate selected component")
            note["components"][name] = stored["component"]
            note["depends_on"].update(stored["component"]["depends_on"])
    return [notes[key] for key in sorted(notes)]


def query(service, task, mode):
    public = task["public_task"]
    context = facts_for(public, task["manifest"])
    # Request every seed SOP; native positive conditions scope by family and validity.
    # Ranking is genuine, but top-k search quality is not evaluated in this tiny pool.
    _, count = service.store.list_active_sops(limit=1)
    start = perf_counter()
    results = service.retrieve_sops(public["request"], limit=max(count, 1), context_facts=context)
    seconds = perf_counter() - start
    selected = reconstruct(results)
    return {"id": task["id"], "mode": mode, "selected_notes": selected,
            "selected_component_ids": sorted(note["id"] + "/" + name
                for note in selected for name in note["components"]),
            "payload_sha256": digest(selected), "retrieval_seconds": seconds,
            "context_facts": sorted(context), "retrieval_receipts": [
                {"sop_id": result.sop.sop_id, "version": result.sop.version,
                 "score": result.score, "features": result.features, "weights": result.weights,
                 "explanation": result.explanation}
                for result in results]}


def smoke(services, tasks):
    checks = []
    for mode, service in services.items():
        # Reopen the real SQLite pool, retrieve the same exact persisted payload.
        reopened = SEPMService(config=service.config)
        for task in tasks:
            first, second = query(service, task, mode), query(reopened, task, mode)
            checks.append({"check": "reopen_payload_parity", "id": task["id"], "mode": mode,
                           "passed": first["selected_notes"] == second["selected_notes"]})
        sops, total = service.store.list_active_sops(limit=10000)
        if not sops:
            raise ValueError("No published SOPs for lifecycle smoke")
        target = sops[0]
        all_context = set(target.metadata.context_conditions)
        before = service.retrieve_sops(target.metadata.title, limit=total, context_facts=all_context)
        start = perf_counter()
        service.store.deactivate_sop(target.sop_id, expected_version=target.version)
        seconds = perf_counter() - start
        after = SEPMService(config=service.config).retrieve_sops(
            target.metadata.title, limit=total, context_facts=all_context)
        checks.append({"check": "host_requested_native_retirement_survives_reopen", "mode": mode,
            "sop_id": target.sop_id, "api": "SQLiteStore.deactivate_sop(expected_version=...)",
            "retirement_seconds": seconds,
            "before_ids": [r.sop.sop_id for r in before], "after_ids": [r.sop.sop_id for r in after],
            "passed": target.sop_id in {r.sop.sop_id for r in before}
                      and target.sop_id not in {r.sop.sop_id for r in after}})
    return {"checks": checks, "check_count": len(checks), "failures": sum(not c["passed"] for c in checks),
            "scope": "CPU persistence and host-requested lifecycle only; no LLM quality or autonomous retirement claim"}


def run(payload, run_smoke=False):
    started = perf_counter()
    modes = payload.get("modes", ["whole", "components"])
    if not modes or len(set(modes)) != len(modes) or any(m not in {"whole", "components"} for m in modes):
        raise ValueError("modes must be a nonempty unique subset of whole, components")
    if len({n["id"] for n in payload["notes"]}) != len(payload["notes"]):
        raise ValueError("Duplicate note IDs")
    if len({t["id"] for t in payload["tasks"]}) != len(payload["tasks"]):
        raise ValueError("Duplicate task IDs")
    result = {"schema_version": 1, "provenance": provenance(), "input_sha256": digest(payload),
              "preparation": [], "rows": []}
    with tempfile.TemporaryDirectory(prefix="native-memory-sepm-") as directory:
        services = {}
        for mode in modes:
            service, preparation = seed(payload["notes"], mode, Path(directory) / (mode + ".db"))
            services[mode] = service
            result["preparation"].append(preparation)
            for task in payload["tasks"]:
                result["rows"].append(query(service, task, mode))
        result["storage_bytes_before_smoke"] = sum(p.stat().st_size for p in Path(directory).rglob("*") if p.is_file())
        if run_smoke:
            result["smoke"] = smoke(services, payload["tasks"])
    result["total_seconds"] = perf_counter() - started
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, help="JSON input file; default stdin")
    parser.add_argument("--output", type=Path, help="JSON output file; default stdout")
    parser.add_argument("--smoke", action="store_true", help="Check reopen parity and native host-requested retirement after query rows")
    args = parser.parse_args()
    payload = json.loads(args.input.read_text() if args.input else sys.stdin.read())
    result = run(payload, args.smoke)
    output = json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(output)
    else:
        sys.stdout.write(output)
    return int(result.get("smoke", {}).get("failures", 0) > 0)


if __name__ == "__main__":
    raise SystemExit(main())
