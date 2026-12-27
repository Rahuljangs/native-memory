"""CPU integration: dependency artifacts reproduce already-tested advice filtering.

No model inference or new quality experiment. Initial advice is a deterministic
toy-policy result, stored as JSON bytes, not neural state. Its eligibility is
obtained from the shipped store's dependency validation, not a changed-state
predicate in the experiment. Ephemeral views explicitly bypass durable advice.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from attachable_memory import MemoryFile
from attachable_memory.views import build_view
from exploration_fixtures import decision_worlds, policy_answer


STAGES = ["base", "hypothetical", "return_to_base", "correction", "deletion"]


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"))


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read_advice(memory, key, view):
    if view.ephemeral:
        return None, False
    artifact = memory.get_view_artifact(key, view.dependencies)
    if artifact is None:
        return None, True
    payload = json.loads(artifact["payload"])
    if set(payload) != {"decision"} or not isinstance(payload["decision"], str):
        raise ValueError("Unexpected deterministic-advice payload")
    return payload["decision"], True


def run(reference, output):
    reference, output = Path(reference).resolve(), Path(output).resolve()
    reference_rows = [json.loads(line) for line in reference.read_text().splitlines() if line.strip()]
    retained = [row for row in reference_rows if row["representation"] == "dependency_validated"]
    expected_keys = {(world["id"], stage) for world in decision_worlds() for stage in STAGES}
    indexed = {(row["world"], row["stage"]): row for row in retained}
    if len(reference_rows) != 90 or len(retained) != 30 or set(indexed) != expected_keys:
        raise ValueError("Reference must contain the complete six-world, five-stage decision run")
    paths = [Path(__file__).resolve(), ROOT / "experiments/exploration_fixtures.py",
             ROOT / "experiments/run_exploration.py", ROOT / "src/attachable_memory/store.py",
             ROOT / "src/attachable_memory/views.py", ROOT / "src/attachable_memory/host.py"]
    sources = {str(path.relative_to(ROOT)): sha(path) for path in paths}
    reference_digest = sha(reference)
    output.mkdir(parents=True, exist_ok=False)
    protocol = {
        "schema": "advice-lifecycle-integration-v1", "source_hashes": sources,
        "reference": str(reference.relative_to(ROOT)), "reference_sha256": reference_digest,
        "worlds": decision_worlds(), "stages": STAGES,
        "advice": "JSON decision bytes from the initial deterministic toy-policy evaluator",
        "dependencies": ["rule", "state"],
        "validation": "Store invalidation/lookup only; no current-state-equals-initial-state validity predicate",
        "ephemeral_policy": "Never read or write durable advice for a hypothetical view",
        "comparisons": ["exact parsed prompt JSON", "exact canonical prompt string"],
        "controls": ["unrelated write preserves artifact", "export and new connection preserve artifact",
                     "rule-only update in an exported copy invalidates artifact", "original facts unchanged by reads"],
        "scope": "Functional integration with existing model-input receipts; no new model calls or quality evidence",
    }
    write(output / "protocol.json", protocol)
    rows, controls = [], []
    with tempfile.TemporaryDirectory(prefix="advice-lifecycle-") as directory:
        directory = Path(directory)
        for world in decision_worlds():
            key = "deterministic-advice/" + world["id"]
            with MemoryFile(directory / (world["id"] + ".nmem")) as memory:
                memory.put("rule", world["rule"], source="frozen-policy")
                memory.put("state", world["state"], source="initial-observation")
                initial = build_view(memory, keys=["rule", "state"])
                values = {row["key"]: row["value"] for row in initial.records}
                advice_bytes = canonical({"decision": policy_answer(world["kind"], values["state"])}).encode()
                admitted = memory.put_view_artifact(
                    key, advice_bytes, {"kind": "non-neural-policy-advice", "world": world["id"]},
                    initial.dependencies)
                memory.put("unrelated_note", "Lifecycle control", source="integration-control")
                current = build_view(memory, keys=["rule", "state"])
                unrelated_hit = memory.get_view_artifact(key, current.dependencies)
                exported = directory / (world["id"] + "-export.nmem")
                memory.export(exported)
                with MemoryFile(exported) as copy:
                    exported_view = build_view(copy, keys=["rule", "state"])
                    copied_artifact = copy.get_view_artifact(key, exported_view.dependencies)
                    copy.put("rule", world["rule"] + " Revision control.", source="integration-control")
                    edited_view = build_view(copy, keys=["rule", "state"])
                    rule_edit_invalidated = copy.get_view_artifact(key, edited_view.dependencies) is None
                controls.append({"world": world["id"], "admitted": admitted,
                                 "unrelated_write_preserved_advice": unrelated_hit is not None,
                                 "export_reopen_preserved_payload": copied_artifact is not None
                                 and copied_artifact["payload"] == advice_bytes,
                                 "rule_edit_invalidated_copy": rule_edit_invalidated,
                                 "original_rule_preserved": values["rule"] == world["rule"]})
                for stage in STAGES:
                    if stage == "correction":
                        memory.put("state", world["changed"], source="confirmed-correction")
                    if stage == "deletion":
                        memory.delete("state")
                    before = memory.snapshot().digest
                    overrides = {"state": world["changed"]} if stage == "hypothetical" else None
                    view = build_view(memory, keys=["rule", "state"], overrides=overrides)
                    effective = {row["key"]: row["value"] for row in view.records}
                    advice, attempted = read_advice(memory, key, view)
                    payload = {"rule": effective["rule"], "missing_state_means": "UNKNOWN",
                               "effective_state": effective.get("state"), "valid_advice": advice}
                    prior = indexed[world["id"], stage]
                    rows.append({"world": world["id"], "stage": stage,
                                 "artifact_read_attempted": attempted, "advice_available": advice is not None,
                                 "ephemeral": view.ephemeral, "snapshot_revision": view.revision,
                                 "prompt_memory": canonical(payload),
                                 "exact_parsed_payload_match": payload == json.loads(prior["prompt_memory"]),
                                 "exact_prompt_string_match": canonical(payload) == prior["prompt_memory"],
                                 "persistent_facts_unchanged_by_read": before == memory.snapshot().digest})
    unchanged = all(sha(ROOT / relative) == expected for relative, expected in sources.items())
    reference_unchanged = sha(reference) == reference_digest
    summary = {
        "cases": len(rows), "exact_parsed_payload_matches": sum(row["exact_parsed_payload_match"] for row in rows),
        "exact_prompt_string_matches": sum(row["exact_prompt_string_match"] for row in rows),
        "hypotheticals_bypassed_durable_reads": all(not row["artifact_read_attempted"] for row in rows if row["ephemeral"]),
        "corrections_and_deletions_have_no_advice": all(not row["advice_available"] for row in rows
                                                       if row["stage"] in {"correction", "deletion"}),
        "base_and_return_have_advice": all(row["advice_available"] for row in rows
                                          if row["stage"] in {"base", "return_to_base"}),
        "read_only_stages_preserved_facts": all(row["persistent_facts_unchanged_by_read"] for row in rows),
        "all_controls_passed": all(all(value is True for name, value in item.items() if name != "world") for item in controls),
        "source_hashes_unchanged": unchanged, "reference_hash_unchanged": reference_unchanged,
        "model_calls": 0,
    }
    passed = (summary["exact_parsed_payload_matches"] == 30 and summary["exact_prompt_string_matches"] == 30
              and all(value for key, value in summary.items() if isinstance(value, bool)))
    write(output / "results.json", {"schema": protocol["schema"], "passed": passed, "summary": summary,
                                   "controls": controls, "rows": rows,
                                   "interpretation": "The shipped dependency store reproduces 30 already-tested input payloads. "
                                   "This is a lifecycle integration check, not another model-quality trial, "
                                   "not learned advice, and not evidence that SQLite outperforms equivalent JSON state."})
    print(json.dumps({"passed": passed, **summary}, indent=2))
    return 0 if passed else 1


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    raise SystemExit(run(args.reference, args.output))
