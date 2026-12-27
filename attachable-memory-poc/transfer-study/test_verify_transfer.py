"""Adversarial receipt checks; synthetic traces only, no model or external store."""
from copy import deepcopy
import json
from pathlib import Path
import random
import shutil
import tempfile
import unittest

import fixtures as lab
from test_fixtures import call_from_observations
import verify_transfer as verify


def make_native(path):
    cases = lab.calibration_tasks() + lab.tasks()
    payload = {"notes": lab.build_memories(),
               "tasks": [{"id": t["id"], "public_task": lab.public_task(t), "manifest": lab.public_manifest(t)}
                         for t in cases],
               "rows": [{"id": t["id"], "public_id": t["public_id"], "split": t["split"], "system": s,
                         "policy": p, "memory": verify.expected_memory(t, p)}
                        for t in cases for s in ("json", "nmem") for p in verify.POLICIES[1:]]}
    path.write_text(json.dumps(payload))
    return payload


def make_build_run(directory, candidates, refs):
    constants = verify.runner_constants()
    selected = lab.calibration_tasks()
    jobs = []
    for task in selected:
        groups = {}
        for policy in verify.POLICIES:
            memory = None if policy == "none" else refs[(task["id"], policy)]
            key = verify.digest(verify.expected_messages(task, memory, constants["SYSTEM"]))
            groups.setdefault(key, []).append(policy)
        jobs.extend({"task_id": task["id"], "policies": aliases, "episode_id": key}
                    for key, aliases in groups.items())
    random.Random(constants["SEED"]).shuffle(jobs)
    files = ("transfer-study/run_transfer.py", "transfer-study/fixtures.py",
             "transfer-study/materialize.py", "src/attachable_memory/store.py")
    protocol = {"split": "build", "system_prompt": constants["SYSTEM"], "max_actions": lab.MAX_ACTIONS,
                "max_new_tokens": constants["MAX_TOKENS"], "order_seed": constants["SEED"],
                "source_hashes": {p: verify.file_hash(verify.ROOT / p) for p in files},
                "candidate_sha256": verify.file_hash(candidates), "unique_episodes": len(jobs),
                "policy_cases": len(selected) * 4, "job_order": jobs}
    rows = []
    for job in jobs:
        task = next(t for t in selected if t["id"] == job["task_id"])
        session = lab.reset_task(task)
        note = verify.expected_memory(task, "raw")
        action = call_from_observations(lab.public_task(task)["input"],
            note["components"]["procedure"]["contract"], note["components"]["parameters"]["facts"])
        actions = [{"tool": "get_contract"}, {"tool": "read_facts"}, action] if job["policies"] == ["none"] else [action]
        turns = [{"text": lab.canonical(a), "action": a, "result": lab.execute(session, a),
                  "token_ids": [1], "input_tokens": 1, "seconds": 0.1} for a in actions]
        memory = None if job["policies"] == ["none"] else note
        rows.append({**job, **{k: task[k] for k in ("public_id", "family", "condition", "split")},
            "independent_instance": task["id"], "initial_messages": verify.expected_messages(task, memory, constants["SYSTEM"]),
            "turns": turns, "success": turns[-1]["result"]["success"], "expected": lab.oracle(task),
            "call_count": len(turns), "model_seconds": sum(t["seconds"] for t in turns)})
    summary = {"completed": True, "unique_episodes": len(rows), "model_calls": sum(r["call_count"] for r in rows),
               "policies": {p: {"correct": sum(r["success"] for r in rows if p in r["policies"]),
                               "cases": sum(p in r["policies"] for r in rows),
                               "calls": sum(r["call_count"] for r in rows if p in r["policies"])}
                            for p in verify.POLICIES}}
    (directory / "protocol.json").write_text(json.dumps(protocol))
    (directory / "summary.json").write_text(json.dumps(summary))
    save_rows(directory, rows)
    return rows


def save_rows(directory, rows):
    (directory / "episodes.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))


class VerifierTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.directory = Path(self.temp.name)
        self.native = self.directory / "candidates.json"
        self.payload = make_native(self.native)
        candidate_audit, self.refs = verify.verify_candidates(self.native)
        self.assertTrue(candidate_audit["passed"], candidate_audit["errors"])
        self.rows = make_build_run(self.directory, self.native, self.refs)

    def audit(self, partial=False):
        return verify.verify_run(self.directory, self.native, self.refs, allow_partial=partial)

    def test_complete_run_counts_unique_calls_separately_from_aliases(self):
        result = self.audit()
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual((result["unique_episodes"], result["policy_cases"], result["actual_model_calls"]), (12, 24, 24))
        self.assertEqual(result["policies"]["none"]["total_calls"], 18)
        self.assertEqual(result["policies"]["components"]["total_calls"], 6)
        self.assertEqual(result["paired_comparisons"]["components_vs_none"]["overall"]["total_call_delta"], -12)

    def test_modified_success_and_observation_are_replayed_not_trusted(self):
        self.rows[0]["success"] = False
        self.rows[0]["turns"][-1]["result"]["observation"] = {"accepted": True, "output": "invented"}
        save_rows(self.directory, self.rows)
        result = self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("simulator result differs" in e for e in result["errors"]))
        self.assertTrue(any("stored success differs" in e for e in result["errors"]))

    def test_parser_does_not_repair_prose_or_accept_nonobject(self):
        action = {"tool": "get_contract"}
        text = json.dumps(action)
        fence = chr(96) * 3
        for candidate in (text, fence + "json\n" + text + "\n" + fence, fence + "\n" + text + "\n" + fence):
            self.assertEqual(verify.parsed_action(candidate), action)
        self.assertEqual(verify.parsed_action("Here: " + text), {"tool": "__invalid_json__"})
        self.assertEqual(verify.parsed_action("[]"), {"tool": "__invalid_json_type__"})
        self.rows[0]["turns"][0]["text"] = "Prose " + self.rows[0]["turns"][0]["text"]
        save_rows(self.directory, self.rows)
        self.assertFalse(self.audit()["passed"])

    def test_missing_or_repeated_aliases_and_changed_prompts_fail(self):
        self.rows[0]["policies"].append(self.rows[0]["policies"][0])
        self.rows[1]["initial_messages"][1]["content"] = json.dumps({"hidden_expected": self.rows[1]["expected"]})
        save_rows(self.directory, self.rows)
        result = self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("duplicate/invalid policy alias" in e for e in result["errors"]))
        self.assertTrue(any("public prompt" in e for e in result["errors"]))

    def test_candidate_corruption_and_duplicate_coverage_fail(self):
        changed = deepcopy(self.payload)
        changed["rows"][1]["memory"] = None
        changed["rows"].append(deepcopy(changed["rows"][0]))
        self.native.write_text(json.dumps(changed))
        result, _ = verify.verify_candidates(self.native)
        self.assertFalse(result["passed"])
        self.assertTrue(any("payload mismatch" in e for e in result["errors"]))
        self.assertTrue(any("duplicate candidate" in e for e in result["errors"]))

    def test_partial_prefix_is_explicit_and_never_complete(self):
        (self.directory / "summary.json").unlink()
        save_rows(self.directory, self.rows[:3])
        self.assertFalse(self.audit()["passed"])
        result = self.audit(partial=True)
        self.assertTrue(result["passed"], result["errors"])
        self.assertFalse(result["completed"])
        self.assertEqual(result["unique_episodes"], 3)
        self.assertTrue(result["warnings"])

    def test_budget_extra_turn_and_omitted_source_hash_rejected(self):
        self.rows[0]["turns"].append(deepcopy(self.rows[0]["turns"][-1]))
        save_rows(self.directory, self.rows)
        protocol_path = self.directory / "protocol.json"
        protocol = json.loads(protocol_path.read_text())
        protocol["source_hashes"] = {}
        protocol_path.write_text(json.dumps(protocol))
        result = self.audit()
        self.assertFalse(result["passed"])
        self.assertTrue(any("turn follows terminal" in e for e in result["errors"]))
        self.assertTrue(any("Required frozen source hashes" in e for e in result["errors"]))


class RecordedCalibrationTests(unittest.TestCase):
    def test_real_calibration_rejects_candidate_success_and_private_prompt_tampering(self):
        source = verify.HERE / "evidence/calibration-v3-qwen3-14b"
        native_source = verify.HERE / "evidence/native-json-candidates.json"
        for corruption in ("candidate", "success", "private_prompt"):
            with self.subTest(corruption=corruption), tempfile.TemporaryDirectory() as temporary:
                directory = Path(temporary)
                native = directory / "candidates.json"
                shutil.copyfile(native_source, native)
                for name in ("protocol.json", "episodes.jsonl", "summary.json"):
                    shutil.copyfile(source / name, directory / name)
                audit, refs = verify.verify_candidates(native)
                self.assertTrue(audit["passed"], audit["errors"])
                before = verify.verify_run(directory, native, refs)
                self.assertTrue(before["passed"], before["errors"])
                if corruption == "candidate":
                    payload = json.loads(native.read_text())
                    row = next(r for r in payload["rows"] if r["system"] == "nmem" and r["memory"])
                    row["memory"]["components"]["parameters"]["facts"] = {"invented": "wrong"}
                    native.write_text(json.dumps(payload))
                    after, _ = verify.verify_candidates(native)
                    self.assertTrue(any("candidate payload mismatch" in e for e in after["errors"]))
                else:
                    rows = [json.loads(line) for line in (directory / "episodes.jsonl").read_text().splitlines()]
                    if corruption == "success":
                        rows[0]["success"] = not rows[0]["success"]
                    else:
                        content = json.loads(rows[0]["initial_messages"][1]["content"])
                        content["task"]["hidden_expected"] = rows[0]["expected"]
                        rows[0]["initial_messages"][1]["content"] = lab.canonical(content)
                    save_rows(directory, rows)
                    after = verify.verify_run(directory, native, refs)
                    expected_error = "stored success differs" if corruption == "success" else "public prompt"
                    self.assertTrue(any(expected_error in e for e in after["errors"]))
                self.assertFalse(after["passed"])


if __name__ == "__main__":
    unittest.main()
