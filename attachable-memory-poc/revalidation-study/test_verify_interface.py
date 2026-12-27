"""Receipt corruption checks on copied completed calibration; CPU/stdlib only."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest

import verify_interface as verify
from audit_tokenizations import check_turn
from interface import canonical, fingerprint


class ReceiptTests(unittest.TestCase):
    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.directory = Path(self.temporary.name)
        source = verify.HERE / "evidence/interface-tacit-build"
        for name in ("protocol.json", "episodes.jsonl", "summary.json"):
            shutil.copyfile(source / name, self.directory / name)
        self.candidates = self.directory / "candidates.json"
        shutil.copyfile(verify.HERE / "evidence/candidates.json", self.candidates)
        audit, self.refs = verify.verify_candidates(self.candidates)
        self.assertTrue(audit["passed"], audit["errors"])
        self.rows = [json.loads(line) for line in (self.directory / "episodes.jsonl").read_text().splitlines()]

    def save(self):
        (self.directory / "episodes.jsonl").write_text("".join(json.dumps(row) + "\n" for row in self.rows))

    def result(self, partial=False):
        return verify.verify_run(self.directory, self.candidates, self.refs, allow_partial=partial)

    def test_completed_real_calibration_replays(self):
        result = self.result()
        self.assertTrue(result["passed"], result["errors"])
        self.assertEqual(result["unique_episodes"], 24)
        self.assertEqual(result["policy_cases"], 48)
        self.assertEqual(set(result["modes"]), {"prompt_only", "constrained"})

    def test_success_and_executor_budget_tampering_fail(self):
        self.rows[0]["success"] = not self.rows[0]["success"]
        self.rows[0]["turns"][0]["result"]["budget_remaining"] += 1
        self.save()
        result = self.result()
        self.assertFalse(result["passed"])
        self.assertTrue(any("simulator result differs" in e for e in result["errors"]))
        self.assertTrue(any("stored success differs" in e for e in result["errors"]))

    def test_private_prompt_or_observation_leak_is_rejected(self):
        payload = json.loads(self.rows[0]["initial_messages"][1]["content"])
        payload["hidden_expected"] = self.rows[0]["expected"]
        self.rows[0]["initial_messages"][1]["content"] = canonical(payload)
        self.rows[1]["turns"][0]["public_observation"]["success"] = True
        self.save()
        result = self.result()
        self.assertFalse(result["passed"])
        self.assertTrue(any("public prompt" in e for e in result["errors"]))
        self.assertTrue(any("public observation differs" in e for e in result["errors"]))

    def test_oracle_pruned_legal_choice_and_forged_digest_are_rejected(self):
        turn = self.rows[0]["turns"][0]
        turn["allowed_calls"].pop()
        turn["decoder"]["legal_calls_sha256"] = fingerprint(turn["allowed_calls"])
        self.save()
        result = self.result()
        self.assertFalse(result["passed"])
        self.assertTrue(any("legal choices differ" in e for e in result["errors"]))
        self.assertTrue(any("legal-call hash/count differs" in e for e in result["errors"]))

    def test_changed_parse_and_full_message_history_are_rejected(self):
        self.rows[0]["turns"][0]["text"] = "Prose " + self.rows[0]["turns"][0]["text"]
        self.rows[1]["turns"][0]["messages_sha256"] = "wrong"
        self.save()
        result = self.result()
        self.assertFalse(result["passed"])
        self.assertTrue(any("parsed call differs" in e for e in result["errors"]))
        self.assertTrue(any("full public message history differs" in e for e in result["errors"]))

    def test_mode_and_alias_corruption_are_rejected(self):
        self.rows[0]["policies"].append(self.rows[0]["policies"][0])
        constrained = next(r for r in self.rows if r["mode"] == "constrained")
        constrained["turns"][0]["decoder"]["mode"] = "prompt_only"
        self.save()
        result = self.result()
        self.assertFalse(result["passed"])
        self.assertTrue(any("duplicate/invalid alias" in e for e in result["errors"]))
        self.assertTrue(any("decoder mode differs" in e for e in result["errors"]))

    def test_partial_prefix_never_claims_full_coverage(self):
        (self.directory / "summary.json").unlink()
        self.rows = self.rows[:2]
        self.save()
        self.assertFalse(self.result()["passed"])
        partial = self.result(True)
        self.assertTrue(partial["passed"], partial["errors"])
        self.assertFalse(partial["completed"])
        self.assertTrue(partial["warnings"])


class TokenAuditTests(unittest.TestCase):
    def test_token_path_and_prompt_length_corruption_are_detected(self):
        class Tokenizer:
            def encode(self, text, add_special_tokens=False):
                return list(text.encode())
            def decode(self, tokens, skip_special_tokens=False):
                return bytes(t for t in tokens if t != 256).decode()
            def apply_chat_template(self, messages, **kwargs):
                return self.encode(canonical(messages))
        tokenizer = Tokenizer()
        call = {"tool": "read_facts", "arguments": {}}
        messages = [{"role": "user", "content": "public task"}]
        ids = tokenizer.encode(canonical(call))
        turn = {"text": canonical(call), "call": call, "token_ids": ids + [256],
                "stopped_on_eos": True, "input_tokens": len(tokenizer.apply_chat_template(messages)),
                "allowed_calls": [call], "decoder": {"mode": "constrained",
                    "legal_calls_sha256": fingerprint([call]), "candidate_max_tokens_with_eos": len(ids) + 1}}
        audit = verify.Audit()
        check_turn(tokenizer, {256}, turn, messages, audit, "clean", {})
        self.assertFalse(audit.errors)
        bad = deepcopy(turn)
        bad["token_ids"][3] = ord("X")
        bad["input_tokens"] += 1
        audit = verify.Audit()
        check_turn(tokenizer, {256}, bad, messages, audit, "corrupt", {})
        self.assertTrue(any("prompt token count differs" in e for e in audit.errors))
        self.assertTrue(any("constrained token path" in e for e in audit.errors))
        self.assertTrue(any("decoded output differs" in e for e in audit.errors))


if __name__ == "__main__":
    unittest.main()
