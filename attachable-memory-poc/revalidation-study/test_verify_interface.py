"""Receipt corruption checks on copied completed calibration; CPU/stdlib only."""
from copy import deepcopy
import json
from pathlib import Path
import shutil
import tempfile
import unittest
from unittest.mock import patch

import verify_interface as verify
import audit_tokenizations as token_audit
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

    def test_audit_binds_all_input_files_source_and_tokenizer_provenance(self):
        source = verify.HERE / "evidence/interface-tacit-build"
        _, refs = verify.verify_candidates(verify.HERE / "evidence/candidates.json")
        protocol = json.loads((source / "protocol.json").read_text())
        environment = json.loads((source / "environment.json").read_text())
        provenance = {"model_ref": protocol["model_ref"], "eos_token_ids": [256],
                      "tokenizer_files_sha256": {"tokenizer.json": "a" * 64},
                      **{key: environment["versions"][key] for key in ("transformers", "tokenizers")}}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in (*token_audit.BOUND_INPUTS, "summary.json"):
                shutil.copyfile(source / name, directory / name)
            # Token path checking is independently covered above. This test
            # mocks that CPU callback to isolate receipt binding, never models.
            with patch.object(token_audit, "check_turn") as checker:
                receipt = token_audit.audit_run(directory, object(), {256}, refs,
                                               tokenizer_provenance=provenance)
            self.assertTrue(receipt["passed"], receipt["errors"])
            self.assertEqual(checker.call_count, receipt["turns"])
            self.assertEqual(token_audit.receipt_binding_errors(receipt, directory,
                             tokenizer_provenance=provenance), [])
            self.assertEqual(set(receipt["input_sha256"]), set(token_audit.BOUND_INPUTS))
            for name in token_audit.BOUND_INPUTS:
                original = (directory / name).read_bytes()
                (directory / name).write_bytes(original + b"\n")
                errors = token_audit.receipt_binding_errors(receipt, directory, tokenizer_provenance=provenance)
                self.assertIn("Audit input hash differs: " + name, errors)
                (directory / name).write_bytes(original)
            changed = deepcopy(receipt)
            changed["audit_source_sha256"] = "b" * 64
            self.assertIn("Audit source hash differs", token_audit.receipt_binding_errors(changed, directory))
            changed = deepcopy(receipt)
            changed["tokenizer_provenance"]["model_ref"] = "changed"
            errors = token_audit.receipt_binding_errors(changed, directory, tokenizer_provenance=provenance)
            self.assertIn("Tokenizer provenance digest differs", errors)
            self.assertIn("Tokenizer provenance differs from expected provenance", errors)

    def test_mutation_during_audit_cannot_leave_a_passing_receipt(self):
        source = verify.HERE / "evidence/interface-tacit-build"
        _, refs = verify.verify_candidates(verify.HERE / "evidence/candidates.json")
        protocol = json.loads((source / "protocol.json").read_text())
        environment = json.loads((source / "environment.json").read_text())
        provenance = {"model_ref": protocol["model_ref"], "eos_token_ids": [256],
                      "tokenizer_files_sha256": {"tokenizer.json": "a" * 64},
                      **{key: environment["versions"][key] for key in ("transformers", "tokenizers")}}
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            for name in (*token_audit.BOUND_INPUTS, "summary.json"):
                shutil.copyfile(source / name, directory / name)
            def change(*args):
                with (directory / "episodes.jsonl").open("a") as stream:
                    stream.write("\n")
            with patch.object(token_audit, "check_turn", side_effect=change):
                receipt = token_audit.audit_run(directory, object(), {256}, refs,
                                               tokenizer_provenance=provenance)
            self.assertFalse(receipt["passed"])
            self.assertTrue(any("changed during replay" in error for error in receipt["errors"]))


if __name__ == "__main__":
    unittest.main()
