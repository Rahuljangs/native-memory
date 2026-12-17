"""CPU-only tamper tests for benchmark evidence; no model/tensor allocation."""
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from . import report, run
from .protocol import BASELINE, CANDIDATES, RAW_FAST, signature


def canonical_digest(value):
    text = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(text.encode()).hexdigest()


class NativeProbeAudit(unittest.TestCase):
    def setUp(self):
        from decision_memory import execution_policy as base_policy
        from decision_memory_fast import execution_policy as selected_policy
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.path = Path(self.temp.name) / "model_record.json"
        self.record = {"model": "morriszjm/Tacit-4B", "revision": "af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5",
                       "local_path": "/cpu-test/no-model-is-opened", "files": [
                           {"name": "config.json", "bytes": 100, "sha256": "a" * 64},
                           {"name": "weights.safetensors", "bytes": 1000, "sha256": "b" * 64}]}
        self.path.write_text(json.dumps(self.record))
        self.identity = {"dtype_policy": "native", "parameter_dtypes": ["mlx.core.bfloat16"],
                         "model_files": deepcopy(self.record["files"]),
                         "model_files_sha256": canonical_digest(self.record["files"]),
                         "backend_source_sha256": run.digest(run.ROOT / "storage_bridge/mlx_backend.py")}
        baseline = 10 * 1024**2
        plateau = {"calls": 100, "baseline_active_bytes": baseline,
                   "allowed_growth_and_range_bytes": 1024**2,
                   "max_active_growth_bytes": 100, "last_50_range_bytes": 100,
                   "automatic_gc_enabled": True,
                   "samples": [{"call": i, "length": "short" if i % 2 == 0 else "long",
                                "seconds_api": .01, "active_after_bytes": baseline + (i % 2) * 100}
                               for i in range(100)]}
        self.validation = {"schema": "selected-label-native-probe-v1", "passed": True,
            "refcount_plateau_passed": True, "refcount_answers_equal": True,
            "model_record_sha256": run.digest(self.path),
            "source_identity": {"base": base_policy(), "selected": selected_policy(),
                                "probe_sha256": run.digest(run.ROOT / "decision_memory_fast/native_probe.py")},
            "variants": [{"dtype": "bfloat16", "model": deepcopy(self.record),
                          "model_identity": self.identity, "plateau": plateau,
                          "refcount_plateau_passed": True, "refcount_answers_equal": True,
                          "lengths": {key: {"cleanup_answers_exact_equal": True,
                                            "selected_disk_replay_exact_equal": True}
                                      for key in ("short", "long")}}]}

    def test_accepts_cpu_fixture_with_bound_model_sources_and_fixed_plateau(self):
        self.assertEqual(run.validate_fast_probe(self.validation, self.path), self.identity)

    def test_source_model_precision_and_positive_results_are_required(self):
        mutations = [
            lambda v: v.update(passed=False),
            lambda v: v.update(passed="true"),
            lambda v: v.update(refcount_plateau_passed=False),
            lambda v: v.update(refcount_plateau_passed=1),
            lambda v: v.update(refcount_answers_equal=False),
            lambda v: v.update(model_record_sha256="0" * 64),
            lambda v: v["source_identity"].update(probe_sha256="0" * 64),
            lambda v: v["source_identity"]["selected"].update(inactive_tensor_cache=True),
            lambda v: v["variants"][0].update(dtype="float32"),
            lambda v: v["variants"][0].update(refcount_plateau_passed=False),
            lambda v: v["variants"][0].update(refcount_answers_equal="true"),
            lambda v: v["variants"][0]["model"].update(revision="different"),
            lambda v: v["variants"][0]["model_identity"].update(model_files=[]),
            lambda v: v["variants"][0]["model_identity"].update(model_files_sha256="0" * 64),
            lambda v: v["variants"][0]["model_identity"].update(parameter_dtypes=["mlx.core.float32"]),
            lambda v: v["variants"][0]["model_identity"].update(dtype_policy="float32"),
            lambda v: v["variants"][0]["model_identity"].update(backend_source_sha256="0" * 64),
            lambda v: v["variants"].append(deepcopy(v["variants"][0])),
        ]
        for mutation in mutations:
            bad = deepcopy(self.validation); mutation(bad)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                run.validate_fast_probe(bad, self.path)

    def test_plateau_coverage_sequence_fixed_bound_and_actual_samples(self):
        mutations = [
            lambda p: p.update(calls=99),
            lambda p: p["samples"].pop(),
            lambda p: p["samples"][4].update(call=3),
            lambda p: p.update(allowed_growth_and_range_bytes=2 * 1024**2),
            lambda p: p.update(baseline_active_bytes=-1),
            lambda p: p.update(baseline_active_bytes=True),
            lambda p: p.update(max_active_growth_bytes=0),
            lambda p: p.update(last_50_range_bytes=0),
            lambda p: p["samples"][8].update(active_after_bytes=-1),
            lambda p: p["samples"][8].update(active_after_bytes=float("nan")),
            lambda p: p["samples"][8].update(active_after_bytes=True),
            lambda p: p["samples"][8].update(active_after_bytes=p["baseline_active_bytes"] + 1024**2 + 1),
            lambda p: p["samples"][50].update(active_after_bytes=p["baseline_active_bytes"] - 2 * 1024**2),
        ]
        for mutation in mutations:
            bad = deepcopy(self.validation); mutation(bad["variants"][0]["plateau"])
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                run.validate_fast_probe(bad, self.path)


class CaptureAndSignatureAudit(unittest.TestCase):
    def test_requested_and_unrequested_capture_have_disjoint_valid_shapes(self):
        captured = {"full_probability_sha256": "c" * 64, "full_probability_shape": [151936]}
        absent = {"full_probability_sha256": None, "full_probability_shape": None}
        report.validate_capture(captured, True, 151936)
        report.validate_capture(absent, False, 151936)
        for answer, expected in ((captured, False), (absent, True)):
            with self.assertRaises(ValueError): report.validate_capture(answer, expected, 151936)
        for field, value in (("full_probability_sha256", "x" * 64),
                             ("full_probability_sha256", "c" * 63),
                             ("full_probability_shape", [1, 151936]),
                             ("full_probability_shape", [151669])):
            bad = deepcopy(captured); bad[field] = value
            with self.assertRaises(ValueError): report.validate_capture(bad, True, 151936)

    def test_timed_signature_excludes_only_diagnostic_capture(self):
        answer = {"answer": "yes", "index": 1, "probabilities": [.1, .6, .2, .1],
                  "label_logits": [1., 2., 0., -1.], "label_mass": .2,
                  "memory_tokens": 600, "input_suffix_tokens": 12, "processed_tokens": 12,
                  "state_offset": 612, "snapshot_id": "s", "mode": "disk", "generated_tokens": 0,
                  "full_probability_sha256": "c" * 64, "full_probability_shape": [151936]}
        uncaptured = {**answer, "full_probability_sha256": None, "full_probability_shape": None}
        self.assertEqual(signature(answer), signature(uncaptured))
        for key, value in (("index", 2), ("snapshot_id", "other"), ("mode", "full"),
                           ("processed_tokens", 612), ("memory_tokens", 599),
                           ("input_suffix_tokens", 13), ("generated_tokens", 1),
                           ("label_mass", .3), ("label_logits", [1., 2., 0., -.5]),
                           ("probabilities", [.1, .5, .3, .1])):
            bad = {**uncaptured, key: value}
            with self.subTest(key=key): self.assertNotEqual(signature(answer), signature(bad))


class PreparedManifestAudit(unittest.TestCase):
    def setUp(self):
        self.identity = {"max_context_tokens": 40960, "model_files_sha256": "f" * 64,
                         "backend_source_sha256": "b" * 64}
        self.prompt = {"schema": "cpu-prompt-contract", "source_sha256": "p" * 64}
        self.text = "Frozen compiler output, not a query or oracle."
        self.tokens = list(range(1025))
        self.manifest = report.expected_manifest(BASELINE, "holdout", "graph/holdout", self.identity, self.prompt)
        self.view = {"snapshot_id": "cpu-snapshot", "state_text": self.text, "token_ids": self.tokens,
                     "operation_lengths": [512, 512, 1], "manifest": self.manifest,
                     "inactive_tensor_bytes": 0}
        self.row = {"inspect": deepcopy(self.view), "receipt": {"compiled": True,
                    "snapshot_id": "cpu-snapshot", "memory_tokens": 1025,
                    "operation_lengths": [512, 512, 1]}}

    def test_expected_manifest_binds_model_prompt_tenant_version_and_reader_sources(self):
        manifest = self.manifest
        self.assertEqual(manifest["base_identity"], self.identity)
        self.assertEqual(manifest["prompt_identity"], self.prompt)
        self.assertEqual(manifest["tenant_id"], "holdout:graph/holdout")
        self.assertEqual(manifest["chunk_size"], 512)
        self.assertEqual(manifest["max_context_tokens"], 40960)
        for config, phase, mid, identity, prompt in (
            (RAW_FAST, "holdout", "graph/holdout", self.identity, self.prompt),
            (CANDIDATES["raw_input"], "holdout", "graph/holdout", self.identity, self.prompt),
            (BASELINE, "development", "graph/holdout", self.identity, self.prompt),
            (BASELINE, "holdout", "bio/holdout", self.identity, self.prompt),
            (BASELINE, "holdout", "graph/holdout", {**self.identity, "model_files_sha256": "x" * 64}, self.prompt),
            (BASELINE, "holdout", "graph/holdout", self.identity, {**self.prompt, "source_sha256": "x" * 64}),
        ):
            self.assertNotEqual(manifest, report.expected_manifest(config, phase, mid, identity, prompt))

    def test_compilation_and_reopen_match_external_frozen_tokens_and_manifest(self):
        report.validate_prepared_store(self.row, deepcopy(self.view), self.text, self.tokens, self.manifest)
        mutations = [lambda r: r["receipt"].update(compiled=False),
                     lambda r: r["receipt"].update(snapshot_id="other"),
                     lambda r: r["receipt"].update(memory_tokens=1024),
                     lambda r: r["receipt"].update(operation_lengths=[512, 513]),
                     lambda r: r["inspect"].update(state_text="oracle answer substituted"),
                     lambda r: r["inspect"].update(token_ids=[0] * 1025),
                     lambda r: r["inspect"].update(operation_lengths=[1025]),
                     lambda r: r["inspect"].update(inactive_tensor_bytes=1),
                     lambda r: r["inspect"]["manifest"].update(tenant_id="different"),
                     lambda r: r["inspect"]["manifest"]["execution_policy"]["sources"].update(core="0" * 64)]
        for mutation in mutations:
            bad = deepcopy(self.row); mutation(bad)
            with self.subTest(mutation=mutation), self.assertRaises(ValueError):
                report.validate_prepared_store(bad, deepcopy(self.view), self.text, self.tokens, self.manifest)
        # Consistently wrong preparation AND reopening must not pass by agreeing.
        wrong = deepcopy(self.row); wrong["inspect"]["token_ids"] = [7] * 1025
        with self.assertRaises(ValueError):
            report.validate_prepared_store(wrong, deepcopy(wrong["inspect"]), self.text, self.tokens, self.manifest)

    def test_reopened_view_cannot_change_state_capacity_accounting_or_policy(self):
        for field, value in (("snapshot_id", "other"), ("state_text", "other"), ("token_ids", [0]),
                             ("operation_lengths", [512, 1, 512]), ("inactive_tensor_bytes", 32),
                             ("manifest", {})):
            bad = deepcopy(self.view); bad[field] = value
            with self.subTest(field=field), self.assertRaises(ValueError):
                report.validate_prepared_store(self.row, bad, self.text, self.tokens, self.manifest)

    def test_payload_checks_reject_byte_tamper_size_tamper_and_ambiguous_snapshots(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary); path = root / "state.safetensors"; path.write_bytes(b"test-only bytes")
            receipt = {"store": {path.name: {"sha256": run.digest(path), "bytes": path.stat().st_size}}}
            report.check_payloads(root, receipt)
            path.write_bytes(b"changed!! bytes")
            with self.assertRaises(ValueError): report.check_payloads(root, receipt)
            path.write_bytes(b"test-only bytes")
            bad = deepcopy(receipt); bad["store"][path.name]["bytes"] += 1
            with self.assertRaises(ValueError): report.check_payloads(root, bad)
            for bad in ({"store": {}}, {"store": {**receipt["store"], "other": receipt["store"][path.name]}}):
                with self.assertRaises(ValueError): report.check_payloads(root, bad)


class FrozenSourceAudit(unittest.TestCase):
    def test_guard_binds_current_code_archive_and_frozen_input_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = b"# CPU evidence fixture\n"
            checksum = hashlib.sha256(source).hexdigest()
            sources = {"package/module.py": checksum}
            archived = root / "measured_source/package/module.py.source"
            archived.parent.mkdir(parents=True); archived.write_bytes(source)
            archive_manifest = root / "measured_source/manifest.json"
            archive_manifest.write_text(json.dumps(sources))
            frozen = root / "inputs.json"; frozen.write_text('{"test":"input"}')
            protocol = {"source_sha256": sources, "frozen_files": {"inputs.json": run.digest(frozen)}}
            (root / "protocol.json").write_text(json.dumps(protocol))
            with patch.object(run, "sources", return_value=sources):
                self.assertEqual(run.guard(root), protocol)
                for path, changed in ((archived, b"# changed source\n"),
                                      (archive_manifest, b'{}'), (frozen, b'{"test":"changed"}')):
                    original = path.read_bytes(); path.write_bytes(changed)
                    with self.subTest(path=path.name), self.assertRaises(ValueError): run.guard(root)
                    path.write_bytes(original)
            with patch.object(run, "sources", return_value={"package/module.py": "0" * 64}):
                with self.assertRaises(ValueError): run.guard(root)


if __name__ == "__main__":
    unittest.main()
