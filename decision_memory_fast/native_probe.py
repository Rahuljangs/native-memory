"""Exclusive-GPU native selected-head/cleanup audit and diagnostic profile.

Use --record for real Tacit evidence; --tiny-random is plumbing only. Runtime
files remain unchanged. Component times are nested diagnostics, not additive.
The 100-call plateau keeps automatic Python GC enabled and performs no caller
cleanup between calls. It checks active MLX allocations, not total OS memory.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from dataclasses import asdict
import fcntl
import gc
import hashlib
import json
from pathlib import Path
import statistics
import sys
import tempfile
import time
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path):
    value = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024**2), b""):
            value.update(block)
    return value.hexdigest()


def signature(answer):
    return {key: getattr(answer, key) for key in
            ("index", "answer", "label_logits", "probabilities", "label_token_ids",
             "memory_tokens", "input_suffix_tokens", "state_offset", "generated_tokens")}


def compare_heads(full, selected):
    return {"label_logits_exact_equal": full.label_logits == selected.label_logits,
            "max_abs_label_logit_difference": max(abs(a-b) for a, b in zip(full.label_logits, selected.label_logits)),
            "probabilities_exact_equal": full.probabilities == selected.probabilities,
            "max_abs_probability_difference": max(abs(a-b) for a, b in zip(full.probabilities, selected.probabilities)),
            "argmax_equal": full.index == selected.index,
            "full_label_logits": full.label_logits, "selected_label_logits": selected.label_logits,
            "full_probabilities": full.probabilities, "selected_probabilities": selected.probabilities,
            "selected_label_mass": selected.label_mass,
            "selected_mass_available": selected.label_mass_available}


def profile_api(memory, question, options):
    """Measure existing sync boundaries without inserting an intermediate eval."""
    import mlx.core as mx
    import storage_bridge.store as store_module
    components = {}

    def instrument(obj, name, key):
        original = getattr(obj, name)
        def wrapper(*args, **kwargs):
            begin = time.perf_counter()
            try:
                return original(*args, **kwargs)
            finally:
                item = components.setdefault(key, {"calls": 0, "seconds": 0.0})
                item["calls"] += 1
                item["seconds"] += time.perf_counter() - begin
        return patch.object(obj, name, wrapper)

    backend = memory.backend
    backend.release_memory()
    with ExitStack() as stack:
        for obj, name, key in (
            (memory, "_check", "identity_source_guards"),
            (memory, "_entry", "metadata_lookup"),
            (memory, "_prepare", "query_tokenization_and_guards"),
            (memory, "_load", "verified_restore_total"),
            (store_module, "_file_digest", "payload_sha256_nested"),
            (backend, "load_state", "deserialize_materialize_nested"),
            (memory.readout, "forward", "native_backbone_and_readout"),
            (memory, "_release", "cleanup_total"),
            (gc, "collect", "python_cyclic_gc_nested"),
            (mx, "clear_cache", "mlx_allocator_clear_nested"),
        ):
            stack.enter_context(instrument(obj, name, key))
        backend.synchronize()
        before = mx.get_active_memory()
        mx.reset_peak_memory()
        begin = time.perf_counter()
        answer = memory.decide(question, options)
        backend.synchronize()
        seconds = time.perf_counter() - begin
        after, peak = mx.get_active_memory(), mx.get_peak_memory()
    return {"seconds_api_instrumented": seconds, "components_nested_not_additive": components,
            "active_before_bytes": before, "active_after_bytes": after, "peak_active_mlx_bytes": peak,
            "answer": signature(answer)}


def head_microprofile(memory, question, options):
    """Diagnostic head-only timings on one fixed materialized final hidden vector."""
    import mlx.core as mx
    from mlx_lm.generate import generation_stream
    from decision_memory_fast.readout import project_selected_logits

    backend = memory.backend
    entry = memory._entry()
    suffix, _, _, _ = memory._prepare(entry, question, options, False)
    state = memory._load(entry)
    with mx.stream(generation_stream):
        hidden = backend.model.model(mx.array(suffix, dtype=mx.int32)[None], cache=state)[:, -1:, :]
        mx.eval(hidden, [layer.state for layer in state])
    backend.synchronize()
    state = None
    backend.release_memory()  # The intentionally retained hidden vector is small.

    def calculate(kind, ids):
        with mx.stream(generation_stream):
            if kind == "full":
                values = (backend.model.model.embed_tokens.as_linear(hidden)
                          if backend.model.args.tie_word_embeddings else backend.model.lm_head(hidden))[0, 0].astype(mx.float32)
                norm = mx.logsumexp(values)
                labels = values[mx.array(ids, dtype=mx.int32)]
                valid = mx.all(mx.isfinite(values))
                mx.eval(norm, labels, valid)
            else:
                labels = project_selected_logits(backend.model, hidden, ids)
                valid = mx.all(mx.isfinite(labels))
                mx.eval(labels, valid)
        backend.synchronize()
        assert bool(valid.item())
        return labels.tolist()

    results = []
    for n in (4, 26):
        ids = memory.prompt._label_ids[:n]
        full = calculate("full", ids)
        selected = calculate("selected", ids)
        samples = {"full": [], "selected": []}
        for repetition in range(6):
            for kind in (("full", "selected") if repetition % 2 == 0 else ("selected", "full")):
                mx.clear_cache(); backend.synchronize()
                begin = time.perf_counter()
                calculate(kind, ids)
                samples[kind].append(time.perf_counter() - begin)
        results.append({"labels": n, "ids": ids, "seconds": samples,
                        "mean_seconds": {k: statistics.fmean(v) for k, v in samples.items()},
                        "full_logits": full, "selected_logits": selected,
                        "max_abs_label_logit_difference": max(abs(a-b) for a, b in zip(full, selected)),
                        "argmax_equal": max(range(n), key=full.__getitem__) == max(range(n), key=selected.__getitem__)})
    hidden = None
    backend.release_memory()
    return {"scope": "same materialized hidden; synchronized projection, finite check and small-label transfer; full includes vocabulary normalizer",
            "matrix_width": backend.model.args.hidden_size, "vocabulary_size": backend.model.args.vocab_size,
            "rows": results}


def verify_record(path):
    record = json.loads(path.read_text())
    assert record["model"] == "morriszjm/Tacit-4B"
    assert record["revision"] == "af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5"
    for item in record["files"]:
        file = Path(record["local_path"]) / item["name"]
        assert file.stat().st_size == item["bytes"] and digest(file) == item["sha256"]
    return record


def run_model(backend, root):
    import mlx.core as mx
    from decision_memory import DecisionMemory
    from decision_memory_fast import SelectedLabelMemory

    question = "Batch K passed dimensional inspection but its leak-test result is missing. Which action follows the rule?"
    options = ["release", "hold", "retest", "UNKNOWN"]
    policy = "Release a batch only when dimensional inspection and leak test both pass. A missing result requires hold."
    # Fixed synthetic diagnostics, not challenge development/holdout questions.
    texts = {"short": policy, "long": policy + "\n" + "Unrelated archive: sensor label violet was recorded on shelf nine.\n" * 150}
    stores, results, references = {}, {}, {}
    try:
        for length, text in texts.items():
            methods = {}
            for method, klass, cleanup in (
                ("full_standard", DecisionMemory, None),
                ("selected_standard", SelectedLabelMemory, "standard"),
                ("selected_refcount", SelectedLabelMemory, "refcount"),
            ):
                kwargs = {"cleanup_policy": cleanup} if cleanup else {}
                memory = klass(backend, root / length / method, 2 * 1024**3,
                               tenant_id="native-head-profile", version=length, **kwargs)
                stores[(length, method)] = memory
                memory.compile(text)
                memory.audit_prompt(question, options)
                methods[method] = memory.inspect()
            assert all(x["token_ids"] == methods["full_standard"]["token_ids"] for x in methods.values())
            assert all(x["operation_lengths"] == methods["full_standard"]["operation_lengths"] for x in methods.values())
            n = len(methods["full_standard"]["token_ids"])
            assert (n < 512) if length == "short" else (512 < n < backend.max_context_tokens - 512)
            answers = {method: stores[(length, method)].decide(question, options) for method in methods}
            standard, refcount = answers["selected_standard"], answers["selected_refcount"]
            assert signature(standard) == signature(refcount), "Cleanup changed selected-head answer"
            references[length] = signature(standard)
            for method in ("selected_standard", "selected_refcount"):
                replay = stores[(length, method)].decide_fresh(question, options, mode="replay")
                assert signature(answers[method]) == signature(replay), "Selected-head disk/replay differs"
                assert answers[method].label_mass is None and answers[method].full_logprobs is None
                assert answers[method].generated_tokens == 0
            profiles = {method: profile_api(stores[(length, method)], question, options) for method in methods}
            for method, profile in profiles.items():
                assert profile["answer"] == signature(answers[method]), "Instrumentation changed answer"
            heads = head_microprofile(stores[(length, "selected_standard")], question, options)
            results[length] = {"prefix_tokens": n, "suffix_tokens": standard.input_suffix_tokens,
                               "head_comparison": compare_heads(answers["full_standard"], standard),
                               "cleanup_answers_exact_equal": True, "selected_disk_replay_exact_equal": True,
                               "profiles": profiles, "head_microprofile": heads,
                               "snapshots": {k: v["snapshot_id"] for k, v in methods.items()}}
        # Warm both paths, then clear external diagnostic state once. There is
        # deliberately no caller GC/allocator clearing between these 100 calls.
        for length in texts:
            stores[(length, "selected_refcount")].decide(question, options)
        backend.release_memory()
        baseline = mx.get_active_memory()
        gc_before = gc.get_stats()
        samples = []
        answers_equal = True
        for i in range(100):
            length = "short" if i % 2 == 0 else "long"
            memory = stores[(length, "selected_refcount")]
            begin = time.perf_counter()
            answer = memory.decide(question, options)
            seconds = time.perf_counter() - begin
            answers_equal = answers_equal and signature(answer) == references[length]
            samples.append({"call": i, "length": length, "seconds_api": seconds,
                            "active_after_bytes": mx.get_active_memory()})
            if (i + 1) % 25 == 0:
                print(json.dumps({"stage": "refcount_plateau", "calls": i + 1}), flush=True)
        active = [s["active_after_bytes"] for s in samples]
        limit = 1024**2  # Prespecified allowance for bounded native bookkeeping.
        plateau = max(active) - baseline <= limit and max(active[50:]) - min(active[50:]) <= limit
        assert answers_equal, "Repeated refcount calls changed the selected-head answer"
        assert plateau, "Repeated refcount calls exceeded the fixed active-allocation plateau bound"
        return {"lengths": results, "refcount_answers_equal": answers_equal,
                "refcount_plateau_passed": plateau,
                "plateau": {"calls": 100, "baseline_active_bytes": baseline,
                            "max_active_growth_bytes": max(active) - baseline,
                            "last_50_range_bytes": max(active[50:]) - min(active[50:]),
                            "allowed_growth_and_range_bytes": limit, "samples": samples,
                            "automatic_gc_enabled": gc.isenabled(), "gc_stats_before": gc_before,
                            "gc_stats_after": gc.get_stats(),
                            "scope": "MLX active allocations only; no caller cleanup between calls; not an OS-RAM proof"}}
    finally:
        for memory in stores.values():
            memory.close()
        backend.release_memory()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-native", action="store_true")
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument("--record", type=Path)
    choice.add_argument("--tiny-random", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_native:
        parser.error("Exclusive GPU execution requires --run-native")
    with (ROOT / ".gpu-suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from decision_memory import execution_policy as old_policy
        from decision_memory_fast import execution_policy
        from storage_bridge.mlx_backend import MLXBackend
        from mlx_lm.utils import maybe_set_recommended_wired_limit
        import mlx.core as mx
        source_guard = {"base": old_policy(), "selected": execution_policy(), "probe_sha256": digest(__file__)}
        output = {"schema": "selected-label-native-probe-v1", "passed": False,
                  "model_record_sha256": digest(args.record) if args.record else None,
                  "refcount_plateau_passed": False, "refcount_answers_equal": False,
                  "source_identity": source_guard, "variants": [],
                  "scope": "actual pinned Tacit diagnostic" if args.record else "tiny random plumbing only; not capability or deployed-model latency"}
        old_limit = maybe_set_recommended_wired_limit()
        backend = None
        try:
            record = verify_record(args.record) if args.record else None
            with tempfile.TemporaryDirectory(prefix="selected-head-probe-") as tmp:
                root = Path(tmp)
                for dtype in (["bfloat16"] if record else ["bfloat16", "float32"]):
                    if record:
                        path = Path(record["local_path"])
                        model_record = record
                    else:
                        from decision_memory_native_checks.check import build_tiny_model, DEFAULT_TOKENIZER
                        path = root / f"random-{dtype}"
                        model_record = build_tiny_model(path, DEFAULT_TOKENIZER, dtype)
                    backend = MLXBackend(path, dtype="native", chunk_size=512)
                    result = run_model(backend, root / dtype)
                    output["variants"].append({"dtype": dtype, "model": model_record,
                                               "model_identity": backend.identity, **result})
                    backend.release_memory()
                    backend = None
                    gc.collect(); mx.clear_cache(); mx.synchronize()
            assert source_guard == {"base": old_policy(), "selected": execution_policy(), "probe_sha256": digest(__file__)}
            output["refcount_plateau_passed"] = all(v["refcount_plateau_passed"] for v in output["variants"])
            output["refcount_answers_equal"] = all(v["refcount_answers_equal"] for v in output["variants"])
            output["temporary_stores_removed"] = True
            output["passed"] = True
        except Exception as error:
            output["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            if backend is not None:
                backend.release_memory()
            if old_limit is not None:
                mx.set_wired_limit(old_limit)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        print(json.dumps({k: output[k] for k in ("passed", "model_record_sha256", "refcount_plateau_passed", "refcount_answers_equal")}))


if __name__ == "__main__":
    main()
