"""Explicit GPU-locked actual-model verification of activated sessions.

Diagnostic plumbing/timing only. Immutable-file trust is narrower than hashing
each request; this probe does not claim equivalence against adversarial writers.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict
import fcntl
import gc
import hashlib
import json
import os
from pathlib import Path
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


def answer_digest(answer):
    from decision_memory_fast.native_probe import signature
    from storage_bridge.store import canonical_json
    return hashlib.sha256(canonical_json(signature(answer)).encode()).hexdigest()


def source_identity():
    from decision_memory import execution_policy as base
    from decision_memory_fast import execution_policy as selected
    from decision_memory_verified import execution_policy as session
    return {"base": base(), "selected": selected(), "session": session(),
            "probe_sha256": digest(__file__)}


def expect_invalid(memory, question, options):
    from decision_memory_verified import SessionInvalidated
    fd = memory._pin.fd
    failures = []
    for _ in range(2):
        try:
            memory.decide(question, options)
        except SessionInvalidated:
            failures.append(True)
        else:
            raise AssertionError("Mutation produced a successful decision")
    try:
        os.fstat(fd)
    except OSError:
        closed = True
    else:
        raise AssertionError("Invalidated session retained its descriptor")
    assert memory._pin is None
    return {"two_attempts_failed_closed": failures, "descriptor_closed": closed}


def run(backend, root):
    import mlx.core as mx
    from decision_memory_fast import SelectedLabelMemory
    from decision_memory_verified import SessionVerifiedMemory, SessionNotActive
    from decision_memory_verified.pin import descriptor_digest
    from decision_memory_fast.native_probe import signature, profile_api

    question = "Batch K passed dimensional inspection but its leak-test result is missing. Which action follows the rule?"
    options = ["release", "hold", "retest", "UNKNOWN"]
    policy = "Release a batch only when dimensional inspection and leak test both pass. A missing result requires hold."
    texts = {"short": policy, "long": policy + "\n" + "Unrelated archive: sensor label violet was recorded on shelf nine.\n" * 150}
    memories, references, lengths = {}, {}, {}
    try:
        with patch("decision_memory_verified.pin.descriptor_digest", wraps=descriptor_digest) as scan:
            for length, text in texts.items():
                for method, cls in (("always_verified", SelectedLabelMemory), ("session_verified", SessionVerifiedMemory)):
                    memory = cls(backend, root / length / method, 2 * 1024**3,
                                 tenant_id="verified-session-probe", version=length, cleanup_policy="refcount")
                    memories[length, method] = memory
                    memory.compile(text)
                    memory.audit_prompt(question, options)
                standard, session = memories[length, "always_verified"], memories[length, "session_verified"]
                try:
                    session.decide(question, options)
                except SessionNotActive:
                    pass
                else:
                    raise AssertionError("Inactive session answered")
                start = time.perf_counter(); receipt = session.activate(); elapsed = time.perf_counter() - start
                assert session.activate() == receipt
                a, b = standard.inspect(), session.inspect()
                assert a["token_ids"] == b["token_ids"] and a["operation_lengths"] == b["operation_lengths"]
                full_hash_answer = standard.decide(question, options)
                with patch("storage_bridge.store._file_digest", side_effect=AssertionError("Unexpected query payload rehash")):
                    activated_answer = session.decide(question, options)
                    replay = session.decide_fresh(question, options, mode="replay")
                assert signature(full_hash_answer) == signature(activated_answer) == signature(replay)
                references[length] = answer_digest(full_hash_answer)
                profiles = {"always_verified": profile_api(standard, question, options),
                            "session_verified": profile_api(session, question, options)}
                assert profiles["always_verified"]["answer"] == profiles["session_verified"]["answer"] == signature(activated_answer)
                lengths[length] = {"prefix_tokens": len(a["token_ids"]), "operation_lengths": a["operation_lengths"],
                                   "activation_seconds": elapsed, "activation_receipt": asdict(receipt),
                                   "always_verified_answer": signature(full_hash_answer),
                                   "session_answer": signature(activated_answer),
                                   "reference_answer_sha256": references[length],
                                   "same_operation_replay_exact": True, "profiles": profiles}
            assert scan.call_count == 2
            # No caller cleanup/GC between repetitions. Automatic GC remains enabled.
            backend.release_memory(); baseline = mx.get_active_memory(); gc_before = gc.get_stats()
            samples = []
            with patch("storage_bridge.store._file_digest", side_effect=AssertionError("Unexpected query payload rehash")):
                for index in range(100):
                    length = "short" if index % 2 == 0 else "long"
                    start = time.perf_counter()
                    answer = memories[length, "session_verified"].decide(question, options)
                    elapsed = time.perf_counter() - start
                    observed = answer_digest(answer)
                    assert observed == references[length]
                    samples.append({"call": index, "length": length, "seconds_api": elapsed,
                                    "answer_sha256": observed, "active_after_bytes": mx.get_active_memory()})
                    if (index + 1) % 25 == 0:
                        print(json.dumps({"stage": "session_plateau", "calls": index + 1}), flush=True)
            assert scan.call_count == 2
            active = [s["active_after_bytes"] for s in samples]; limit = 1024**2
            assert max(active) - baseline <= limit and max(active[50:]) - min(active[50:]) <= limit
            plateau = {"calls": 100, "baseline_active_bytes": baseline, "max_active_growth_bytes": max(active) - baseline,
                       "last_50_range_bytes": max(active[50:]) - min(active[50:]), "allowed_growth_and_range_bytes": limit,
                       "samples": samples, "automatic_gc_enabled": gc.isenabled(),
                       "gc_stats_before": gc_before, "gc_stats_after": gc.get_stats()}
            # Native mmap/deserialization path rejects same-size mutation even if
            # a writer restores mtime. A separate long snapshot tests DB digest drift.
            short = memories["short", "session_verified"]
            path = short._pin.path; before = path.stat()
            with path.open("r+b") as stream:
                byte = stream.read(1); stream.seek(0); stream.write(bytes([byte[0] ^ 1])); stream.flush(); os.fsync(stream.fileno())
            os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
            assert path.stat().st_size == before.st_size and path.stat().st_mtime_ns == before.st_mtime_ns
            assert path.stat().st_ctime_ns != before.st_ctime_ns
            mutations = {"same_size_restored_mtime": expect_invalid(short, question, options)}
            long = memories["long", "session_verified"]
            long.store._db.execute("UPDATE entries SET payload_sha256=? WHERE key=?", ("0" * 64, long._pin.key))
            long.store._db.commit()
            mutations["db_payload_digest"] = expect_invalid(long, question, options)
            return {"lengths": lengths, "activation_hash_calls": scan.call_count,
                    "session_answers_equal": True, "session_plateau_passed": True,
                    "no_per_query_payload_hash": True, "mutation_checks_passed": True,
                    "mutations": mutations, "plateau": plateau}
    finally:
        for memory in memories.values(): memory.close()
        backend.release_memory()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-native", action="store_true")
    parser.add_argument("--record", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.run_native: parser.error("Exclusive native execution requires --run-native")
    with (ROOT / ".gpu-suite.lock").open("a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        from decision_memory_fast.native_probe import verify_record
        from storage_bridge.mlx_backend import MLXBackend
        from mlx_lm.utils import maybe_set_recommended_wired_limit
        import mlx.core as mx
        sources = source_identity()
        output = {"schema": "verified-session-native-probe-v1", "passed": False,
                  "model_record_sha256": digest(args.record), "source_identity": sources,
                  "session_answers_equal": False, "session_plateau_passed": False,
                  "mutation_checks_passed": False,
                  "scope": "actual pinned Tacit; trusted immutable-file session, not arbitrary-writer cryptographic equivalence"}
        previous = maybe_set_recommended_wired_limit(); backend = None
        try:
            record = verify_record(args.record)
            backend = MLXBackend(record["local_path"], dtype="native", chunk_size=512)
            output["model_identity"] = backend.identity
            with tempfile.TemporaryDirectory(prefix="verified-session-probe-") as directory:
                output.update(run(backend, Path(directory)))
            assert sources == source_identity()
            output["temporary_stores_removed"] = True
            output["passed"] = True
        except Exception as error:
            output["error"] = {"type": type(error).__name__, "message": str(error)}
            raise
        finally:
            if backend is not None: backend.release_memory()
            if previous is not None: mx.set_wired_limit(previous)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            args.output.write_text(json.dumps(output, indent=2, allow_nan=False) + "\n")
        print(json.dumps({key: output[key] for key in ("passed", "session_answers_equal", "session_plateau_passed", "mutation_checks_passed")}))


if __name__ == "__main__": main()
