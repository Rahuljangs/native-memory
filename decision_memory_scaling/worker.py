"""Fresh-process compilation, reopened probability audit, or uninstrumented timing.

This module does not read the scoring oracle. All query inputs come from dataset.
"""
from __future__ import annotations

import argparse
from dataclasses import asdict, is_dataclass
import hashlib
import json
import os
from pathlib import Path
import shutil
import time

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--mode", choices=("prepare", "evaluate", "timing"), required=True)
    args = parser.parse_args()
    root = args.root.resolve(strict=True)
    from decision_memory_scaling.run import digest, guard, verify_model, write_json
    from decision_memory_scaling.protocol import answer_signature, WARMUP_QUESTION
    protocol = guard(root)
    if (root / (args.mode + ".json")).exists():
        raise RuntimeError("Refusing to replace completed output")
    dataset = json.loads((root / "dataset.json").read_text())
    record = json.loads((root / "model_record.json").read_text())
    verify_model(record)
    from decision_memory import DecisionMemory
    from storage_bridge.mlx_backend import MLXBackend
    from mlx_lm.utils import maybe_set_recommended_wired_limit
    import mlx.core as mx
    import numpy as np

    old_limit = maybe_set_recommended_wired_limit()
    backend = None
    budget = 2 * 1024**3
    started = time.perf_counter()
    try:
        backend = MLXBackend(record["local_path"], dtype="native", chunk_size=512)
        common = {"schema": "decision-memory-scaling-results-v1", "mode": args.mode, "pid": os.getpid(),
                  "model_startup_seconds": time.perf_counter() - started, "record": record,
                  "identity": backend.identity, "protocol_sha256": digest(root / "protocol.json"),
                  "source_sha256": protocol["source_sha256"],
                  "dataset_sha256": protocol["frozen_files"]["dataset.json"],
                  "mlx_active_after_load_bytes": mx.get_active_memory(),
                  "wired_policy_applied": old_limit is not None, "disk_budget_per_store": budget}
        print(json.dumps({"stage": args.mode, "loaded": True, "pid": os.getpid()}), flush=True)
        specs = {m["id"]: m for m in dataset["memories"]}
        specs["empty/v1"] = {"id": "empty/v1", "tenant_id": "empty", "version": "v1", "state_text": ""}
        memories, constructions = {}, {}

        def open_memory(mid, directory=None, tenant=None, version=None):
            spec = specs[mid]
            return DecisionMemory(backend, directory or root / "stores" / mid, budget,
                                  tenant_id=tenant or spec["tenant_id"], version=version or spec["version"])

        def payloads(mid):
            return {str(p.relative_to(root)): {"sha256": digest(p), "bytes": p.stat().st_size}
                    for p in sorted((root / "stores" / mid).rglob("*.safetensors"))}

        def pack(result):
            data = asdict(result) if is_dataclass(result) else dict(result)
            full = data.pop("full_logprobs", None)
            if full is None:
                data.update(full_probability_sha256=None, full_probability_dtype=None, full_probability_shape=None)
            else:
                array = np.asarray(full, dtype="<f4")
                if array.ndim != 1 or not np.all(np.isfinite(array)):
                    raise RuntimeError("Invalid full vocabulary log-probabilities")
                data.update(full_probability_sha256=hashlib.sha256(array.tobytes()).hexdigest(),
                            full_probability_dtype="float32-little-endian", full_probability_shape=list(array.shape))
            return data, full

        def invoke(memory, case, condition, rotation, capture=False, timed=False):
            options = [case["options"][i] for i in rotation]
            backend.release_memory(); backend.synchronize()
            metrics = None
            if timed:
                before = mx.get_active_memory(); mx.reset_peak_memory()
            audit = None
            old_forward, old_load, old_prefill, old_generate = (memory.readout.forward, backend.load_state,
                                                              backend.prefill, backend.generate)
            if args.mode == "evaluate":
                audit = {"loads": 0, "prefill_lengths": [], "readouts": [], "generate_calls": 0}
                def audited_forward(adapter, state, tokens, labels, capture_logprobs=False):
                    audit["readouts"].append({"start_offset": backend.offset(state), "input_tokens": len(tokens),
                                              "label_token_ids": list(labels), "capture": capture_logprobs})
                    return old_forward(adapter, state, tokens, labels, capture_logprobs)
                def audited_load(*pos, **kw):
                    audit["loads"] += 1
                    return old_load(*pos, **kw)
                def audited_prefill(state, tokens):
                    audit["prefill_lengths"].append(len(tokens))
                    return old_prefill(state, tokens)
                def audited_generate(*pos, **kw):
                    audit["generate_calls"] += 1
                    raise RuntimeError("Typed readout attempted autoregressive generation")
                memory.readout.forward, backend.load_state = audited_forward, audited_load
                backend.prefill, backend.generate = audited_prefill, audited_generate
            try:
                start = time.perf_counter()
                if condition in ("fresh_full", "fresh_replay", "no_memory"):
                    result = memory.decide_fresh(case["question"], options,
                        mode="replay" if condition == "fresh_replay" else "full", capture_logprobs=capture)
                else:
                    result = memory.decide(case["question"], options, capture_logprobs=capture)
                backend.synchronize()
                seconds = time.perf_counter() - start
            finally:
                memory.readout.forward, backend.load_state = old_forward, old_load
                backend.prefill, backend.generate = old_prefill, old_generate
            if timed:
                metrics = {"active_before_bytes": before, "active_after_bytes": mx.get_active_memory(),
                           "peak_bytes": mx.get_peak_memory(), "reset_peak": True,
                           "scope": "MLX active allocations including model; not OS RAM"}
            data, full = pack(result)
            if data["generated_tokens"] != 0:
                raise RuntimeError("Typed readout must not generate text")
            return {"answer": data, "seconds_api": seconds, "memory_metrics": metrics,
                    "execution_audit": audit}, full

        def selected(case, condition):
            mid = "empty/v1" if condition == "no_memory" else (
                case["swapped_memory_id"] if condition == "disk_swapped" else case["memory_id"])
            return memories[mid]

        for mid in specs:
            start = time.perf_counter()
            memories[mid] = open_memory(mid)
            constructions[mid] = time.perf_counter() - start

        if args.mode == "prepare":
            rows = []
            for mid, spec in specs.items():
                save_times = []
                old_save = backend.save_state
                def measured_save(*pos, **kw):
                    begin = time.perf_counter()
                    value = old_save(*pos, **kw)
                    backend.synchronize()
                    save_times.append(time.perf_counter() - begin)
                    return value
                backend.save_state = measured_save
                backend.release_memory(); mx.reset_peak_memory()
                begin = time.perf_counter()
                try:
                    receipt = memories[mid].compile(spec["state_text"])
                    backend.synchronize()
                finally:
                    backend.save_state = old_save
                elapsed, peak = time.perf_counter() - begin, mx.get_peak_memory()
                info = memories[mid].inspect()
                rows.append({"memory_id": mid, "construction_seconds": constructions[mid],
                             "compile_and_save_seconds": elapsed,
                             "nested_backend_save_seconds": save_times,
                             "compile_peak_mlx_bytes": peak, "inspect": info,
                             "receipt": asdict(receipt) if is_dataclass(receipt) else receipt,
                             "payloads": payloads(mid)})
                write_json(root / "partial_prepare.json", {**common, "memories": rows})
                print(json.dumps({"stage": "prepare", "memory": mid, "seconds": elapsed}), flush=True)
            write_json(root / "prepare.json", {**common, "memories": rows})
            return

        prepared = json.loads((root / "prepare.json").read_text())
        if prepared["pid"] == os.getpid() or prepared["identity"] != backend.identity:
            raise RuntimeError("Preparation was not an identical-model separate process")
        before_payloads = {mid: payloads(mid) for mid in specs}
        for item in prepared["memories"]:
            if before_payloads[item["memory_id"]] != item["payloads"]:
                raise RuntimeError("Persisted snapshot changed after preparation")
        common.update(prepare_pid=prepared["pid"], prepare_sha256=digest(root / "prepare.json"),
                      process_reopen_verified=True, construction_seconds=constructions,
                      inspect={mid: memory.inspect() for mid, memory in memories.items()})
        cases = {case["id"]: case for case in dataset["cases"]}
        rotations = dataset["rotations"]

        if args.mode == "evaluate":
            # Fail-closed probes on independent copies never touch measured stores.
            protections = []
            mid = dataset["memories"][0]["id"]
            for kind in ("tenant", "version", "tamper"):
                destination = root / "protection_copies" / kind
                shutil.copytree(root / "stores" / mid, destination)
                before_copy = {str(p.relative_to(destination)): digest(p) for p in destination.rglob("*.safetensors")}
                if kind == "tamper":
                    path = next(destination.rglob("*.safetensors"))
                    with path.open("r+b") as handle:
                        handle.seek(-1, 2); last = handle.read(1); handle.seek(-1, 2)
                        handle.write(bytes([last[0] ^ 1]))
                caught, probe = None, None
                try:
                    probe = open_memory(mid, destination, tenant="wrong-tenant" if kind == "tenant" else None,
                                        version="wrong-version" if kind == "version" else None)
                    if kind == "tamper":
                        probe.decide(WARMUP_QUESTION, dataset["options"])
                except Exception as exc:
                    caught = {"type": type(exc).__name__, "message": str(exc)}
                finally:
                    if probe is not None:
                        probe.close()
                if caught is None:
                    raise RuntimeError(f"Protection did not reject {kind}")
                expected_error = "DecisionStateUnavailable" if kind == "tamper" else "DecisionIdentityMismatch"
                if caught["type"] != expected_error:
                    raise RuntimeError(f"Unexpected protection error: {caught}")
                protections.append({"kind": kind, "rejected": True, "exception": caught,
                                    "copy_payloads_before": before_copy})
            write_json(root / "protections.json", {**common, "checks": protections})
            rows = []
            for plan in protocol["accuracy_plan"]:
                case, rotation = cases[plan["case_id"]], rotations[plan["rotation"]]
                answers, fulls = {}, {}
                prompt_audits = {}
                for condition in plan["order"]:
                    native_ids = selected(case, condition).audit_prompt(case["question"],
                        [case["options"][i] for i in rotation])
                    prompt_audits[condition] = {"native_prompt_tokens": len(native_ids),
                        "native_prompt_tokens_sha256": hashlib.sha256(
                            json.dumps(native_ids, separators=(",", ":")).encode()).hexdigest(),
                        "compiled_prefix_equals_native_prompt_prefix": True}
                    capture = plan["rotation"] == 0 and condition in ("disk_correct", "fresh_full")
                    answers[condition], fulls[condition] = invoke(selected(case, condition), case, condition,
                                                                  rotation, capture=capture)
                parity = None
                if plan["rotation"] == 0:
                    replay, full = invoke(memories[case["memory_id"]], case, "fresh_replay", rotation, capture=True)
                    correct = fulls["disk_correct"]
                    full_once = fulls["fresh_full"]
                    if not (len(correct) == len(full) == len(full_once)):
                        raise RuntimeError("Vocabulary shape changed")
                    parity = {"fresh_replay": replay,
                              "disk_replay_full_vocabulary_equal": correct == full,
                              "full_once_equal": correct == full_once,
                              "full_once_max_abs_logprob_difference": max(abs(a-b) for a, b in zip(correct, full_once)),
                              "replay_max_abs_logprob_difference": max(abs(a-b) for a, b in zip(correct, full))}
                row = {**plan, "answers": answers, "parity": parity, "prompt_audits": prompt_audits}
                rows.append(row)
                write_json(root / "partial_evaluate.json", {**common, "rows": rows, "protections": protections})
                if parity and not parity["disk_replay_full_vocabulary_equal"]:
                    raise RuntimeError("Same-schedule disk/replay full-probability parity failed; partial evidence saved")
                del fulls
                print(json.dumps({"stage": "evaluate", "done": len(rows), "total": len(protocol["accuracy_plan"]),
                                  "rotation": plan["rotation"]}), flush=True)
            result = {**common, "rows": rows, "protections": protections}
        else:
            evaluated = json.loads((root / "evaluate.json").read_text())
            if evaluated["pid"] in (os.getpid(), prepared["pid"]):
                raise RuntimeError("Timing must use a third process")
            references = {row["case_id"]: row for row in evaluated["rows"] if row["rotation"] == 0}
            warmups = []
            for mid in [m["id"] for m in dataset["memories"]]:
                for condition in ("fresh_full", "disk_correct", "no_memory"):
                    warmup = {"question": WARMUP_QUESTION, "options": dataset["options"]}
                    answer, _ = invoke(memories["empty/v1" if condition == "no_memory" else mid],
                                       warmup, condition, rotations[0])
                    warmups.append({"memory_id": mid, "condition": condition, **answer})
            rows = []
            for plan in protocol["timing_plan"]:
                case = cases[plan["case_id"]]
                answers = {}
                for condition in plan["order"]:
                    answer, _ = invoke(selected(case, condition), case, condition, rotations[0], timed=True)
                    answer["matches_evaluation"] = answer_signature(answer["answer"]) == answer_signature(
                        references[case["id"]]["answers"][condition]["answer"])
                    answers[condition] = answer
                rows.append({**plan, "answers": answers})
                write_json(root / "partial_timing.json", {**common, "rows": rows, "warmups": warmups,
                                                          "evaluate_pid": evaluated["pid"]})
                print(json.dumps({"stage": "timing", "done": len(rows), "total": len(protocol["timing_plan"])}), flush=True)
            result = {**common, "rows": rows, "warmups": warmups, "evaluate_pid": evaluated["pid"],
                      "evaluate_sha256": digest(root / "evaluate.json")}
        after_payloads = {mid: payloads(mid) for mid in specs}
        result["payload_integrity"] = {"before": before_payloads, "after": after_payloads,
                                       "unchanged": before_payloads == after_payloads}
        if before_payloads != after_payloads:
            raise RuntimeError("Stored KV payload changed during queries")
        guard(root)
        write_json(root / (args.mode + ".json"), result)
    except Exception as exc:
        write_json(root / ("failure_" + args.mode + ".json"),
                   {"mode": args.mode, "pid": os.getpid(), "type": type(exc).__name__, "message": str(exc)})
        raise
    finally:
        for memory in locals().get("memories", {}).values():
            memory.close()
        if backend is not None:
            backend.release_memory()
        if old_limit is not None:
            mx.set_wired_limit(old_limit)


if __name__ == "__main__":
    main()
