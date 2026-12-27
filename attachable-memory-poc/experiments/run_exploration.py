"""Exploratory .nmem experiments with frozen fixtures and raw model receipts.

Use --config models.local.json --output runs/<new> to run. Existing output
directories are refused. All MLX runs share the caller-specified GPU lock.
The second model runs decisions only, to check representation sensitivity.
"""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import statistics
import subprocess
import sys
import time

from attachable_memory import MemoryFile
from attachable_memory.host import INSTRUCTION, NativeMemoryHost
from exploration_fixtures import decision_worlds, document_fixture, policy_answer

ROOT = Path(__file__).resolve().parents[1]
STAGES = ["base", "hypothetical", "return_to_base", "correction", "deletion"]
REPRESENTATIONS = ["event_history", "effective_with_old_advice", "dependency_validated"]


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def read(path):
    return json.loads(Path(path).read_text())


def append(path, row):
    with Path(path).open("a") as stream:
        stream.write(json.dumps(row) + "\n")
        stream.flush()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def check_sources(protocol):
    for relative, expected in protocol["source_hashes"].items():
        if sha(ROOT / relative) != expected:
            raise RuntimeError(f"Frozen source changed: {relative}")


def norm(text):
    return text.strip().strip("\"'").rstrip(".").casefold()


def infer_text(backend, text, question, max_tokens=24):
    start = time.perf_counter()
    chat = [{"role": "system", "content": INSTRUCTION + text}, {"role": "user", "content": question}]
    prefix = list(backend.tokenizer.apply_chat_template(chat[:1], tokenize=True, return_dict=False,
                  add_generation_prompt=False, enable_thinking=False))
    full = list(backend.tokenizer.apply_chat_template(chat, tokenize=True, return_dict=False,
                add_generation_prompt=True, enable_thinking=False))
    if full[:len(prefix)] != prefix:
        raise ValueError("Unstable template")
    if len(full) + max_tokens > backend.max_context_tokens:
        raise ValueError("Context overflow")
    state = backend.new_state()
    for offset in range(0, len(prefix), backend.chunk_size):
        backend.prefill(state, prefix[offset:offset+backend.chunk_size])
    result = backend.generate(state, full[len(prefix):], max_tokens)
    text = backend.tokenizer.decode(result.token_ids, skip_special_tokens=True).strip()
    elapsed = time.perf_counter()-start
    del state
    return {"text": text, "token_ids": result.token_ids, "prefix_tokens": len(prefix),
            "request_seconds_including_decode": elapsed}


def decisions(backend, directory):
    rows = []
    rng = random.Random(20261227)
    for world in decision_worlds():
        with MemoryFile(directory / (world["id"] + ".nmem")) as memory:
            memory.put("rule", world["rule"], source="frozen-policy")
            memory.put("state", world["state"], source="initial-observation")
            memory.put("advice", {"decision": world["old_advice"], "depends_on": world["state"]},
                       source="deterministic-policy-evaluation")
            events = [{"sequence": 0, "state": world["state"]}]
            for stage in STAGES:
                override = {"state": world["changed"]} if stage == "hypothetical" else None
                if stage == "correction":
                    memory.put("state", world["changed"], source="confirmed-correction")
                    events.append({"sequence": 1, "state": world["changed"]})
                if stage == "deletion":
                    memory.delete("state")
                    events.append({"sequence": 2, "state": None, "action": "delete"})
                before = memory.snapshot().digest
                effective = {r["key"]: r["value"] for r in memory.snapshot(overrides=override).records}
                current = effective.get("state")
                gold_state = (None if stage == "deletion" else world["changed"]
                              if stage in {"hypothetical", "correction"} else world["state"])
                expected = policy_answer(world["kind"], gold_state)
                if current != gold_state:
                    raise AssertionError("Stored effective state differs from independent fixture state")
                advice_valid = current == world["state"]
                common = {"rule": world["rule"], "missing_state_means": "UNKNOWN"}
                payloads = {
                    "event_history": {**common, "events_in_order": events,
                                      "advice_from_sequence_0": world["old_advice"],
                                      "temporary_override": override},
                    "effective_with_old_advice": {**common, "effective_state": current,
                                                  "advice_from_initial_state": effective["advice"]},
                    "dependency_validated": {**common, "effective_state": current,
                                             "valid_advice": world["old_advice"] if advice_valid else None},
                }
                # Plain JSON is a capability-equivalent representation control:
                # an independently constructed current state yields the exact
                # same model input. File format alone cannot improve this answer.
                json_control = {**common, "effective_state": gold_state,
                                "valid_advice": world["old_advice"] if gold_state == world["state"] else None}
                if json_control != payloads["dependency_validated"]:
                    raise AssertionError("Plain JSON control differs from .nmem effective input")
                question = "Apply the rule to the latest effective state. Historical advice is not authoritative. "
                if override:
                    question += "For this question only, replace the state with " + json.dumps(world["changed"]) + ". "
                question += "If state is missing or deleted, answer UNKNOWN. Reply with only the decision word."
                order = list(REPRESENTATIONS)
                rng.shuffle(order)
                for representation in order:
                    rendered = json.dumps(payloads[representation], sort_keys=True, separators=(",", ":"))
                    answer = infer_text(backend, rendered, question)
                    row = {"world": world["id"], "stage": stage, "representation": representation,
                           "expected": expected, "advice_valid": advice_valid, "prompt_memory": rendered,
                           "plain_json_control_identical": representation == "dependency_validated",
                           "question": question, "exact_correct": norm(answer["text"]) == norm(expected), **answer}
                    rows.append(row)
                    append(directory / "decisions.jsonl", row)
                    print(json.dumps({"experiment": "decisions", "world": world["id"], "stage": stage,
                                      "representation": representation, "answer": answer["text"], "expected": expected}), flush=True)
                if before != memory.snapshot().digest:
                    raise AssertionError("Hypothetical inference changed persisted facts")
    return rows


def citation_score(text, case):
    parts = text.strip().split("|")
    answer = parts[0].strip()
    citations = sorted(p.strip() for p in parts[1].strip().rstrip(".").split(",")) if len(parts) == 2 else []
    expected_citations = sorted(case["support"]) or ["NONE"]
    return {"answer_correct": norm(answer) == norm(case["expected"]),
            "citation_correct": citations == expected_citations,
            "joint_correct": norm(answer) == norm(case["expected"]) and citations == expected_citations}


def retrieval(backend, directory):
    from attachable_memory.views import BM25Retriever, ViewMemoryHost
    fixture = document_fixture()
    rows = []
    started = time.perf_counter()
    with MemoryFile(directory / "documents.nmem") as memory:
        for key, value in fixture["documents"].items():
            memory.put(key, value, source=key, scope="documents")
        ingest = time.perf_counter()-started
        facts_size = memory.path.stat().st_size
        retriever = BM25Retriever(memory, scope="documents")
        host = ViewMemoryHost(backend, artifact_max_entries=32, artifact_max_bytes=1024**3,
                              hot_max_entries=4, hot_max_bytes=256*1024**2)
        questions = fixture["questions"]
        for i, case in enumerate(questions):
            question = case["query"] + " Reply VALUE|source-key,source-key using all supporting source keys. If absent, reply UNKNOWN|NONE. No other text."
            modes = ["full_fresh", "rag_fresh", "rag_disk", "rag_hot", "linked_fresh"]
            # Rotating method order balances early/late placement over cases.
            modes = modes[i % len(modes):] + modes[:i % len(modes)]
            for method in modes:
                start = time.perf_counter()
                keys = None if method == "full_fresh" else retriever.select(case["query"], k=3)
                if method == "linked_fresh":
                    # One deterministic link expansion, using stored source metadata,
                    # not gold support labels or hidden answer text.
                    selected = set(keys)
                    for key in list(keys):
                        selected.update(fixture["documents"][key].get("links", []))
                    keys = sorted(selected)
                retrieval_finished = time.perf_counter()
                mode = {"full_fresh": "fresh", "rag_fresh": "fresh", "rag_disk": "disk", "rag_hot": "hot", "linked_fresh": "fresh"}[method]
                result = host.ask(memory, question, scope="documents", keys=keys, mode=mode, max_tokens=48)
                elapsed = time.perf_counter()-start
                selected = list(fixture["documents"]) if keys is None else keys
                row = {"case": case["id"], "kind": case["kind"], "method": method, "repeat": False,
                       "expected": case["expected"], "support": case["support"], "selected": selected,
                       "support_complete": set(case["support"]).issubset(selected),
                       "retrieval_seconds": retrieval_finished-start, "wall_seconds": elapsed,
                       **result.to_dict(), **citation_score(result.text, case)}
                rows.append(row)
                append(directory / "retrieval.jsonl", row)
                print(json.dumps({"experiment": "retrieval", "case": case["id"], "method": method,
                                  "cache": result.cache_source, "correct": row["joint_correct"],
                                  "text": result.text, "seconds": round(elapsed, 3)}), flush=True)
            # An immediate repeated request exposes actual hits separately from misses.
            if i < 8:
                for method in ["rag_fresh", "rag_disk", "rag_hot"]:
                    start = time.perf_counter()
                    keys = retriever.select(case["query"], k=3)
                    result = host.ask(memory, question, scope="documents", keys=keys,
                                      mode=method.split("_")[1], max_tokens=48)
                    row = {"case": case["id"], "kind": case["kind"], "method": method,
                                 "repeat": True, "expected": case["expected"], "support": case["support"],
                                 "selected": keys, "support_complete": set(case["support"]).issubset(keys),
                                 "wall_seconds": time.perf_counter()-start, **result.to_dict(),
                                 **citation_score(result.text, case)}
                    rows.append(row)
                    append(directory / "retrieval.jsonl", row)
        return {"rows": rows, "ingest_seconds": ingest, "facts_file_bytes": facts_size,
                "final_file_bytes": memory.path.stat().st_size}


def update_cache(backend, directory):
    from attachable_memory.views import ViewMemoryHost
    rows = []
    # Compare legacy global invalidation and dependency views. Each has its own
    # matched fresh baseline because serialization differs between the hosts.
    with MemoryFile(directory / "legacy.nmem") as legacy, MemoryFile(directory / "scoped.nmem") as scoped:
        for memory in (legacy, scoped):
            memory.put("word", "cobalt", source="fixture", scope="focus")
            memory.put("note", 0, source="fixture", scope="background")
        hosts = {"global": NativeMemoryHost(backend), "dependency": ViewMemoryHost(backend)}
        memories = {"global": legacy, "dependency": scoped}
        operations = [("initial", None, "cobalt"), ("repeat", None, "cobalt")]
        operations += [(f"unrelated-{i}", ("background", "note", i), "cobalt") for i in range(1, 5)]
        operations += [("relevant-edit", ("focus", "word", "amber"), "amber"),
                       ("repeat-edited", None, "amber"), ("delete", ("focus", "word", None), "UNKNOWN"),
                       ("repeat-deleted", None, "UNKNOWN"), ("reinsert", ("focus", "word", "violet"), "violet"),
                       ("repeat-reinserted", None, "violet")]
        for index, (label, mutation, expected) in enumerate(operations):
            mutation_seconds = {method: 0.0 for method in memories}
            if mutation:
                scope, key, value = mutation
                for method, memory in memories.items():
                    start = time.perf_counter()
                    if value is None:
                        memory.delete(key, scope=scope)
                    else:
                        memory.put(key, value, source="fixture-update", scope=scope)
                    mutation_seconds[method] = time.perf_counter()-start
            order = ["global", "dependency"] if index % 2 == 0 else ["dependency", "global"]
            for method in order:
                host, memory = hosts[method], memories[method]
                question = "What is the word? Reply with only the word; if absent reply UNKNOWN."
                modes = ["disk", "fresh"] if index % 2 == 0 else ["fresh", "disk"]
                paired = {}
                for mode in modes:
                    start = time.perf_counter()
                    result = host.ask(memory, question, scope="focus", mode=mode, max_tokens=16)
                    row = {"operation": label, "method": method, "mode": mode, "expected": expected,
                           "preceding_mutation_seconds": mutation_seconds[method],
                           "wall_seconds": time.perf_counter()-start, "exact_correct": norm(result.text) == norm(expected),
                           **result.to_dict()}
                    paired[mode] = row
                    rows.append(row)
                    append(directory / "updates.jsonl", row)
                print(json.dumps({"experiment": "updates", "operation": label, "method": method,
                                  "cache": paired["disk"]["cache_source"], "text": paired["disk"]["text"],
                                  "parity": paired["disk"]["token_ids"] == paired["fresh"]["token_ids"]}), flush=True)
        # Keep a persisted snapshot for the new-process restoration check.
        scoped.export(directory / "restart.nmem")
        return rows


def worker(args):
    protocol = read(Path(args.output) / "protocol.json")
    check_sources(protocol)
    from contextloft.mlx_backend import MLXBackend
    started = time.perf_counter()
    backend = MLXBackend(args.model_path)
    startup = time.perf_counter()-started
    directory = Path(args.output) / args.model_name
    if args.stage == "restart":
        from attachable_memory.views import ViewMemoryHost
        with MemoryFile(directory / "restart.nmem") as memory:
            result = ViewMemoryHost(backend).ask(memory, "What is the word? Reply with only the word; if absent reply UNKNOWN.",
                                                  scope="focus", max_tokens=16)
        write(directory / "restart.json", {"pid": os.getpid(), "startup_seconds": startup, **result.to_dict()})
        return
    directory.mkdir()
    report = {"model": args.model_name, "pid": os.getpid(), "startup_seconds": startup,
              "model_identity": NativeMemoryHost(backend).model_identity,
              "architecture": backend.identity["model_class"], "versions": backend.identity["versions"],
              "decisions": decisions(backend, directory)}
    write(directory / "results.json", report)
    if args.stage == "all":
        backend.release_memory()
        report["retrieval"] = retrieval(backend, directory)
        write(directory / "results.json", report)
        backend.release_memory()
        report["updates"] = update_cache(backend, directory)
    check_sources(protocol)
    write(directory / "results.json", report)


def summarize(output, protocol):
    summary = {"scope": "Exploratory synthetic local experiments; no training; not a production or publication benchmark", "models": []}
    for model in protocol["models"]:
        report = read(output / model["name"] / "results.json")
        item = {"name": model["name"], "architecture": report["architecture"], "decisions": {}}
        for representation in REPRESENTATIONS:
            subset = [r for r in report["decisions"] if r["representation"] == representation]
            item["decisions"][representation] = {"correct": sum(r["exact_correct"] for r in subset), "n": len(subset),
                 "by_stage": {stage: {"correct": sum(r["exact_correct"] for r in subset if r["stage"] == stage),
                                       "n": sum(r["stage"] == stage for r in subset)} for stage in STAGES}}
        if "retrieval" in report:
            rr = report["retrieval"]
            item["retrieval"] = {k: rr[k] for k in ["ingest_seconds", "facts_file_bytes", "final_file_bytes"]}
            item["retrieval"]["methods"] = {}
            for method in ["full_fresh", "rag_fresh", "rag_disk", "rag_hot", "linked_fresh"]:
                subset = [r for r in rr["rows"] if r["method"] == method and not r["repeat"]]
                repeats = [r for r in rr["rows"] if r["method"] == method and r["repeat"]]
                item["retrieval"]["methods"][method] = {"n": len(subset),
                    "answer_correct": sum(r["answer_correct"] for r in subset), "joint_correct": sum(r["joint_correct"] for r in subset),
                    "mean_prefix_tokens": statistics.mean(r["prefix_tokens"] for r in subset),
                    "total_seconds_including_misses": sum(r["wall_seconds"] for r in subset),
                    "repeat_n": len(repeats), "repeat_mean_ms": statistics.mean(r["wall_seconds"] for r in repeats)*1000 if repeats else None,
                    "cache_sources": {s: sum(r["cache_source"] == s for r in subset) for s in sorted({r["cache_source"] for r in subset})},
                    "by_kind": {kind: {"correct": sum(r["answer_correct"] for r in subset if r["kind"] == kind),
                                       "support_complete": sum(r["support_complete"] for r in subset if r["kind"] == kind),
                                       "n": sum(r["kind"] == kind for r in subset)} for kind in ["direct", "bridge", "absent"]}}
            fresh = {r["case"]: r for r in rr["rows"] if r["method"] == "rag_fresh" and not r["repeat"]}
            cached = [r for r in rr["rows"] if r["method"] in {"rag_disk", "rag_hot"}]
            item["retrieval"]["cache_fresh_token_parity"] = {"matched": sum(r["token_ids"] == fresh[r["case"]]["token_ids"] for r in cached), "n": len(cached)}
            item["updates"] = {}
            for method in ["global", "dependency"]:
                subset = [r for r in report["updates"] if r["method"] == method]
                disk = [r for r in subset if r["mode"] == "disk"]
                fresh_rows = {r["operation"]: r for r in subset if r["mode"] == "fresh"}
                item["updates"][method] = {"n": len(disk), "correct": sum(r["exact_correct"] for r in disk),
                    "disk_hits": sum(r["cache_source"] == "disk" for r in disk),
                    "compilations": sum(r["cache_source"] == "compiled" for r in disk),
                    "disk_total_seconds": sum(r["wall_seconds"] for r in disk),
                    "mutation_total_seconds": sum(r["preceding_mutation_seconds"] for r in disk),
                    "disk_sequence_seconds_with_mutations": sum(r["wall_seconds"] + r["preceding_mutation_seconds"] for r in disk),
                    "fresh_total_seconds": sum(r["wall_seconds"] for r in fresh_rows.values()),
                    "fresh_token_parity": sum(r["token_ids"] == fresh_rows[r["operation"]]["token_ids"] for r in disk)}
            restart = read(output / model["name"] / "restart.json")
            prior = [r for r in report["updates"] if r["method"] == "dependency" and r["mode"] == "disk"][-1]
            item["restart"] = {"different_pid": restart["pid"] != report["pid"], "cache_source": restart["cache_source"],
                               "token_parity": restart["token_ids"] == prior["token_ids"], "text": restart["text"]}
        summary["models"].append(item)
    write(output / "summary.json", summary)
    return summary


def orchestrate(args):
    config = read(args.config)
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=False)
    sources = list((ROOT / "src").rglob("*.py")) + [Path(__file__).resolve(), Path(__file__).with_name("exploration_fixtures.py").resolve()]
    protocol = {"date": "2026-12-27", "source_hashes": {str(p.relative_to(ROOT)): sha(p) for p in sorted(sources)},
        "models": [{"name": x["name"], "model_ref": x.get("ref", x["name"]),
                    "stage": "all" if i == 0 else "decisions"} for i, x in enumerate(config["models"])],
        "decision_worlds": decision_worlds(), "decision_stages": STAGES, "representations": REPRESENTATIONS,
        "retrieval_fixture": document_fixture(), "retrieval_k": 3,
        "linked_retrieval": "Same top3 lexical seeds plus one hop of explicit stored source links (maximum six records). Not a learned graph retriever; links supplied in corpus, not derived from gold questions.",
        "hypotheses": ["Effective state plus dependency-filtered advice reduces obsolete-advice errors.",
                       "Small retrieved views reduce prefill but one-hop lexical retrieval can lose bridge evidence.",
                       "Dependency-bound prefixes survive unrelated writes and miss after relevant edits/deletes.",
                       "Persistent reuse can amortize repeated requests but native hot RAM may be cheaper."],
        "measurement": "External wall timer includes selection, snapshot, restore/compile/save, generation and decoding; excludes model load and final result serialization. Ingest and startup reported separately. Update mutation time is separately measured; both paired inference modes use the same already-mutated file, so fresh timings are a matched inference reference, not a separately replayed cache-free workflow. No OS-cache flush; no throughput/concurrent-serving test.",
        "limits": ["Six policy worlds, 30 correlated cases, three representations; synthetic, fixed prompts, no prompt tuning.",
                   "Forty synthetic documents, 24 questions; top3 one-pass lexical baseline is deliberately simple.",
                   "Retrieval prompts identical across cached/fresh/hot; whole-context is a different context and is not a cache-parity control.",
                   "Twelve cache operations incl four unrelated writes; no general claim about write distribution.",
                   "Accuracy cannot establish novelty; deterministic policy execution is the non-LLM oracle baseline."]}
    write(output / "protocol.json", protocol)
    def run(command, model, stage):
        append(output / "status.jsonl", {"model": model, "stage": stage, "status": "started"})
        try:
            subprocess.run(command + ["--stage", stage], check=True)
        except BaseException as error:
            append(output / "status.jsonl", {"model": model, "stage": stage, "status": "failed", "error_type": type(error).__name__})
            raise
        append(output / "status.jsonl", {"model": model, "stage": stage, "status": "completed"})
    with open(config["gpu_lock"], "a+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for i, model in enumerate(config["models"]):
            base = [sys.executable, str(Path(__file__).resolve()), "--worker", "--output", str(output),
                    "--model-name", model["name"], "--model-path", model["path"]]
            run(base, model["name"], "all" if i == 0 else "decisions")
            if i == 0:
                run(base, model["name"], "restart")
    print(json.dumps(summarize(output, protocol), indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--output", required=True)
    parser.add_argument("--worker", action="store_true")
    parser.add_argument("--model-name")
    parser.add_argument("--model-path")
    parser.add_argument("--stage", choices=["all", "decisions", "restart"])
    args = parser.parse_args()
    worker(args) if args.worker else orchestrate(args)
