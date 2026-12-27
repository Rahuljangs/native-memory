"""Optional CPU-only tokenizer audit; no MLX import, model load, GPU or network."""
from __future__ import annotations

import argparse
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import socket
import sys
from unittest.mock import patch

from interface import canonical, fingerprint
from verify_interface import HERE, Audit, initial, file_hash, verify_candidates
from fixtures import calibration_tasks, tasks, MAX_ACTIONS

BOUND_INPUTS = ("protocol.json", "episodes.jsonl", "environment.json")


def receipt_binding_errors(receipt, directory, *, tokenizer_provenance=None):
    """Verify a saved audit still refers to these exact inputs and audit source."""
    directory = Path(directory)
    errors = []
    recorded = receipt.get("input_sha256", {})
    if set(recorded) != set(BOUND_INPUTS):
        errors.append("Audit input hash coverage differs")
    for name in BOUND_INPUTS:
        path = directory / name
        if not path.is_file() or recorded.get(name) != file_hash(path):
            errors.append("Audit input hash differs: " + name)
    if receipt.get("audit_source_sha256") != file_hash(Path(__file__)):
        errors.append("Audit source hash differs")
    provenance = receipt.get("tokenizer_provenance")
    if not isinstance(provenance, dict) or receipt.get("tokenizer_provenance_sha256") != fingerprint(provenance):
        errors.append("Tokenizer provenance digest differs")
    if tokenizer_provenance is not None and canonical(provenance) != canonical(tokenizer_provenance):
        errors.append("Tokenizer provenance differs from expected provenance")
    return errors


def check_turn(tokenizer, eos, turn, messages, audit, label, catalogs):
    """Check actual token IDs against CPU tokenization, including full prompts."""
    expected_input = list(tokenizer.apply_chat_template(messages, tokenize=True, return_dict=False,
        add_generation_prompt=True, enable_thinking=False))
    audit.check(turn["input_tokens"] == len(expected_input), label + ": prompt token count differs")
    ids = turn["token_ids"]
    audit.check(tokenizer.decode(ids, skip_special_tokens=True).strip() == turn["text"], label + ": decoded output differs")
    stopped = bool(ids and ids[-1] in eos)
    audit.check(turn["stopped_on_eos"] is stopped and not any(t in eos for t in ids[:-1]), label + ": EOS receipt differs")
    allowed = sorted(turn["allowed_calls"], key=canonical)
    key = fingerprint(allowed)
    if key not in catalogs:
        encoded = []
        for call in allowed:
            text = canonical(call)
            tokens = list(tokenizer.encode(text, add_special_tokens=False))
            audit.check(tokenizer.decode(tokens, skip_special_tokens=False) == text,
                        label + ": canonical candidate fails tokenizer round-trip")
            audit.check(not any(token in eos for token in tokens), label + ": candidate contains EOS")
            encoded.append({"call": call, "token_ids": tokens})
        catalogs[key] = encoded
    encoded = catalogs[key]
    audit.check(turn["decoder"]["legal_calls_sha256"] == key, label + ": legal-call digest differs")
    audit.check(turn["decoder"]["candidate_max_tokens_with_eos"] == max(len(v["token_ids"]) for v in encoded) + 1,
                label + ": candidate token budget differs")
    if turn["decoder"]["mode"] == "constrained":
        matching = [entry for entry in encoded if canonical(entry["call"]) == canonical(turn["call"])]
        audit.check(stopped and len(matching) == 1 and ids[:-1] == matching[0]["token_ids"],
                    label + ": constrained token path is not the selected canonical call")


@contextmanager
def no_network():
    attempts = []
    def denied(*args, **kwargs):
        attempts.append(True)
        raise RuntimeError("Network is disabled for the tokenizer audit")
    with patch.object(socket.socket, "connect", denied), patch.object(socket.socket, "connect_ex", denied):
        yield attempts


def load_cpu_tokenizer(model):
    # The only third-party object constructed is a tokenizer. Prevent frameworks
    # and remote downloads before importing Transformers.
    os.environ["USE_TORCH"] = "0"
    os.environ["USE_TF"] = "0"
    os.environ["USE_FLAX"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    directory = Path(model["path"])
    tokenizer = AutoTokenizer.from_pretrained(directory, local_files_only=True, trust_remote_code=False)
    if tokenizer.init_kwargs.get("chat_template_type"):
        raise ValueError("Custom MLX chat-template override needs a separate explicit CPU adapter")
    config = json.loads((directory / "config.json").read_text())
    eos = config.get("eos_token_id", [])
    eos = {eos} if isinstance(eos, int) else set(eos or [])
    if tokenizer.eos_token_id is not None:
        eos.add(tokenizer.eos_token_id)
    names = ("config.json", "tokenizer.json", "tokenizer_config.json", "special_tokens_map.json",
             "vocab.json", "merges.txt", "chat_template.jinja")
    hashes = {name: file_hash(directory / name) for name in names if (directory / name).is_file()}
    return tokenizer, eos, {"model_ref": model["ref"], "tokenizer_files_sha256": hashes,
                            "eos_token_ids": sorted(eos), "transformers": importlib.metadata.version("transformers"),
                            "tokenizers": importlib.metadata.version("tokenizers")}


def audit_run(directory, tokenizer, eos, refs, *, tokenizer_provenance, allow_partial=False):
    directory = Path(directory)
    audit = Audit()
    inputs = {name: (directory / name).read_bytes() for name in BOUND_INPUTS}
    binding = {
        "input_sha256": {name: hashlib.sha256(data).hexdigest() for name, data in inputs.items()},
        "audit_source_sha256": file_hash(Path(__file__)),
        "tokenizer_provenance": deepcopy(tokenizer_provenance),
        "tokenizer_provenance_sha256": fingerprint(tokenizer_provenance),
    }
    protocol = json.loads(inputs["protocol.json"])
    environment = json.loads(inputs["environment.json"])
    audit.check(protocol["model_ref"] == tokenizer_provenance["model_ref"], "Tokenizer model reference differs")
    audit.check(sorted(eos) == tokenizer_provenance["eos_token_ids"], "Tokenizer EOS provenance differs")
    for package in ("transformers", "tokenizers"):
        audit.check(environment["versions"].get(package) == tokenizer_provenance[package],
                    "Tokenizer runtime version differs: " + package)
    by_id = {t["id"]: t for t in calibration_tasks() + tasks()}
    complete = (directory / "summary.json").is_file()
    audit.check(complete or allow_partial, "Run incomplete")
    catalogs = {}
    rows = [json.loads(line) for line in inputs["episodes.jsonl"].decode().splitlines() if line.strip()]
    for row in rows:
        task, policy = by_id[row["task_id"]], row["policies"][0]
        memory = None if policy == "none" else refs[(task["id"], policy)]
        interface, messages = initial(task, memory, protocol["system_prompt"])
        for index, turn in enumerate(row["turns"]):
            label = row["public_id"] + "/" + row["mode"] + "/" + str(index + 1)
            check_turn(tokenizer, eos, turn, messages, audit, label, catalogs)
            observation = interface.observe(turn["result"]["observation"])
            if not turn["result"]["terminal"]:
                messages += [{"role": "assistant", "content": turn["text"]},
                             {"role": "user", "content": canonical({"tool_observation": observation,
                              "tool_call_schema": interface.action_schema(), "calls_remaining": MAX_ACTIONS - index - 1})}]
    audit.check(not receipt_binding_errors(binding, directory, tokenizer_provenance=tokenizer_provenance),
                "Audit input/source/provenance changed during replay")
    return audit.result(run=directory.name, model=protocol["model"], complete=complete, episodes=len(rows), **binding,
        turns=sum(len(r["turns"]) for r in rows), catalog_receipts=[
            {"legal_calls_sha256": key, "tokenizations_sha256": fingerprint(encoded),
             "count": len(encoded), "max_tokens_with_eos": max(len(v["token_ids"]) for v in encoded) + 1}
            for key, encoded in sorted(catalogs.items())])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--run", type=Path, action="append", required=True)
    parser.add_argument("--candidates", type=Path, default=HERE / "evidence/candidates.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--allow-partial", action="store_true")
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    candidate_audit, refs = verify_candidates(args.candidates)
    loaded, provenance, results = {}, {}, []
    with no_network() as attempts:
        for directory in args.run:
            protocol = json.loads((directory / "protocol.json").read_text())
            name = protocol["model"]
            model = next(m for m in config["models"] if m["name"] == name)
            if model["ref"] != protocol["model_ref"]:
                raise ValueError("Local tokenizer reference differs from run reference")
            if name not in loaded:
                tokenizer, eos, record = load_cpu_tokenizer(model)
                loaded[name], provenance[name] = (tokenizer, eos), record
            result = audit_run(directory, *loaded[name], refs, tokenizer_provenance=provenance[name],
                               allow_partial=args.allow_partial)
            results.append(result)
    forbidden = [name for name in ("mlx.core", "torch", "tensorflow", "jax") if name in sys.modules]
    result = {"schema_version": 1, "passed": candidate_audit["passed"] and all(r["passed"] for r in results)
              and not attempts and not forbidden, "candidate_audit_passed": candidate_audit["passed"],
              "network_attempt_count": len(attempts), "model_frameworks_imported": forbidden,
              "tokenizers": provenance, "runs": results,
              "limits": ["Loads tokenizer files only; no model inference or GPU validation.",
                         "Tokenizer hashes identify local files at audit time; run references and package versions are cross-checked.",
                         "Use verify_interface.py for independent schema/simulator/message-hash replay."]}
    with args.output.open("x") as stream:
        stream.write(json.dumps(result, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"passed": result["passed"], "runs": len(results),
                      "turns": sum(r["turns"] for r in results), "network_attempts": len(attempts)}))
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
