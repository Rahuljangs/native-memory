"""Compile a policy, reopen its native KV state and check the model against replay."""

import argparse
import json
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from decision_memory import DecisionMemory
from decision_memory_benchmark.run import verify_model
from decision_memory_compiler import compile_memory
from examples.compile_policy import policy, policy_examples


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", type=Path, default=ROOT / "decision_models/tacit4b_record.json")
    args = parser.parse_args()
    if not args.record.is_file():
        parser.error("Prepare the local Tacit-4B checkpoint first. See docs/reproduce.md.")
    from storage_bridge.mlx_backend import MLXBackend

    record = json.loads(args.record.read_text())
    verify_model(record)
    backend = MLXBackend(record["local_path"], dtype="native", chunk_size=512)
    _, records = policy_examples()[1]
    compiled = compile_memory(policy(records), mode="materialized")
    question = "Under the current policy, may Mira publish?"
    options = ["ALLOW", "DENY", "UNKNOWN"]
    with tempfile.TemporaryDirectory(prefix="native-memory-") as folder:
        settings = dict(backend=backend, store_dir=folder, disk_budget_bytes=512 * 1024**2,
                        tenant_id="example", version="v1")
        with DecisionMemory(**settings) as memory:
            snapshot = memory.compile(compiled.state_text)
        with DecisionMemory(**settings) as reopened:
            restored = reopened.decide(question, options)
            replay = reopened.decide_fresh(question, options, mode="replay")
        if restored.snapshot_id != snapshot.snapshot_id or restored.label_logits != replay.label_logits:
            raise RuntimeError("Restored output differed from same-schedule replay")
        if restored.generated_tokens != 0 or restored.processed_tokens != restored.input_suffix_tokens:
            raise RuntimeError("The restored call must process only the query suffix")
        print(question)
        print("Compiled policy:", compiled.trace[0]["value"])
        print("Model choice:", restored.answer)
        print(f"Restored {snapshot.memory_tokens} prefix tokens. Processed {restored.processed_tokens} new tokens.")
        print("Label logits match a fresh replay with the same prefill schedule.")


if __name__ == "__main__":
    main()
