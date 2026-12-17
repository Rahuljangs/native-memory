"""Fixed plans; no selection based on model answers."""
from decision_memory_benchmark.protocol import (
    MODEL, REVISION, WARMUP_QUESTION, answer_signature, probability_metrics,
)

CONDITIONS = ("fresh_full", "disk_correct", "no_memory")


def accuracy_plan(dataset):
    return [{"case_id": c["id"], "rotation": 0,
             "order": list(CONDITIONS[i % 3:] + CONDITIONS[:i % 3])}
            for i, c in enumerate(dataset["cases"])]


def timing_plan(dataset):
    plans = []
    for i, case in enumerate(dataset["cases"]):
        first = CONDITIONS if i % 2 == 0 else tuple(reversed(CONDITIONS))
        for repetition in range(3):
            plans.append({"case_id": case["id"], "repetition": repetition,
                          "order": list(first[repetition:] + first[:repetition])})
    return plans
