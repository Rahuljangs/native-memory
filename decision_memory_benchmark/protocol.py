"""CPU-only frozen plans and probability calculations."""
from __future__ import annotations

import math

MODEL = "morriszjm/Tacit-4B"
REVISION = "af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5"
CONDITIONS = ("no_memory", "fresh_full", "disk_correct", "disk_swapped")
TIMING_CONDITIONS = ("fresh_full", "disk_correct", "no_memory")
WARMUP_QUESTION = "Which finishing cell applies to an item with no recorded inspection code?"


def accuracy_plan(dataset):
    # Complete primary order before any diagnostics. All conditions get each case.
    return [{"case_id": case["id"], "rotation": rotation,
             "order": list(CONDITIONS[index % 4:] + CONDITIONS[:index % 4])}
            for rotation in range(4) for index, case in enumerate(dataset["cases"])]


def timing_plan(dataset):
    # Three repetitions: each of the 3 methods occupies every position once.
    # The fresh/disk pair starts in AB or BA on alternating cases and reverses.
    plans = []
    for index, case in enumerate(dataset["cases"]):
        first = TIMING_CONDITIONS if index % 2 == 0 else tuple(reversed(TIMING_CONDITIONS))
        for repetition in range(3):
            order = first[repetition:] + first[:repetition]
            plans.append({"case_id": case["id"], "repetition": repetition, "order": list(order)})
    return plans


def canonical_probabilities(answer, rotation):
    values = answer["probabilities"]
    if len(values) != 4 or sorted(rotation) != list(range(4)):
        raise ValueError("Invalid option distribution or permutation")
    if any(not math.isfinite(p) or not 0 <= p <= 1 for p in values) or abs(sum(values) - 1) > 1e-8:
        raise ValueError("Invalid probabilities")
    result = [0.0] * 4
    for position, semantic in enumerate(rotation):
        result[semantic] = values[position]
    return result


def probability_metrics(rows):
    """Rows contain {probabilities in semantic order, expected_index}."""
    if not rows:
        raise ValueError("No metric observations")
    n, correct, nll, brier = len(rows), 0, 0.0, 0.0
    bins = [{"lower": i / 10, "upper": (i + 1) / 10, "count": 0,
             "correct": 0, "confidence_sum": 0.0} for i in range(10)]
    for row in rows:
        p = canonical_probabilities(row, list(range(4)))
        y = row["expected_index"]
        if not isinstance(y, int) or not 0 <= y < 4:
            raise ValueError("Invalid target")
        winner = row.get("predicted_index", max(range(4), key=p.__getitem__))
        if type(winner) is not int or not 0 <= winner < 4 or p[winner] != max(p):
            raise ValueError("Predicted index must be a maximum-probability option")
        hit = winner == y
        correct += hit
        nll += -math.log(p[y]) if p[y] > 0 else math.inf
        brier += sum((value - (k == y)) ** 2 for k, value in enumerate(p))
        bucket = bins[min(int(max(p) * 10), 9)]
        bucket["count"] += 1; bucket["correct"] += hit; bucket["confidence_sum"] += max(p)
    ece = sum(abs(b["correct"] - b["confidence_sum"]) / n for b in bins)
    return {"n": n, "correct": correct, "accuracy": correct / n,
            "nll": nll / n if math.isfinite(nll) else None, "nll_infinite": not math.isfinite(nll),
            "brier_unhalved": brier / n, "ece_10_equal_width": ece, "ece_bins": bins}


def answer_signature(answer):
    """Timing must preserve all decision-relevant captured numerical values."""
    keys = ("index", "answer", "options", "labels", "label_token_ids", "label_logits",
            "probabilities", "label_mass", "memory_tokens", "input_suffix_tokens",
            "processed_tokens", "state_offset", "generated_tokens", "mode")
    return {key: answer[key] for key in keys}
