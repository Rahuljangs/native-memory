"""CPU-only deterministic distractor growth with identical four semantic questions."""
from __future__ import annotations

import random

TARGETS = (350, 2048, 8192)
SEED = 202611011337
OPTIONS = ["Route to finishing cell Lumen", "Route to finishing cell Nacre",
           "Route to finishing cell Vela", "UNKNOWN: the saved SOP does not determine a cell"]
QUESTIONS = [
    ("direct_front", "Which finishing cell does inspection-24017 require?", 0, ["F001"]),
    ("two_hop_middle", "Which finishing cell applies to part-68329?", 1, ["M002", "M001"]),
    ("three_hop_late", "Which finishing cell applies to lot-75291?", 2, ["L003", "L002", "L001"]),
    ("unknown", "Which finishing cell applies to lot-10009?", 3, []),
]


def build_dataset(tokenizer):
    from decision_memory.prompt import TacitChoicePrompt
    prompt = TacitChoicePrompt(tokenizer)
    rng = random.Random(SEED)
    codes = rng.sample(range(100000, 999999), 2000)
    distractors = [f"[D{i:04}] Archived sensor-{code} has inventory marker {rng.randrange(10000,99999)}."
                   for i, code in enumerate(codes)]
    header = ("Fictional routing SOP. Use only recorded links. Inspection codes map to finishing cells, "
              "parts to inspection codes, and lots to parts. If a required link is absent, choose UNKNOWN. "
              "Archived sensor inventory markers are unrelated to routing.")
    front = "[F001] inspection-24017 routes to finishing cell Lumen."
    middle = "[M001] inspection-31543 routes to finishing cell Nacre.\n[M002] part-68329 uses inspection-31543."
    late = ("[L001] inspection-42671 routes to finishing cell Vela.\n"
            "[L002] part-59483 uses inspection-42671.\n[L003] lot-75291 contains part-59483.")

    def state(n):
        cut = n // 2
        return "\n".join([header, front, *distractors[:cut], middle, *distractors[cut:n], late])

    memories, cases, labels = [], [], {}
    for target in TARGETS:
        lo, hi = 0, len(distractors)
        if len(prompt.prefix_tokens(state(0))) > target:
            raise ValueError("Smallest target cannot contain fixed facts")
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(prompt.prefix_tokens(state(mid))) <= target:
                lo = mid
            else:
                hi = mid - 1
        text = state(lo)
        tokens = prompt.prefix_tokens(text)
        if not target - 32 <= len(tokens) <= target:
            raise ValueError("Length fixture missed its prespecified tolerance")
        mid = f"length_{target}/v1"
        positions = {}
        for name, needle in (("front", front), ("middle", middle), ("late", late)):
            pos = text.index(needle)
            positions[name] = len(prompt.prefix_tokens(text[:pos]))
        memories.append({"id": mid, "tenant_id": f"length_{target}", "version": "v1",
                         "state_text": text, "target_prefix_tokens": target,
                         "prefix_tokens": len(tokens), "distractor_records": lo,
                         "approximate_fact_token_positions": positions})
        for qi, (category, question, expected, support) in enumerate(QUESTIONS):
            cid = f"length-{target}-q{qi + 1}"
            cases.append({"id": cid, "memory_id": mid, "tenant_id": f"length_{target}",
                          "version": "v1", "category": category, "question": question,
                          "options": OPTIONS, "target_prefix_tokens": target})
            labels[cid] = {"expected_index": expected, "expected_support_ids": support}
    return ({"schema": "decision-length-inputs-v1", "seed": SEED, "options": OPTIONS,
             "rotations": [[0, 1, 2, 3]], "memories": memories, "cases": cases},
            {"schema": "decision-length-oracle-v1", "cases": labels,
             "scope": "Four repeated questions across three distractor lengths; not twelve independent facts."})
