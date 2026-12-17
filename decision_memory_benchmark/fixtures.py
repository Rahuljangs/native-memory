"""Build inputs and a separate scoring oracle before any model output is seen.

These are fictional routing SOPs, not industrial safety recommendations.
The shared symbolic graph and cyclic tenant policies make swaps identifiable.
"""
from __future__ import annotations

import random

SEED = 202611010771
TENANTS = ("factory_amber", "factory_cedar", "factory_lilac")
OPTIONS = ("Route to finishing cell Lumen", "Route to finishing cell Nacre",
           "Route to finishing cell Vela", "UNKNOWN: the saved SOP does not determine a cell")
CELLS = ("Lumen", "Nacre", "Vela")
ROTATIONS = tuple(tuple((i + j) % 4 for i in range(4)) for j in range(4))


def build_dataset():
    rng = random.Random(SEED)
    numbers = rng.sample(range(10000, 99999), 14)
    rules = [f"inspection-{n}" for n in numbers[:6]]
    products = [f"part-{n}" for n in numbers[6:10]]
    lot, missing, disabled = [f"lot-{n}" for n in numbers[10:13]]
    # A balanced base outcome sequence; code identities are sampled, not chosen
    # in response to model results. All three swaps change every known outcome.
    base_routes = (0, 1, 2, 0, 1, 2)
    cases, memories, oracle = [], [], {}
    for ti, tenant in enumerate(TENANTS):
        events = []
        for i, rule in enumerate(rules):
            events.append({"id": f"E{i + 1:03}", "kind": "route", "key": rule,
                           "value": CELLS[(base_routes[i] + ti) % 3]})
        for i, ri in enumerate((2, 1, 3, 5)):
            events.append({"id": f"E{i + 7:03}", "kind": "inspection", "key": products[i],
                           "value": rules[ri]})
        events.append({"id": "E011", "kind": "part", "key": lot, "value": products[3]})
        rng.shuffle(events)
        updates = [
            {"id": "E012", "kind": "route", "key": rules[1], "value": CELLS[(2 + ti) % 3]},
            {"id": "E013", "kind": "inspection", "key": products[2], "value": rules[4]},
        ]
        specs = [
            ("direct", f"Which finishing cell does {rules[0]} require?", rules[0]),
            ("rule_update", f"Under the current SOP, route {rules[1]} to which cell?", rules[1]),
            ("two_hop", f"A unit is identified as {products[0]}. Which finishing cell applies?", products[0]),
            ("dependent_update", f"Choose the current finishing destination for {products[1]}.", products[1]),
            ("relationship_update", f"Where should a unit of {products[2]} be sent for finishing?", products[2]),
            ("three_hop", f"For {lot}, identify the finishing cell required by the recorded links.", lot),
            ("unknown", f"What finishing cell is assigned to {missing}?", missing),
            ("unrecorded", f"Which finishing cell should receive {disabled}?", disabled),
        ]
        for version in ("v1", "v2"):
            active = events + (updates if version == "v2" else [])
            memory_id = f"{tenant}/{version}"
            lines = [f"Fictional factory routing SOP. Tenant: {tenant}. Version: {version}.",
                     "Use only the records below. Later records replace earlier records for the same key and relation.",
                     "An inspection code maps to a finishing cell. A part maps to an inspection code; a lot maps to a part.",
                     "Follow these recorded links. If any required link is missing, choose UNKNOWN. Do not invent a rule."]
            for event in active:
                relation = {"route": "routes to finishing cell", "inspection": "uses inspection code",
                            "part": "contains part"}[event["kind"]]
                lines.append(f"[{event['id']}] {event['key']} {relation} {event['value']}.")
            memories.append({"id": memory_id, "tenant_id": tenant, "version": version,
                             "state_text": "\n".join(lines), "events": active})
            for qi, (category, question, key) in enumerate(specs):
                cid = f"{tenant}-{version}-q{qi + 1:02}"
                answer, supports = replay(active, key)
                expected = CELLS.index(answer) if answer is not None else 3
                cases.append({"id": cid, "memory_id": memory_id, "tenant_id": tenant,
                              "version": version, "category": category, "question": question,
                              "options": list(OPTIONS),
                              "swapped_memory_id": f"{TENANTS[(ti + 1) % 3]}/{version}"})
                oracle[cid] = {"expected_index": expected, "expected_support_ids": supports,
                               "swapped_expected_index": (expected + 1) % 3 if expected < 3 else 3,
                               "lookup_key": key}
    return ({"schema": "manufacturing-inputs-v1", "seed": SEED, "options": list(OPTIONS),
             "rotations": [list(p) for p in ROTATIONS], "memories": memories, "cases": cases},
            {"schema": "manufacturing-oracle-v1", "seed": SEED, "cases": oracle,
             "unrecorded_event": {"id": "UNRECORDED-001", "text": f"{disabled} routes to finishing cell Lumen.",
                                  "included_in_state": False},
             "denominators": {"cases": 48, "answerable": 36, "unknown": 12}})


def replay(events, key):
    """A small symbolic oracle, never imported or called by inference workers."""
    latest = {(event["kind"], event["key"]): event for event in events}
    supports, seen = [], set()
    while key not in seen:
        seen.add(key)
        event = next((latest[kind, key] for kind in ("route", "inspection", "part")
                      if (kind, key) in latest), None)
        if event is None:
            return None, supports
        supports.append(event["id"])
        if event["kind"] == "route":
            return event["value"], supports
        key = event["value"]
    raise ValueError("Fixture cycle")
