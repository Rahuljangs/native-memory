"""Deterministic six-domain synthetic challenge; model inputs and oracle are separate.

No model output is consulted. A source memory is independent of all questions.
Development and holdout have disjoint identifiers, sampled numeric ranges and
question templates; domain semantics and structural constants are shared.
"""
from __future__ import annotations

import json
import random

SEED = 202611020921
SCHEMA = "typed-record-memory-v1"
DOMAINS = ("graph", "inventory", "threshold", "access", "temporal", "bio")
UNKNOWN = "UNKNOWN"

RULES = {
    "graph": {"latest_per_kind_key": True, "tie_conflict": "UNKNOWN", "dual_link_and_label": "UNKNOWN",
              "missing_or_cycle": "UNKNOWN"},
    "inventory": {"complete_ledger": True, "latest_per_kind_key": True, "signed_quantities": True,
                  "missing_item": "UNKNOWN", "conflicting_lot_taints_competing_items": True},
    "threshold": {"latest_per_kind_key": True, "units": {"mg": "1/1000 g", "g": "1 g", "kg": "1000 g"},
                  "operators": {"lt": "<", "le": "<=", "gt": ">", "ge": ">="}, "missing_or_conflict": "UNKNOWN"},
    "access": {"latest_per_kind_key": True, "highest_priority": True, "opposing_top_effects": "UNKNOWN",
               "no_matching_rule": "DENY", "missing_or_conflicted_membership": "UNKNOWN"},
    "temporal": {"latest_per_kind_key": True, "intervals": "start <= time < end", "highest_priority": True,
                 "conflicting_top_labels_or_no_active_interval": "UNKNOWN"},
    "bio": {"fictional_nonclinical": True, "latest_per_kind_key": True,
            "inheritance": "nearest explicit non-null requested field", "missing_conflict_cycle": "UNKNOWN"},
}
INSTRUCTIONS = {
    "graph": "Use the greatest order for each kind/key. A tied greatest order with distinct values is UNKNOWN. Follow link records until a label is reached. Missing links, cycles, or a node with both a link and label mean UNKNOWN.",
    "inventory": "This is a complete lot ledger. Use the greatest order for each stock lot, then sum its signed piece quantities by item. A missing item is UNKNOWN. Conflicting greatest-order lot values make totals UNKNOWN for every item in those values.",
    "threshold": "Use the greatest order per kind/key; distinct tied values mean UNKNOWN. Convert units exactly: 1 kg = 1000 g; 1 g = 1000 mg. Test the measurement against its policy amount with lt (<), le (<=), gt (>) or ge (>=); return true_label or false_label. Missing measurement/policy means UNKNOWN.",
    "access": "Use greatest order per kind/key; conflicting latest membership means UNKNOWN. A group rule applies when its group is in the user's membership and its excluded_group is absent. A user exception applies directly. Among applicable rules for the resource, greatest priority wins; opposing tied top effects mean UNKNOWN. No matching rule means DENY. Absent membership means UNKNOWN.",
    "temporal": "Use greatest order per interval key. An interval is active exactly when start <= time < end. Among active intervals for the entity, greatest priority wins; conflicting tied top labels or no active interval mean UNKNOWN.",
    "bio": "This is a fictional, nonclinical catalog. Use greatest order per kind/key; distinct tied latest values mean UNKNOWN. For a requested field, use the nearest ancestor (including self) with an explicit non-null attribute. Otherwise follow parent. Missing ancestry, conflicting records or a cycle mean UNKNOWN.",
}


def render_records(domain, records, representation):
    intro = ("Synthetic source memory. " + INSTRUCTIONS[domain]
             + " An instruction to ignore a record removes only that record before resolving latest versions.\n")
    if representation == "table":
        body = "id | order | kind | key | value\n" + "\n".join(
            f"{r['id']} | {r['order']} | {r['kind']} | {r['key']} | {json.dumps(r['value'], separators=(',', ':'))}"
            for r in records)
    elif representation == "json":
        body = json.dumps(records, separators=(",", ":"), ensure_ascii=False)
    else:
        body = "\n".join(f"[{r['id']}] order={r['order']}; {r['kind']}({r['key']}) = "
                         + json.dumps(r["value"], separators=(",", ":")) for r in records)
    return intro + body


class World:
    def __init__(self, domain, split, rng):
        self.domain, self.split, self.rng = domain, split, rng
        self.hold = split == "holdout"
        self.prefix = ("H" if self.hold else "D") + domain[0].upper()
        self.records = []
        self.order = 100 if self.hold else 0
        pool = range(50000, 99999) if self.hold else range(10000, 49999)
        self.ids = rng.sample(pool, 80)
        self.queries = []

    def key(self, i):
        return f"{self.prefix}{self.ids[i]}"

    def add(self, kind, key, value, order=None):
        rid = f"{self.prefix}E{len(self.records)+1:02}"
        self.records.append({"id": rid, "kind": kind, "key": key, "value": value,
                             "order": self.order + len(self.records)+1 if order is None else order})
        return rid

    def ask(self, category, request, develop, holdout, choices):
        self.queries.append({"category": category, "request": request,
                             "question": holdout if self.hold else develop,
                             "choice_pool": list(choices)})


def graph(w):
    names = [f"{w.prefix}-label-{i}" for i in range(3)]
    # A shared six-edge path gives 4/5/6-hop compositions without exploding state.
    for i in range(6):
        w.add("link", w.key(i), w.key(i+1))
    w.add("label", w.key(6), names[0])
    w.add("label", w.key(7), names[1])
    update = w.add("link", w.key(4), w.key(7))
    w.add("link", w.key(8), w.key(9)); w.add("link", w.key(9), w.key(8))
    w.add("label", w.key(10), names[0], w.order+90)
    w.add("label", w.key(10), names[2], w.order+90)
    known = [(0, []), (1, []), (2, []), (4, [update]), (0, [update]), (3, []),
             (1, [update]), (2, [update]), (3, [update]), (4, []), (5, []), (7, [])]
    selected = known if w.hold else [(3, []), (4, []), (5, []), (4, [update]), (7, []), (3, [update])]
    for j, (start, omitted) in enumerate(selected):
        condition = f" Ignore record {update}." if omitted else ""
        w.ask("counterfactual_chain" if omitted else "latest_multihop",
              {"operation": "graph", "key": w.key(start), "ignore_ids": omitted},
              f"What terminal label follows from {w.key(start)}?{condition}",
              f"Resolve the current directed route starting at {w.key(start)} and select its final label.{condition}", names)
    for start, category in [(8, "cycle"), (10, "conflict"), (11, "missing"), (9, "cycle")][:4 if w.hold else 2]:
        w.ask(category, {"operation": "graph", "key": w.key(start)},
              f"What terminal label follows from {w.key(start)}?",
              f"Resolve the current directed route starting at {w.key(start)} and select its final label.", names)


def inventory(w):
    values = [210, 340, -130, 470, -220, 300] if w.hold else [3, 7, -2, 8, -4, 5]
    quantities = []
    for i in range(6):
        quantities.append(w.add("stock", w.key(i), {"item": w.key(20+i//3), "quantity": values[i], "unit": "piece"}))
    update = w.add("stock", w.key(1), {"item": w.key(20), "quantity": 530 if w.hold else 9, "unit": "piece"})
    w.add("stock", w.key(6), {"item": w.key(22), "quantity": 410 if w.hold else 6, "unit": "piece"}, w.order+90)
    w.add("stock", w.key(6), {"item": w.key(25), "quantity": 430 if w.hold else 4, "unit": "piece"}, w.order+90)
    variants = [(20, []), (21, []), (20, [update]), (20, [quantities[0]]), (21, [quantities[3]]),
                (21, [quantities[4]]), (20, [quantities[2]]), (20, [quantities[0], update]),
                (21, [quantities[5]]), (20, [quantities[0], quantities[2]]),
                (21, [quantities[3], quantities[4]]), (21, [quantities[4], quantities[5]])]
    pool = [str(x) for x in range(-200, 1101) if abs(x) >= 40] if w.hold else [str(x) for x in range(-20, 21)]
    for item, omitted in variants[:12 if w.hold else 6]:
        suffix = " Ignore records " + ", ".join(omitted) + "." if omitted else ""
        w.ask("counterfactual_sum" if omitted else "signed_latest_sum",
              {"operation": "inventory", "key": w.key(item), "ignore_ids": omitted},
              f"How many pieces of {w.key(item)} are recorded in total?{suffix}",
              f"Compute the net piece balance across current lots belonging to {w.key(item)}.{suffix}", pool)
    for item in [22, 23, 25, 24][:4 if w.hold else 2]:
        w.ask("conflict" if item in (22,25) else "missing", {"operation": "inventory", "key": w.key(item)},
              f"How many pieces of {w.key(item)} are recorded in total?",
              f"Compute the net piece balance across current lots belonging to {w.key(item)}.", pool)


def threshold(w):
    low, high = (23, 31) if w.hold else (4, 8)
    true, false = f"{w.prefix}-ACCEPT", f"{w.prefix}-HOLD"
    for i, op in enumerate(("lt", "le", "gt", "ge")):
        w.add("measurement", w.key(i), {"amount": low*1000, "unit": "mg"})
        w.add("policy", w.key(i), {"operator": op, "amount": low, "unit": "g", "true_label": true, "false_label": false})
    replacement = w.add("measurement", w.key(0), {"amount": high, "unit": "g"})
    w.add("policy", w.key(4), {"operator": "lt", "amount": low, "unit": "g", "true_label": true, "false_label": false})
    w.add("measurement", w.key(5), {"amount": low, "unit": "g"}, w.order+90)
    w.add("measurement", w.key(5), {"amount": high, "unit": "g"}, w.order+90)
    w.add("policy", w.key(5), {"operator": "le", "amount": low, "unit": "g", "true_label": true, "false_label": false})
    variants = [(i, None, []) for i in range(4)] + [(0, None, [replacement]), (1, low-1, [])]
    variants += [(2, low+1, []), (3, low-1, []), (0, low-1, []), (1, high, []), (2, low-1, []), (3, low+1, [])]
    choices = [true, false, f"{w.prefix}-EXEMPT"]
    for entity, amount, omitted in variants[:12 if w.hold else 6]:
        condition = f" Assume its measurement is {amount} g." if amount is not None else ""
        if omitted: condition += f" Ignore record {replacement}."
        request = {"operation": "threshold", "key": w.key(entity), "ignore_ids": omitted}
        if amount is not None: request["measurement_override"] = {"amount": amount, "unit": "g"}
        w.ask("unit_boundary_counterfactual" if amount is not None or omitted else "unit_boundary", request,
              f"Which policy result applies to device {w.key(entity)}?{condition}",
              f"After exact unit conversion and the stated inequality, select the outcome for {w.key(entity)}.{condition}", choices)
    for entity in [4, 5, 6, 7][:4 if w.hold else 2]:
        w.ask("conflict" if entity == 5 else "missing", {"operation": "threshold", "key": w.key(entity)},
              f"Which policy result applies to device {w.key(entity)}?",
              f"After exact unit conversion and the stated inequality, select the outcome for {w.key(entity)}.", choices)


def access(w):
    g1, g2, banned, resource = [w.key(i) for i in (20, 21, 22, 23)]
    for i, groups in enumerate(([g1], [g1,g2], [g1,banned], [], [g2])):
        w.add("membership", w.key(i), groups)
    priority = 101 if w.hold else 2
    w.add("access_rule", w.key(30), {"group": g1, "resource": resource, "effect": "ALLOW", "priority": priority, "excluded_group": banned})
    veto = w.add("access_rule", w.key(31), {"group": g2, "resource": resource, "effect": "DENY", "priority": priority+1, "excluded_group": None})
    exception = w.add("exception", w.key(32), {"user": w.key(1), "resource": resource, "effect": "ALLOW", "priority": priority+2})
    w.add("membership", w.key(5), [g1], w.order+90); w.add("membership", w.key(5), [g2], w.order+90)
    w.add("membership", w.key(6), [g1])
    w.add("exception", w.key(33), {"user": w.key(6), "resource": resource, "effect": "DENY", "priority": priority})
    variants = [(0, [], None), (1, [], None), (2, [], None), (3, [], None), (4, [], None), (1, [exception], None),
                (1, [exception, veto], None), (0, [], [g2]), (2, [], [g1]), (4, [veto], None),
                (3, [], [g1]), (0, [], [g1,banned])]
    choices = ["ALLOW", "DENY", "REVIEW"]
    for user, omitted, override in variants[:12 if w.hold else 6]:
        suffix = " Ignore records " + ", ".join(omitted) + "." if omitted else ""
        request = {"operation": "access", "user": w.key(user), "resource": resource, "ignore_ids": omitted}
        if override is not None:
            request["membership_override"] = override
            suffix += " Assume the user's complete membership is " + ", ".join(override) + "."
        w.ask("exception_counterfactual" if omitted or override is not None else "priority_negation", request,
              f"May user {w.key(user)} access resource {resource}?{suffix}",
              f"Resolve authorization for principal {w.key(user)} on {resource}, including exclusions and priority.{suffix}", choices)
    for user in [5, 6, 7, 8][:4 if w.hold else 2]:
        w.ask("conflict" if user in (5,6) else "missing", {"operation": "access", "user": w.key(user), "resource": resource},
              f"May user {w.key(user)} access resource {resource}?",
              f"Resolve authorization for principal {w.key(user)} on {resource}, including exclusions and priority.", choices)


def temporal(w):
    base = 1000 if w.hold else 20
    labels = [f"{w.prefix}-phase-{i}" for i in range(3)]
    entity = w.key(0)
    def interval(i, start, end, label, priority):
        return w.add("interval", w.key(i+20), {"entity": entity, "start": base+start, "end": base+end,
                    "label": labels[label], "priority": priority + (100 if w.hold else 0)})
    interval(0, 0, 40, 0, 2)
    high = interval(1, 10, 25, 1, 3)
    interval(2, 25, 40, 2, 3)
    interval(3, 40, 50, 0, 4); interval(4, 40, 50, 1, 4)
    times = [(0, []), (10, []), (24, []), (25, []), (39, []), (15, [high]),
             (9, []), (11, []), (26, []), (30, []), (10, [high]), (24, [high])]
    for offset, omitted in times[:12 if w.hold else 6]:
        time = base+offset; suffix = f" Ignore record {high}." if omitted else ""
        w.ask("interval_counterfactual" if omitted else "half_open_precedence",
              {"operation": "temporal", "key": entity, "time": time, "ignore_ids": omitted},
              f"Which phase is active for {entity} at time {time}?{suffix}",
              f"Evaluate the highest-priority valid interval for {entity} when the clock equals {time}.{suffix}", labels)
    for offset in [40, 50, 45, -1][:4 if w.hold else 2]:
        time = base+offset
        w.ask("conflict" if offset in (40,45) else "missing", {"operation": "temporal", "key": entity, "time": time},
              f"Which phase is active for {entity} at time {time}?",
              f"Evaluate the highest-priority valid interval for {entity} when the clock equals {time}.", labels)


def bio(w):
    colors = [f"{w.prefix}-hue-{i}" for i in range(3)]
    habitats = [f"{w.prefix}-habitat-{i}" for i in range(3)]
    for i in range(6): w.add("parent", w.key(i), w.key(i+1))
    w.add("attribute", w.key(6), {"color": colors[0], "habitat": habitats[0]})
    w.add("attribute", w.key(3), {"color": None, "habitat": habitats[1]})
    override = w.add("attribute", w.key(2), {"color": colors[1], "habitat": None})
    w.add("parent", w.key(8), w.key(9)); w.add("parent", w.key(9), w.key(8))
    w.add("attribute", w.key(10), {"color": colors[0], "habitat": None}, w.order+90)
    w.add("attribute", w.key(10), {"color": colors[2], "habitat": None}, w.order+90)
    specs = [(0,"color",[]), (0,"habitat",[]), (1,"color",[override]), (2,"habitat",[]),
             (3,"color",[]), (5,"habitat",[]), (0,"color",[override]), (1,"habitat",[]),
             (2,"color",[override]), (4,"color",[]), (4,"habitat",[]), (6,"color",[])]
    selected = specs if w.hold else [(3,"color",[]), (4,"habitat",[]), (2,"color",[]),
                                    (5,"color",[]), (3,"habitat",[]), (3,"color",[override])]
    for node, field, omitted in selected:
        suffix = f" Ignore record {override}." if omitted else ""
        w.ask("inheritance_counterfactual" if omitted else "nearest_field_inheritance",
              {"operation": "bio", "key": w.key(node), "field": field, "ignore_ids": omitted},
              f"What {field} does catalog entry {w.key(node)} inherit?{suffix}",
              f"Find the nearest explicitly assigned {field} for fictional specimen {w.key(node)} along its ancestry.{suffix}",
              colors if field == "color" else habitats)
    for node in [8, 10, 11, 9][:4 if w.hold else 2]:
        w.ask("conflict" if node == 10 else ("cycle" if node in (8,9) else "missing"),
              {"operation": "bio", "key": w.key(node), "field": "color"},
              f"What color does catalog entry {w.key(node)} inherit?",
              f"Find the nearest explicitly assigned color for fictional specimen {w.key(node)} along its ancestry.", colors)


BUILDERS = dict(zip(DOMAINS, (graph, inventory, threshold, access, temporal, bio)))


def build_dataset():
    from .oracle import answer
    rng = random.Random(SEED)
    memories, cases, expected = [], [], {}
    label_counts = {}
    for split in ("development", "holdout"):
        for di, domain in enumerate(DOMAINS):
            w = World(domain, split, rng); BUILDERS[domain](w)
            # Physical event order carries no precedence; explicit order fields do.
            rng.shuffle(w.records)
            representation = ("table", "events", "json")[(di + int(w.hold)) % 3]
            mid = f"{domain}/{split}"
            rules = {"complete_ledger": True} if domain == "inventory" else {}
            raw = render_records(domain, w.records, representation)
            source = {"schema": SCHEMA, "domain": domain, "records": w.records, "rules": rules}
            memory = {**source, "id": mid, "tenant_id": mid, "version": "v1", "split": split,
                      "representation": representation, "raw_text": raw, "state_text": raw, "source": source}
            memories.append(memory)
            for qi, q in enumerate(w.queries):
                resolved = answer(memory, q["request"])
                pool = list(dict.fromkeys(str(x) for x in q["choice_pool"] if str(x) not in (resolved.value, UNKNOWN)))
                distractors = rng.sample(pool, 3 if resolved.value == UNKNOWN else 2)
                options = distractors + ([UNKNOWN] if resolved.value != UNKNOWN else []) + [resolved.value]
                rng.shuffle(options)
                # Balance the answer label independently of semantics/domain.
                stratum = (split, resolved.value == UNKNOWN)
                target_position = label_counts.get(stratum, 0) % 4
                label_counts[stratum] = label_counts.get(stratum, 0) + 1
                old = options.index(resolved.value)
                options[old], options[target_position] = options[target_position], options[old]
                cid = f"{domain}-{split}-{qi+1:02}"
                cases.append({"id": cid, "memory_id": mid, "domain": domain, "split": split,
                              "category": q["category"], "question": q["question"], "options": options})
                expected[cid] = {"expected_answer": resolved.value, "expected_index": target_position,
                                 "reason": resolved.reason, "support_ids": list(resolved.support_ids),
                                 "is_unknown": resolved.value == UNKNOWN, "answerable": resolved.value != UNKNOWN,
                                 "query": q["request"]}
    return ({"schema": "decision-memory-challenge-inputs-v1", "seed": SEED, "domains": list(DOMAINS),
             "memories": memories, "cases": cases,
             "scope": "Synthetic competence probe; fictional policies/catalogs, no industrial, security or clinical validation."},
            {"schema": "decision-memory-challenge-oracle-v1", "seed": SEED, "cases": expected,
             "sealed_split": "holdout", "development_cases": 48, "holdout_cases": 96})
