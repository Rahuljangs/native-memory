"""Independent scoring-only semantics; never imported by inference or compiler.

This resolver reads typed source records and oracle-side query plans. It does not
use the optional memory compiler, model outputs, or rendered derived facts.
"""
from __future__ import annotations

from dataclasses import dataclass
from fractions import Fraction
import json

UNKNOWN = "UNKNOWN"


@dataclass(frozen=True)
class Answer:
    value: str
    reason: str
    support_ids: tuple[str, ...] = ()


def _finish(value, reason, ids):
    return Answer(str(value), reason, tuple(dict.fromkeys(ids)))


def _current(records, kind, key):
    found = [r for r in records if r["kind"] == kind and r["key"] == key]
    if not found:
        return [], []
    top = max(r["order"] for r in found)
    winners = [r for r in found if r["order"] == top]
    distinct = {}
    for row in winners:
        value = row["value"]
        distinct[json.dumps(value, sort_keys=True, separators=(",", ":"))] = value
    return list(distinct.values()), [r["id"] for r in winners]


def _groups(records, kind):
    return {key: _current(records, kind, key) for key in sorted({r["key"] for r in records if r["kind"] == kind})}


def answer(memory, query):
    if query["operation"] != memory["domain"]:
        raise ValueError("Oracle operation does not match source domain")
    omitted = set(query.get("ignore_ids", []))
    if not omitted.issubset({r["id"] for r in memory["records"]}):
        raise ValueError("Query omits a nonexistent source record")
    records = [r for r in memory["records"] if r["id"] not in omitted]
    kind, used = query["operation"], []
    if kind == "graph":
        node, seen = query["key"], set()
        while node not in seen:
            seen.add(node)
            labels, li = _current(records, "label", node)
            links, ei = _current(records, "link", node)
            used.extend(li + ei)
            if len(labels) > 1 or len(links) > 1 or (labels and links):
                return _finish(UNKNOWN, "conflict", used)
            if labels:
                return _finish(labels[0], "resolved", used)
            if not links:
                return _finish(UNKNOWN, "missing", used)
            node = links[0]
        return _finish(UNKNOWN, "cycle", used)

    if kind == "inventory":
        if memory["rules"] != {"complete_ledger": True}:
            raise ValueError("Inventory totals require an explicitly complete ledger")
        total, found = 0, False
        for values, ids in _groups(records, "stock").values():
            relevant = [v for v in values if v["item"] == query["key"]]
            if not relevant:
                continue
            used.extend(ids); found = True
            if len(values) > 1:
                return _finish(UNKNOWN, "conflict", used)
            value = relevant[0]
            if value["unit"] != "piece" or type(value["quantity"]) is not int:
                raise ValueError("Malformed inventory quantity")
            total += value["quantity"]
        return _finish(total if found else UNKNOWN, "resolved" if found else "missing", used)

    if kind == "threshold":
        measurements, mi = _current(records, "measurement", query["key"])
        policies, pi = _current(records, "policy", query["key"])
        if "measurement_override" in query:
            measurements, mi = [query["measurement_override"]], []
        used.extend(mi + pi)
        if len(measurements) != 1 or len(policies) != 1:
            return _finish(UNKNOWN, "conflict" if len(measurements) > 1 or len(policies) > 1 else "missing", used)
        units = {"mg": Fraction(1, 1000), "g": Fraction(1), "kg": Fraction(1000)}
        m, p = measurements[0], policies[0]
        left, right = m["amount"] * units[m["unit"]], p["amount"] * units[p["unit"]]
        hit = {"lt": left < right, "le": left <= right, "gt": left > right, "ge": left >= right}[p["operator"]]
        return _finish(p["true_label"] if hit else p["false_label"], "resolved", used)

    if kind == "access":
        memberships, mi = _current(records, "membership", query["user"])
        if "membership_override" in query:
            memberships, mi = [query["membership_override"]], []
        used.extend(mi)
        if len(memberships) != 1:
            return _finish(UNKNOWN, "conflict" if memberships else "missing", used)
        groups = set(memberships[0])
        applicable = []
        for record_kind in ("access_rule", "exception"):
            for values, ids in _groups(records, record_kind).values():
                relevant = [v for v in values if v["resource"] == query["resource"] and (
                    v["user"] == query["user"] if record_kind == "exception" else
                    v["group"] in groups and v.get("excluded_group") not in groups)]
                if not relevant:
                    continue
                if len(values) != 1:
                    return _finish(UNKNOWN, "conflict", used + ids)
                applicable.append((relevant[0], ids))
        if not applicable:
            return _finish("DENY", "closed_world_default", used)
        greatest = max(v["priority"] for v, _ in applicable)
        winners = [(v, ids) for v, ids in applicable if v["priority"] == greatest]
        effects = {v["effect"] for v, _ in winners}
        used.extend(i for _, ids in winners for i in ids)
        return _finish(next(iter(effects)) if len(effects) == 1 else UNKNOWN,
                       "resolved" if len(effects) == 1 else "conflict", used)

    if kind == "temporal":
        active = []
        for values, ids in _groups(records, "interval").values():
            relevant = [v for v in values if v["entity"] == query["key"] and v["start"] <= query["time"] < v["end"]]
            if not relevant:
                continue
            if len(values) != 1:
                return _finish(UNKNOWN, "conflict", used + ids)
            active.append((relevant[0], ids))
        if not active:
            return _finish(UNKNOWN, "missing", used)
        greatest = max(v["priority"] for v, _ in active)
        winners = [(v, ids) for v, ids in active if v["priority"] == greatest]
        labels = {v["label"] for v, _ in winners}
        used.extend(i for _, ids in winners for i in ids)
        return _finish(next(iter(labels)) if len(labels) == 1 else UNKNOWN,
                       "resolved" if len(labels) == 1 else "conflict", used)

    if kind == "bio":
        node, seen = query["key"], set()
        while node not in seen:
            seen.add(node)
            attrs, ai = _current(records, "attribute", node)
            used.extend(ai)
            if len(attrs) > 1:
                return _finish(UNKNOWN, "conflict", used)
            if attrs and attrs[0].get(query["field"]) is not None:
                return _finish(attrs[0][query["field"]], "resolved", used)
            parents, pi = _current(records, "parent", node)
            used.extend(pi)
            if len(parents) != 1:
                return _finish(UNKNOWN, "conflict" if parents else "missing", used)
            node = parents[0]
        return _finish(UNKNOWN, "cycle", used)
    raise ValueError("Unsupported oracle domain")


def audit_labels(dataset, oracle):
    """Recompute every target from raw sources and the separate oracle-side plan."""
    memories = {m["id"]: m for m in dataset["memories"]}
    cases = {c["id"]: c for c in dataset["cases"]}
    if len(cases) != len(dataset["cases"]) or set(cases) != set(oracle["cases"]):
        raise ValueError("Oracle case coverage differs")
    for cid, case in cases.items():
        expected = oracle["cases"][cid]
        resolved = answer(memories[case["memory_id"]], expected["query"])
        if (expected["expected_answer"] != resolved.value
                or case["options"][expected["expected_index"]] != resolved.value
                or expected["reason"] != resolved.reason
                or expected["support_ids"] != list(resolved.support_ids)
                or expected["is_unknown"] != (resolved.value == UNKNOWN)
                or expected["answerable"] != (resolved.value != UNKNOWN)):
            raise ValueError(f"Oracle evidence differs: {cid}")
    return {"cases": len(cases), "unknown": sum(v["is_unknown"] for v in oracle["cases"].values())}
