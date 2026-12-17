"""A finite, deterministic compiler for six declared record schemas.

This is symbolic preprocessing, not learned reasoning or a new model. Source
history is never discarded: a later query may exclude a record and reveal an
older version. Derived facts describe only the default, unmodified ledger.
Latest means greatest integer order per (kind,key); distinct values tied at
that order are unresolved. No case, question, option or answer oracle is used.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

SCHEMA = "typed-record-memory-v1"
KINDS = {"graph": {"link", "label"}, "inventory": {"stock"},
         "threshold": {"measurement", "policy"},
         "access": {"membership", "access_rule", "exception"},
         "temporal": {"interval"}, "bio": {"parent", "attribute"}}
SEMANTICS = {
    "graph": "Follow link edges to a terminal label. Missing links, cycles, tied conflicts, or a node with both a link and a label give UNKNOWN.",
    "inventory": "The lot ledger is complete. Sum signed piece quantities of current lots for each item. An absent item is UNKNOWN. A conflicted lot makes every item named by its competing values UNKNOWN.",
    "threshold": "Compare the current measurement with its current policy using the stated strict/non-strict operator and exact mass conversion: 1 g=1000 mg; 1 kg=1000000 mg. Missing or conflicted input is UNKNOWN.",
    "access": "A known membership is required. Apply group rules unless the user belongs to excluded_group, and apply matching user exceptions. Highest priority wins; opposite effects tied at the highest priority give UNKNOWN. No match gives DENY. Missing/conflicted membership or a potentially relevant conflicted rule gives UNKNOWN.",
    "temporal": "Intervals are half-open [start,end). At a time, choose the active label with highest priority. Different labels tied at that priority, no active interval, or a potentially active conflicted interval give UNKNOWN.",
    "bio": "For color or habitat, use the nearest ancestor with a non-null explicit value. A nearer value overrides ancestors. Missing ancestry, a cycle before a value, or a conflict on a required attribute/parent gives UNKNOWN. All organisms are fictional.",
}


class CompilerInputError(ValueError):
    pass


@dataclass(frozen=True)
class CompilationResult:
    state_text: str
    metadata: dict
    trace: list[dict]


def _json(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)


def _hash(value):
    return hashlib.sha256(_json(value).encode()).hexdigest()


def _require(condition, message):
    if not condition:
        raise CompilerInputError(message)


def _string(value):
    return type(value) is str and bool(value)


def _integer(value):
    return type(value) is int


def _object(value, keys):
    _require(type(value) is dict and set(value) == set(keys), "Unexpected record value fields")


def _value(kind, value):
    if kind in {"link", "label", "parent"}:
        _require(_string(value), "Expected an entity/label string")
    elif kind == "stock":
        _object(value, ("item", "quantity", "unit"))
        _require(_string(value["item"]) and _integer(value["quantity"]) and value["unit"] == "piece", "Invalid piece stock")
    elif kind in {"measurement", "policy"}:
        keys = ("amount", "unit") if kind == "measurement" else ("amount", "unit", "operator", "true_label", "false_label")
        _object(value, keys)
        _require(_integer(value["amount"]) and type(value["unit"]) is str
                 and value["unit"] in {"mg", "g", "kg"}, "Invalid exact mass")
        if kind == "policy":
            _require(type(value["operator"]) is str and value["operator"] in {"lt", "le", "gt", "ge"}
                     and _string(value["true_label"]) and _string(value["false_label"]), "Invalid threshold policy")
    elif kind == "membership":
        _require(type(value) is list and all(_string(x) for x in value), "Invalid group membership")
        # Conflict identity follows the declared JSON record, before set-like
        # membership use. Normalizing lists here could silently resolve a tie.
    elif kind in {"access_rule", "exception"}:
        keys = ("group", "resource", "effect", "priority", "excluded_group") if kind == "access_rule" else ("user", "resource", "effect", "priority")
        _object(value, keys)
        _require(_string(value["resource"]) and type(value["effect"]) is str and value["effect"] in {"ALLOW", "DENY"}
                 and _integer(value["priority"]), "Invalid access policy")
        _require(_string(value["group"] if kind == "access_rule" else value["user"]), "Invalid access subject")
        if kind == "access_rule":
            _require(value["excluded_group"] is None or _string(value["excluded_group"]), "Invalid excluded group")
    elif kind == "interval":
        _object(value, ("entity", "start", "end", "label", "priority"))
        _require(_string(value["entity"]) and _string(value["label"])
                 and all(_integer(value[k]) for k in ("start", "end", "priority"))
                 and value["start"] < value["end"], "Invalid half-open interval")
    elif kind == "attribute":
        _object(value, ("color", "habitat"))
        _require(all(x is None or _string(x) for x in value.values()), "Invalid fictional attribute")
    return value


def _validate(spec):
    _require(type(spec) is dict, "Memory must be an object")
    allowed = {"schema", "id", "tenant_id", "version", "domain", "records", "rules", "raw_text", "representation",
               "split", "state_text", "source"}
    required = {"schema", "id", "tenant_id", "version", "domain", "records", "rules"}
    _require(required <= set(spec) <= allowed, "Only memory fields are accepted; queries/options/oracles are forbidden")
    _require(spec["schema"] == SCHEMA and type(spec["domain"]) is str and spec["domain"] in KINDS,
             "Unsupported memory schema/domain")
    _require(all(_string(spec[k]) for k in ("id", "tenant_id", "version")), "Memory identity must be nonempty strings")
    _require(type(spec["records"]) is list and len(spec["records"]) <= 10000, "Invalid/oversized record list")
    expected_rules = {"complete_ledger": True} if spec["domain"] == "inventory" else {}
    _require(type(spec["rules"]) is dict and spec["rules"] == expected_rules
             and (spec["domain"] != "inventory" or spec["rules"]["complete_ledger"] is True),
             "Unsupported rule overrides; schema semantics must be explicit")
    _require("raw_text" not in spec or type(spec["raw_text"]) is str, "raw_text must be a string")
    _require("representation" not in spec or type(spec["representation"]) is str, "representation must be a string")
    _require("split" not in spec or _string(spec["split"]), "split must be a nonempty string")
    _require("state_text" not in spec or (type(spec["state_text"]) is str
             and spec["state_text"] == spec.get("raw_text")), "state_text must alias raw_text")
    _require("source" not in spec or spec["source"] == {
        k: spec[k] for k in ("schema", "domain", "records", "rules")}, "source alias differs from source records")
    records, ids = [], set()
    for raw in spec["records"]:
        _require(type(raw) is dict and {"id", "kind", "key", "value", "order"} <= set(raw)
                 <= {"id", "kind", "key", "value", "order", "source"}, "Unexpected record fields")
        _require(_string(raw["id"]) and raw["id"] not in ids, "Record IDs must be unique")
        _require(type(raw["kind"]) is str and raw["kind"] in KINDS[spec["domain"]] and _string(raw["key"])
                 and _integer(raw["order"]), "Invalid record kind/key/order")
        _require("source" not in raw or _string(raw["source"]), "Invalid source provenance")
        ids.add(raw["id"])
        try:
            record = json.loads(_json(raw))  # Detach all input-owned containers.
        except (TypeError, ValueError) as error:
            raise CompilerInputError("Records must contain finite JSON values") from error
        record["value"] = _value(record["kind"], record["value"])
        records.append(record)
    return sorted(records, key=lambda r: (r["order"], r["kind"], r["key"], r["id"]))


def _current(records):
    buckets = {}
    for record in records:
        buckets.setdefault((record["kind"], record["key"]), []).append(record)
    result = {}
    for key, history in buckets.items():
        order = max(r["order"] for r in history)
        latest = [r for r in history if r["order"] == order]
        alternatives = {_json(r["value"]): r["value"] for r in latest}
        result[key] = {"values": [alternatives[k] for k in sorted(alternatives)],
                       "source_ids": sorted(r["id"] for r in latest), "order": order,
                       "conflict": len(alternatives) > 1}
    return result


def _fact(kind, key, value, sources, reason="resolved", **extra):
    return {"kind": kind, "key": key, "status": "unknown" if value is None else "known",
            "value": value, "source_ids": sorted(set(sources)), "reason": reason, **extra}


def _derive_graph(current):
    nodes = {key for _, key in current} | {v for (kind, _), rec in current.items() if kind == "link" for v in rec["values"]}
    result = []
    for start in sorted(nodes):
        key, seen, sources = start, set(), []
        while True:
            if key in seen:
                fact = _fact("graph_label", start, None, sources, "cycle"); break
            seen.add(key)
            label, link = current.get(("label", key)), current.get(("link", key))
            sources += [s for rec in (label, link) if rec for s in rec["source_ids"]]
            if label and link:
                fact = _fact("graph_label", start, None, sources, "both_label_and_link"); break
            rec = label or link
            if rec is None or rec["conflict"]:
                fact = _fact("graph_label", start, None, sources, "missing" if rec is None else "conflict"); break
            if label:
                fact = _fact("graph_label", start, label["values"][0], sources); break
            key = link["values"][0]
        result.append(fact)
    return result


def _derive_inventory(current):
    items = sorted({v["item"] for rec in current.values() for v in rec["values"]})
    result = []
    for item in items:
        relevant = [rec for rec in current.values() if any(v["item"] == item for v in rec["values"])]
        sources = [s for rec in relevant for s in rec["source_ids"]]
        conflict = any(rec["conflict"] for rec in relevant)
        total = None if conflict else sum(rec["values"][0]["quantity"] for rec in relevant)
        result.append(_fact("total_pieces", item, total, sources, "conflicted_lot" if conflict else "resolved"))
    return result


def _derive_threshold(current):
    result = []
    factors = {"mg": 1, "g": 1000, "kg": 1000000}
    for key in sorted({key for _, key in current}):
        records = [current.get((kind, key)) for kind in ("measurement", "policy")]
        sources = [s for rec in records if rec for s in rec["source_ids"]]
        if any(rec is None or rec["conflict"] for rec in records):
            result.append(_fact("threshold_decision", key, None, sources, "missing_or_conflicted_input")); continue
        measurement, policy = [rec["values"][0] for rec in records]
        left, right = measurement["amount"] * factors[measurement["unit"]], policy["amount"] * factors[policy["unit"]]
        predicate = {"lt": left < right, "le": left <= right, "gt": left > right, "ge": left >= right}[policy["operator"]]
        result.append(_fact("threshold_decision", key, policy["true_label"] if predicate else policy["false_label"], sources))
    return result


def _derive_access(current):
    memberships = {key: rec for (kind, key), rec in current.items() if kind == "membership"}
    policies = [(kind, rec) for (kind, _), rec in current.items() if kind != "membership"]
    users = set(memberships) | {v["user"] for kind, rec in policies if kind == "exception" for v in rec["values"]}
    resources = {v["resource"] for _, rec in policies for v in rec["values"]}
    _require(len(users) * len(resources) <= 10000, "Access materialization exceeds fixed finite limit")
    result = []
    for user in sorted(users):
        membership = memberships.get(user)
        for resource in sorted(resources):
            sources = [] if membership is None else list(membership["source_ids"])
            key = {"user": user, "resource": resource}
            if membership is None or membership["conflict"]:
                result.append(_fact("access", key, None, sources, "missing_or_conflicted_membership")); continue
            groups = set(membership["values"][0]); candidates = []; conflicted = False
            for kind, rec in policies:
                matches = [v for v in rec["values"] if v["resource"] == resource and (
                    v["user"] == user if kind == "exception" else v["group"] in groups and v["excluded_group"] not in groups)]
                if not matches:
                    continue
                sources += rec["source_ids"]
                if rec["conflict"]:
                    conflicted = True
                else:
                    candidates += matches
            if conflicted:
                result.append(_fact("access", key, None, sources, "potentially_relevant_conflict")); continue
            priority = max((v["priority"] for v in candidates), default=None)
            effects = {v["effect"] for v in candidates if v["priority"] == priority}
            value = "DENY" if not effects else (next(iter(effects)) if len(effects) == 1 else None)
            result.append(_fact("access", key, value, sources, "opposed_top_priority" if len(effects) > 1 else "resolved"))
    return result


def _derive_temporal(current):
    entities = {v["entity"] for rec in current.values() for v in rec["values"]}
    result = []
    for entity in sorted(entities):
        boundaries = sorted({v[k] for rec in current.values() for v in rec["values"] if v["entity"] == entity for k in ("start", "end")})
        for start, end in zip(boundaries, boundaries[1:]):
            candidates, sources, conflicted = [], [], False
            for rec in current.values():
                matches = [v for v in rec["values"] if v["entity"] == entity and v["start"] <= start < v["end"]]
                if matches:
                    sources += rec["source_ids"]
                    if rec["conflict"]:
                        conflicted = True
                    else:
                        candidates += matches
            priority = max((v["priority"] for v in candidates), default=None)
            labels = {v["label"] for v in candidates if v["priority"] == priority}
            value = None if conflicted or len(labels) != 1 else next(iter(labels))
            reason = "potentially_active_conflict" if conflicted else ("no_active_interval" if not labels else ("opposed_top_priority" if len(labels) > 1 else "resolved"))
            result.append(_fact("effective_label", {"entity": entity, "start": start, "end": end}, value, sources, reason))
    return result


def _derive_bio(current):
    nodes = {key for _, key in current} | {v for (kind, _), rec in current.items() if kind == "parent" for v in rec["values"]}
    result = []
    for start in sorted(nodes):
        for field in ("color", "habitat"):
            key, seen, sources = start, set(), []
            while True:
                if key in seen:
                    fact = _fact(field, start, None, sources, "cycle"); break
                seen.add(key)
                attribute = current.get(("attribute", key))
                if attribute:
                    sources += attribute["source_ids"]
                    if attribute["conflict"]:
                        fact = _fact(field, start, None, sources, "conflicted_attribute"); break
                    value = attribute["values"][0][field]
                    if value is not None:
                        fact = _fact(field, start, value, sources); break
                parent = current.get(("parent", key))
                if parent:
                    sources += parent["source_ids"]
                if parent is None or parent["conflict"]:
                    fact = _fact(field, start, None, sources, "missing_or_conflicted_parent"); break
                key = parent["values"][0]
            result.append(fact)
    return result


DERIVE = {"graph": _derive_graph, "inventory": _derive_inventory, "threshold": _derive_threshold,
          "access": _derive_access, "temporal": _derive_temporal, "bio": _derive_bio}


def compile_memory(memory_spec, mode="canonical"):
    """Compile all source records, independently of any later request.

    All original record IDs/orders are retained, including superseded facts.
    Duplicate equivalent facts share a rendered line, but retain distinct IDs.
    The materialized view is sound only under the explicitly stated default
    schema semantics. Counterfactual queries must recompute from the ledger.
    """
    _require(type(mode) is str and mode in {"canonical", "materialized"}, "Unknown compiler mode")
    records = _validate(memory_spec)
    current = _current(records)
    grouped = {}
    for rec in records:
        key = (rec["kind"], rec["key"], rec["order"], _json(rec["value"]))
        grouped.setdefault(key, []).append(rec["id"])
    domain = memory_spec["domain"]
    lines = [f"Typed memory: domain={domain}; tenant={_json(memory_spec['tenant_id'])}; version={_json(memory_spec['version'])}.",
             "SOURCE LEDGER is authoritative. Greatest order per (kind,key) is current; distinct tied values are a conflict, not a last-line winner. IDs remain separate even when grouped.",
             SEMANTICS[domain],
             "For changed assumptions or ignored record IDs, apply that change to the source ledger and recompute; DEFAULT VIEW below applies only without changes.",
             "Ledger columns: source IDs | order | kind | key | value."]
    for (kind, key, order, value), ids in sorted(grouped.items(), key=lambda x: (x[0][2], x[0][0], x[0][1], x[0][3])):
        lines.append(f"{_json(sorted(ids))} | {order} | {kind} | {_json(key)} | {value}")
    trace = DERIVE[domain](current) if mode == "materialized" else []
    _require(len(trace) <= 10000, "Materialized view exceeds fixed finite limit")
    if trace:
        lines += ["DEFAULT VIEW (derived, not additional source records; UNKNOWN means unresolved):"]
        for fact in trace:
            value = "UNKNOWN" if fact["status"] == "unknown" else _json(fact["value"])
            lines.append(f"{fact['kind']}({_json(fact['key'])}) = {value} [sources {_json(fact['source_ids'])}]")
        if domain == "temporal":
            lines.append("Intervals in DEFAULT VIEW are half-open; outside the listed intervals the result is UNKNOWN.")
    state_text = "\n".join(lines)
    metadata = {"schema": "compiled-typed-memory-v1", "mode": mode, "domain": domain,
                "source_input_sha256": _hash(memory_spec), "normalized_records_sha256": _hash(records),
                "record_sha256": {r["id"]: _hash(r) for r in memory_spec["records"]},
                "source_provenance": {r["id"]: r.get("source") for r in records},
                "compiler_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "state_text_sha256": hashlib.sha256(state_text.encode()).hexdigest(),
                "trace_sha256": _hash(trace),
                "source_records": len(records), "rendered_ledger_rows": len(grouped),
                "current_keys": len(current), "conflicted_current_keys": sum(rec["conflict"] for rec in current.values()),
                "derived_facts": len(trace), "all_source_ids": sorted(r["id"] for r in records),
                "semantics": SEMANTICS[domain], "query_dependent": False, "retains_all_versions": True,
                "symbolic_preprocessing": True}
    return CompilationResult(state_text, metadata, trace)
