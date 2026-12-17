"""CPU proofs by examples, exhaustive small worlds, and independent replay."""
from copy import deepcopy
from dataclasses import asdict
from fractions import Fraction
from itertools import product
import hashlib
import json
import random
import unittest

from decision_memory_compiler import CompilerInputError, compile_memory


def memory(domain, rows):
    return {"schema": "typed-record-memory-v1", "id": "memory", "tenant_id": "customer",
            "version": "v1", "domain": domain, "records": rows,
            "rules": {"complete_ledger": True} if domain == "inventory" else {}}


def row(kind, key, value, order=1, rid=None):
    return {"id": rid or kind + ":" + key, "kind": kind, "key": key,
            "value": value, "order": order}


def values(result, kind):
    return {json.dumps(f["key"], sort_keys=True): f["value"] for f in result.trace if f["kind"] == kind}


def get(result, kind, key):
    return values(result, kind).get(json.dumps(key, sort_keys=True))


def latest(rows, kind, key):
    """Test-only independent replay: visit distinct epochs in order."""
    active = []
    for epoch in sorted({r["order"] for r in rows}):
        at = [r["value"] for r in rows if (r["kind"], r["key"], r["order"]) == (kind, key, epoch)]
        if at:
            active = []
            for value in at:
                if value not in active:
                    active.append(value)
    return active


class CompilerContractTests(unittest.TestCase):
    def test_determinism_nonmutation_source_hashes_and_no_query_channel(self):
        spec = memory("graph", [row("label", "a", "green", rid="old"),
                                row("label", "a", "blue", 2, "new"),
                                row("link", "b", "a", 3, "edge")])
        before = deepcopy(spec)
        out = compile_memory(spec, "materialized")
        self.assertEqual(spec, before)
        reversed_spec = deepcopy(spec); reversed_spec["records"].reverse()
        other = compile_memory(reversed_spec, "materialized")
        self.assertEqual(out.state_text, other.state_text)
        self.assertEqual(out.trace, other.trace)
        self.assertEqual(out.metadata["normalized_records_sha256"], other.metadata["normalized_records_sha256"])
        self.assertNotEqual(out.metadata["source_input_sha256"], other.metadata["source_input_sha256"])
        self.assertEqual(out.metadata["state_text_sha256"], hashlib.sha256(out.state_text.encode()).hexdigest())
        self.assertEqual(json.loads(json.dumps(asdict(out)))["trace"], out.trace)
        for forbidden in ("question", "questions", "options", "oracle", "expected_index", "cases"):
            bad = deepcopy(spec); bad[forbidden] = []
            with self.subTest(forbidden=forbidden), self.assertRaises(CompilerInputError):
                compile_memory(bad)
        self.assertFalse(out.metadata["query_dependent"])
        self.assertTrue(out.metadata["retains_all_versions"])
        self.assertTrue(out.metadata["symbolic_preprocessing"])

    def test_aliases_are_checked_but_rendered_raw_text_is_not_read(self):
        spec = memory("graph", [row("label", "a", "correct")])
        base = compile_memory(spec)
        spec.update(raw_text="Irrelevant arbitrary representation", state_text="Irrelevant arbitrary representation",
                    representation="json", split="held_out")
        spec["source"] = {k: deepcopy(spec[k]) for k in ("schema", "domain", "records", "rules")}
        self.assertEqual(base.state_text, compile_memory(spec).state_text)
        bad = deepcopy(spec); bad["state_text"] = "other"
        with self.assertRaises(CompilerInputError): compile_memory(bad)
        bad = deepcopy(spec); bad["source"]["records"][0]["value"] = "other"
        with self.assertRaises(CompilerInputError): compile_memory(bad)

    def test_duplicate_ids_and_unsupported_types_fail_closed(self):
        basic = memory("threshold", [row("measurement", "a", {"amount": 1, "unit": "g"})])
        mutations = [lambda m: m.update(domain=[]), lambda m: m.update(rules={"guess": True}),
                     lambda m: m["records"].append(deepcopy(m["records"][0])),
                     lambda m: m["records"][0].update(kind=[]),
                     lambda m: m["records"][0].update(order=True),
                     lambda m: m["records"][0]["value"].update(amount=True),
                     lambda m: m["records"][0]["value"].update(amount=1.1),
                     lambda m: m["records"][0]["value"].update(amount=float("nan")),
                     lambda m: m["records"][0]["value"].update(unit=[]),
                     lambda m: m["records"][0].update(unexpected="answer")]
        for mutate in mutations:
            bad = deepcopy(basic); mutate(bad)
            with self.assertRaises(CompilerInputError): compile_memory(bad)
        with self.assertRaises(CompilerInputError): compile_memory(basic, [])
        for rules in ({}, {"complete_ledger": 1}, {"complete_ledger": False}):
            bad = memory("inventory", []); bad["rules"] = rules
            with self.assertRaises(CompilerInputError): compile_memory(bad)

    def test_duplicates_history_and_omission_sensitive_provenance(self):
        spec = memory("graph", [row("label", "x", "old", 1, "a"),
                                row("label", "x", "new", 2, "b"),
                                row("label", "x", "new", 2, "c")])
        result = compile_memory(spec, "materialized")
        self.assertEqual(result.metadata["rendered_ledger_rows"], 2)
        self.assertEqual(result.metadata["all_source_ids"], ["a", "b", "c"])
        self.assertEqual(result.trace[0]["source_ids"], ["b", "c"])
        self.assertIn('["b","c"]', result.state_text)
        self.assertIn('"old"', result.state_text)
        self.assertEqual(get(result, "graph_label", "x"), "new")
        for removed, expected in (({"b"}, "new"), ({"b", "c"}, "old"), ({"a"}, "new")):
            altered = deepcopy(spec); altered["records"] = [r for r in spec["records"] if r["id"] not in removed]
            self.assertEqual(get(compile_memory(altered, "materialized"), "graph_label", "x"), expected)
        for fact in result.trace:
            self.assertLessEqual(set(fact["source_ids"]), set(result.metadata["record_sha256"]))

    def test_membership_list_normalization_cannot_silently_resolve_a_conflict(self):
        spec = memory("access", [row("membership", "u", ["a", "b", "a"], rid="m1"),
                                 row("membership", "u", ["b", "a"], rid="m2"),
                                 row("access_rule", "r", {"group": "a", "resource": "res", "effect": "ALLOW",
                                     "priority": 2, "excluded_group": None})])
        result = compile_memory(spec, "materialized")
        self.assertEqual(result.metadata["conflicted_current_keys"], 1)
        self.assertIsNone(get(result, "access", {"user": "u", "resource": "res"}))
        self.assertNotEqual(result.metadata["record_sha256"]["m1"], result.metadata["record_sha256"]["m2"])
        self.assertEqual(spec["records"][0]["value"], ["a", "b", "a"])


class CompilerSemanticsTests(unittest.TestCase):
    def test_graph_small_world_exhaustive_terminal_missing_cycle_and_dual_kind(self):
        # 5 choices at each of 3 nodes: 125 complete functional graphs with sinks.
        # The independent walker accesses raw records, not compiler internals.
        for choices in product(("label", "missing", "a", "b", "c"), repeat=3):
            rows = []
            for key, choice in zip("abc", choices):
                if choice == "label": rows.append(row("label", key, "value-" + key))
                elif choice != "missing": rows.append(row("link", key, choice))
            out = compile_memory(memory("graph", rows), "materialized")
            for start in "abc":
                node, path, expected = start, [], None
                while node not in path:
                    path.append(node)
                    ls, es = latest(rows, "label", node), latest(rows, "link", node)
                    if len(ls) == 1 and not es: expected = ls[0]; break
                    if len(es) != 1 or ls: break
                    node = es[0]
                self.assertEqual(get(out, "graph_label", start), expected)
        rows = [row("link", "a", "b"), row("label", "b", "ok"), row("label", "a", "both")]
        self.assertIsNone(get(compile_memory(memory("graph", rows), "materialized"), "graph_label", "a"))
        rows = [row("label", "a", "x", 9, "x"), row("label", "a", "y", 9, "y")]
        self.assertIsNone(get(compile_memory(memory("graph", rows), "materialized"), "graph_label", "a"))

    def test_inventory_random_signed_updates_and_competing_items(self):
        rng = random.Random(2026110217)
        for iteration in range(60):
            rows = []
            for n in range(12):
                rows.append(row("stock", f"lot{rng.randrange(4)}", {"item": f"item{rng.randrange(3)}",
                    "quantity": rng.randrange(-20, 21), "unit": "piece"}, rng.randrange(4), str(n)))
            out = compile_memory(memory("inventory", rows), "materialized")
            for item in ("item0", "item1", "item2", "missing"):
                total, found, conflict = 0, False, False
                for lot in {r["key"] for r in rows}:
                    candidates = latest(rows, "stock", lot)
                    relevant = [v for v in candidates if v["item"] == item]
                    if relevant:
                        found = True
                        if len(candidates) > 1: conflict = True
                        else: total += relevant[0]["quantity"]
                self.assertEqual(get(out, "total_pieces", item), None if conflict or not found else total)

    def test_threshold_all_exact_boundaries_and_large_integers(self):
        scales = {"mg": Fraction(1, 1000), "g": Fraction(1), "kg": Fraction(1000)}
        for op, mu, pu, delta in product(("lt", "le", "gt", "ge"), scales, scales, (-1, 0, 1)):
            # Around the same large exact physical mass; no float coercion.
            common_g = 10**24
            amount = int(common_g / scales[mu]) + delta
            bound = int(common_g / scales[pu])
            rows = [row("measurement", "device", {"amount": amount, "unit": mu}),
                    row("policy", "device", {"amount": bound, "unit": pu, "operator": op,
                        "true_label": "pass", "false_label": "hold"})]
            left, right = amount * scales[mu], bound * scales[pu]
            truth = {"lt": left < right, "le": left <= right, "gt": left > right, "ge": left >= right}[op]
            self.assertEqual(get(compile_memory(memory("threshold", rows), "materialized"),
                                 "threshold_decision", "device"), "pass" if truth else "hold")
        self.assertIsNone(get(compile_memory(memory("threshold", rows[:1]), "materialized"),
                              "threshold_decision", "device"))

    def test_access_exclusions_exceptions_priority_ties_and_relevant_conflicts(self):
        def rule(rid, group, effect, priority, excluded=None):
            return row("access_rule", rid, {"group": group, "resource": "vault", "effect": effect,
                       "priority": priority, "excluded_group": excluded})
        policy = [rule("r1", "staff", "ALLOW", 3, "suspended"), rule("r2", "restricted", "DENY", 4)]
        all_groups = [[], ["staff"], ["staff", "suspended"], ["staff", "restricted"]]
        for groups, exception in product(all_groups, (None, ("ALLOW", 5), ("DENY", 3))):
            rows = [row("membership", "u", groups), *policy]
            candidates = []
            if "staff" in groups and "suspended" not in groups: candidates.append((3, "ALLOW"))
            if "restricted" in groups: candidates.append((4, "DENY"))
            if exception:
                effect, priority = exception
                rows.append(row("exception", "e", {"user": "u", "resource": "vault", "effect": effect, "priority": priority}))
                candidates.append((priority, effect))
            top = max((p for p, _ in candidates), default=None)
            effects = {effect for priority, effect in candidates if priority == top}
            expected = "DENY" if not effects else next(iter(effects)) if len(effects) == 1 else None
            self.assertEqual(get(compile_memory(memory("access", rows), "materialized"),
                                 "access", {"user": "u", "resource": "vault"}), expected)
        conflict = rule("r3", "staff", "DENY", -100); conflict["id"] = "conflict"
        conflict2 = rule("r3", "elsewhere", "ALLOW", -100)
        # Explicit fail-closed contract: even lower priority ambiguous relevant input blocks resolution.
        rows = [row("membership", "u", ["staff"]), *policy, conflict, conflict2]
        self.assertIsNone(get(compile_memory(memory("access", rows), "materialized"),
                              "access", {"user": "u", "resource": "vault"}))

    def test_temporal_random_sweep_matches_direct_time_evaluation(self):
        rng = random.Random(2026110218)
        for world in range(60):
            rows = []
            for i in range(10):
                start = rng.randrange(-4, 6)
                rows.append(row("interval", "slot" + str(rng.randrange(5)), {"entity": "e", "start": start,
                    "end": start + rng.randrange(1, 5), "priority": rng.randrange(3), "label": rng.choice(["x", "y"])},
                    rng.randrange(3), str(i)))
            out = compile_memory(memory("temporal", rows), "materialized")
            for time in range(-6, 12):
                candidates, conflict = [], False
                for slot in {r["key"] for r in rows}:
                    alternatives = latest(rows, "interval", slot)
                    active = [v for v in alternatives if v["start"] <= time < v["end"]]
                    if active and len(alternatives) > 1: conflict = True
                    elif active: candidates += active
                priority = max((v["priority"] for v in candidates), default=None)
                top = {v["label"] for v in candidates if v["priority"] == priority}
                expected = next(iter(top)) if not conflict and len(top) == 1 else None
                hit = [f for f in out.trace if f["key"]["start"] <= time < f["key"]["end"]]
                self.assertLessEqual(len(hit), 1)
                self.assertEqual(hit[0]["value"] if hit else None, expected)

    def test_bio_nearest_explicit_field_blocks_irrelevant_ancestor_issues(self):
        rows = [row("parent", "leaf", "middle"), row("parent", "middle", "root"),
                row("parent", "root", "middle"),
                row("attribute", "leaf", {"color": "violet", "habitat": None}),
                row("attribute", "middle", {"color": None, "habitat": "ridge"})]
        out = compile_memory(memory("bio", rows), "materialized")
        self.assertEqual(get(out, "color", "leaf"), "violet")
        self.assertEqual(get(out, "habitat", "leaf"), "ridge")
        self.assertIsNone(get(out, "color", "middle"))
        self.assertEqual(get(out, "habitat", "root"), "ridge")
        rows.append(row("attribute", "middle", {"color": "gold", "habitat": "ridge"}, rid="opposed"))
        out = compile_memory(memory("bio", rows), "materialized")
        self.assertEqual(get(out, "color", "leaf"), "violet")
        self.assertIsNone(get(out, "habitat", "leaf"))  # Whole required attribute record conflicts.


class CompilerFixtureIntegrationTests(unittest.TestCase):
    def test_all_frozen_fixture_defaults_and_counterfactual_recompilations(self):
        # The fixture author's independent oracle is used only by CPU tests.
        # Production compile_memory never receives these plans or labels.
        from decision_memory_challenge.fixtures import build_dataset
        from decision_memory_challenge.oracle import answer
        data, oracle = build_dataset()
        memories = {m["id"]: m for m in data["memories"]}
        seen = 0
        for case in data["cases"]:
            spec = deepcopy(memories[case["memory_id"]])
            query = oracle["cases"][case["id"]]["query"]
            expected = answer(spec, query).value
            spec["records"] = [r for r in spec["records"] if r["id"] not in query.get("ignore_ids", [])]
            if "measurement_override" in query:
                spec["records"].append(row("measurement", query["key"], query["measurement_override"], 10**9, "test-override"))
            if "membership_override" in query:
                spec["records"].append(row("membership", query["user"], query["membership_override"], 10**9, "test-override"))
            for alias in ("source", "raw_text", "state_text"):
                spec.pop(alias, None)
            out = compile_memory(spec, "materialized")
            domain = spec["domain"]
            if domain == "temporal":
                found = [f["value"] for f in out.trace if f["key"]["entity"] == query["key"]
                         and f["key"]["start"] <= query["time"] < f["key"]["end"]]
                actual = found[0] if found else None
            elif domain == "access":
                actual = get(out, "access", {"user": query["user"], "resource": query["resource"]})
            else:
                kind = {"graph": "graph_label", "inventory": "total_pieces", "threshold": "threshold_decision",
                        "bio": query.get("field")}[domain]
                actual = get(out, kind, query["key"])
            self.assertEqual("UNKNOWN" if actual is None else str(actual), expected, case["id"])
            seen += 1
        self.assertEqual(seen, 144)


if __name__ == "__main__":
    unittest.main()
