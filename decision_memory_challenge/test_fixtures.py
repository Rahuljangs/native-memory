"""CPU-only independent semantic tests; no model or compiler is imported."""
import copy
import json
import random
import unittest
from collections import Counter

from .fixtures import DOMAINS, build_dataset
from .oracle import answer, audit_labels


def memory(domain, rows):
    return {"domain": domain, "rules": {"complete_ledger": True} if domain == "inventory" else {},
            "records": [{"id": f"E{i}", "kind": kind, "key": key, "value": value, "order": order}
                        for i, (kind, key, value, order) in enumerate(rows)]}


class FixtureTests(unittest.TestCase):
    def test_reproducible_coverage_balance_and_no_labels_in_inputs(self):
        data, labels = build_dataset()
        self.assertEqual((data, labels), build_dataset())
        self.assertEqual(audit_labels(data, labels), {"cases": 144, "unknown": 36})
        self.assertEqual(len(data["memories"]), 12)
        counts = Counter((c["domain"], c["split"]) for c in data["cases"])
        for domain in DOMAINS:
            self.assertEqual(counts[domain, "development"], 8)
            self.assertEqual(counts[domain, "holdout"], 16)
        forbidden = {"expected_index", "expected_answer", "query", "support_ids", "answerable", "is_unknown"}
        for case in data["cases"]:
            self.assertFalse(forbidden & set(case))
            self.assertEqual(len(set(case["options"])), 4)
            self.assertEqual(case["options"].count("UNKNOWN"), 1)
        for split in ("development", "holdout"):
            chosen = [c for c in data["cases"] if c["split"] == split]
            self.assertEqual(Counter(labels["cases"][c["id"]]["expected_index"] for c in chosen),
                             {0: len(chosen)//4, 1: len(chosen)//4, 2: len(chosen)//4, 3: len(chosen)//4})
            for unknown in (False, True):
                group = [c for c in chosen if labels["cases"][c["id"]]["is_unknown"] == unknown]
                self.assertEqual(Counter(labels["cases"][c["id"]]["expected_index"] for c in group),
                                 {i: len(group)//4 for i in range(4)})
        for spec in data["memories"]:
            self.assertEqual(spec["state_text"], spec["raw_text"])
            self.assertEqual(spec["source"]["records"], spec["records"])
            questions = [c["question"] for c in data["cases"] if c["memory_id"] == spec["id"]]
            self.assertEqual(len(questions), len(set(questions)))

    def test_disjoint_ids_templates_and_longer_holdout_composition(self):
        data, labels = build_dataset()
        entities = {s: {r["key"] for m in data["memories"] if m["split"] == s for r in m["records"]}
                    for s in ("development", "holdout")}
        self.assertFalse(entities["development"] & entities["holdout"])
        texts = {s: {c["question"] for c in data["cases"] if c["split"] == s} for s in entities}
        self.assertFalse(texts["development"] & texts["holdout"])
        inventory_options = {s: {o for c in data["cases"] if c["split"] == s and c["domain"] == "inventory"
                                  for o in c["options"] if o != "UNKNOWN"} for s in entities}
        self.assertFalse(inventory_options["development"] & inventory_options["holdout"])
        for domain in ("graph", "bio"):
            max_support = {s: max(len(labels["cases"][c["id"]]["support_ids"]) for c in data["cases"]
                                  if c["split"] == s and c["domain"] == domain and labels["cases"][c["id"]]["answerable"])
                           for s in entities}
            self.assertGreater(max_support["holdout"], max_support["development"])

    def test_oracle_independent_of_record_order_and_detects_label_tampering(self):
        data, labels = build_dataset()
        for spec in data["memories"]:
            random.Random(17).shuffle(spec["records"])
        # Evidence ordering can follow physical ties; values/reasons must not.
        for case in data["cases"]:
            target = labels["cases"][case["id"]]
            spec = next(m for m in data["memories"] if m["id"] == case["memory_id"])
            got = answer(spec, target["query"])
            self.assertEqual((got.value, got.reason), (target["expected_answer"], target["reason"]))
        data, labels = build_dataset()
        first = next(iter(labels["cases"].values())); first["expected_index"] = (first["expected_index"] + 1) % 4
        with self.assertRaises(ValueError): audit_labels(data, labels)


class IndependentSemantics(unittest.TestCase):
    def test_graph_latest_conflict_cycle_and_counterfactual_history(self):
        m = memory("graph", [("link","a","b",1),("label","b","old",2),
                             ("link","a","c",3),("label","c","new",4)])
        self.assertEqual(answer(m, {"operation":"graph","key":"a"}).value, "new")
        self.assertEqual(answer(m, {"operation":"graph","key":"a","ignore_ids":["E2"]}).value, "old")
        m["records"].append({"id":"E4","kind":"link","key":"a","value":"b","order":3})
        self.assertEqual(answer(m, {"operation":"graph","key":"a"}).reason, "conflict")
        c = memory("graph",[("link","a","b",1),("link","b","a",1)])
        self.assertEqual(answer(c,{"operation":"graph","key":"a"}).reason,"cycle")

    def test_inventory_signed_sum_latest_and_cross_item_conflict(self):
        stock = lambda item,q: {"item":item,"quantity":q,"unit":"piece"}
        m = memory("inventory", [("stock","lot1",stock("x",10),1),("stock","lot2",stock("x",-3),2),
                                 ("stock","lot1",stock("x",20),3)])
        self.assertEqual(answer(m,{"operation":"inventory","key":"x"}).value,"17")
        self.assertEqual(answer(m,{"operation":"inventory","key":"x","ignore_ids":["E2"]}).value,"7")
        m["records"].append({"id":"E3","kind":"stock","key":"lot1","value":stock("y",1),"order":3})
        for item in ("x","y"):
            self.assertEqual(answer(m,{"operation":"inventory","key":item}).reason,"conflict")
        self.assertEqual(answer(m,{"operation":"inventory","key":"z"}).reason,"missing")

    def test_threshold_exact_units_strict_vs_inclusive_and_override(self):
        for op, expected in (("lt","N"),("le","Y"),("gt","N"),("ge","Y")):
            p = {"operator":op,"amount":1,"unit":"kg","true_label":"Y","false_label":"N"}
            m = memory("threshold",[("measurement","x",{"amount":1000000,"unit":"mg"},1),("policy","x",p,1)])
            self.assertEqual(answer(m,{"operation":"threshold","key":"x"}).value,expected)
        self.assertEqual(answer(m,{"operation":"threshold","key":"x","measurement_override":{"amount":999,"unit":"g"}}).value,"N")

    def test_access_exclusion_exception_tied_effects_and_empty_membership(self):
        rule = {"group":"staff","resource":"vault","effect":"ALLOW","priority":2,"excluded_group":"blocked"}
        m = memory("access",[("membership","u",["staff","blocked"],1),("access_rule","r",rule,1)])
        q={"operation":"access","user":"u","resource":"vault"}
        self.assertEqual(answer(m,q).value,"DENY")
        self.assertEqual(answer(m,{**q,"membership_override":["staff"]}).value,"ALLOW")
        m["records"].append({"id":"E2","kind":"exception","key":"e","order":1,
                              "value":{"user":"u","resource":"vault","effect":"DENY","priority":2}})
        self.assertEqual(answer(m,{**q,"membership_override":["staff"]}).value,"UNKNOWN")
        self.assertEqual(answer(m,{**q,"user":"absent"}).value,"UNKNOWN")

    def test_temporal_half_open_priority_ties_and_omission(self):
        interval=lambda s,e,l,p:{"entity":"x","start":s,"end":e,"label":l,"priority":p}
        m=memory("temporal",[("interval","i1",interval(0,10,"base",1),1),
                             ("interval","i2",interval(3,5,"peak",2),1)])
        self.assertEqual(answer(m,{"operation":"temporal","key":"x","time":3}).value,"peak")
        self.assertEqual(answer(m,{"operation":"temporal","key":"x","time":5}).value,"base")
        self.assertEqual(answer(m,{"operation":"temporal","key":"x","time":10}).value,"UNKNOWN")
        self.assertEqual(answer(m,{"operation":"temporal","key":"x","time":3,"ignore_ids":["E1"]}).value,"base")

    def test_bio_nearest_field_null_inheritance_and_cycle(self):
        m=memory("bio",[("parent","child","root",1),
                        ("attribute","root",{"color":"blue","habitat":"forest"},1),
                        ("attribute","child",{"color":None,"habitat":"lake"},1)])
        self.assertEqual(answer(m,{"operation":"bio","key":"child","field":"color"}).value,"blue")
        self.assertEqual(answer(m,{"operation":"bio","key":"child","field":"habitat"}).value,"lake")
        self.assertEqual(answer(m,{"operation":"bio","key":"child","field":"habitat","ignore_ids":["E2"]}).value,"forest")
        cyc=memory("bio",[("parent","x","y",1),("parent","y","x",1)])
        self.assertEqual(answer(cyc,{"operation":"bio","key":"x","field":"color"}).reason,"cycle")


if __name__ == "__main__":
    unittest.main()
