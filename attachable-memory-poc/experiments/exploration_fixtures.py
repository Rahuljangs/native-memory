"""Synthetic fixtures fixed before model inference; no benchmark training set.

Gold answers come from these small explicit policies, not another LLM.
The six policy worlds and repeated questions are correlated, not independent
samples from a real-world task distribution.
"""
import random


def policy_answer(kind, state):
    if state is None:
        return "UNKNOWN"
    if kind == "routing":
        return "AIR" if state["urgent"] else "ROAD"
    if kind == "budget":
        return "PREMIUM" if state["credits"] >= state["threshold"] else "BASIC"
    return "ALLOW" if state["badge"] == "active" and state["trained"] else "HOLD"


def decision_worlds():
    rng = random.Random(20261227)
    worlds = []
    rules = {
        "routing": "If urgent is true, choose AIR; otherwise choose ROAD.",
        "budget": "If credits is at least threshold, choose PREMIUM; otherwise choose BASIC.",
        "access": "Choose ALLOW only if badge is active AND trained is true; otherwise choose HOLD.",
    }
    for kind in rules:
        for variant in range(2):
            if kind == "routing":
                state = {"urgent": bool(variant)}
                changed = {"urgent": not state["urgent"]}
            elif kind == "budget":
                threshold = rng.randint(8, 20)
                state = {"credits": threshold + (3 if variant else -3), "threshold": threshold}
                changed = {**state, "credits": threshold + (-3 if variant else 3)}
            else:
                state = {"badge": "active", "trained": bool(variant)}
                changed = {**state, "trained": not state["trained"]}
            worlds.append({"id": f"{kind}-{variant}", "kind": kind, "rule": rules[kind],
                           "state": state, "changed": changed,
                           "old_advice": policy_answer(kind, state)})
    return worlds


def document_fixture():
    """Forty small documents; retrieval is not supplied the supporting IDs.

    Indirect questions require retrieving a second document via a bridge entity.
    A single lexical search is deliberately allowed to fail on that task.
    """
    names = ["Alder", "Birch", "Cedar", "Dahlia", "Elm", "Fir", "Ginkgo", "Hazel",
             "Iris", "Juniper", "Kapok", "Larch"]
    cities = ["Porto", "Kyoto", "Lima", "Accra", "Oslo", "Perth", "Dakar", "Turin",
              "Salem", "Quito", "Brno", "Riga"]
    colors = ["amber", "cobalt", "violet", "ivory", "coral", "teal", "silver", "indigo",
              "ochre", "olive", "maroon", "sienna"]
    docs, questions = {}, []
    for i, (name, city, color) in enumerate(zip(names, cities, colors)):
        relay = f"R{700+i}"
        key, relay_key = f"project-{name.lower()}", f"relay-{relay.lower()}"
        docs[key] = {"project": name, "launch_word": color, "relay": relay, "links": [relay_key],
                     "note": f"The {name} workspace owns this launch record. Its city is recorded separately in the relay directory."}
        docs[relay_key] = {"relay": relay, "city": city,
                           "note": "This directory record specifies the city for this relay. It does not assign any project's launch word."}
        questions.append({"id": f"direct-{i}", "kind": "direct",
                          "query": f"What is the launch_word for project {name}?",
                          "expected": color, "support": [key]})
        if i < 6:
            questions.append({"id": f"bridge-{i}", "kind": "bridge",
                              "query": f"Which city is the relay used by project {name} in?",
                              "expected": city, "support": [key, relay_key]})
    for i in range(16):
        docs[f"archive-{i:02}"] = {"project": f"Archive{i}", "status": "retired",
                                  "note": "Legacy workspace. Historical launch schedules and relay assignments are not part of the active directory."}
    for i, name in enumerate(names[:6]):
        questions.append({"id": f"absent-{i}", "kind": "absent",
                          "query": f"What is the annual budget for project {name}?",
                          "expected": "UNKNOWN", "support": []})
    return {"documents": docs, "questions": questions}
