"""Compile a synthetic access policy with the real compiler. No model required."""

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from decision_memory_compiler import compile_memory


def policy(records):
    return {
        "schema": "typed-record-memory-v1",
        "domain": "access",
        "id": "release-policy",
        "tenant_id": "example",
        "version": "v1",
        "rules": {},
        "records": records,
    }


def policy_examples():
    member = {
        "id": "team", "kind": "membership", "key": "Mira", "order": 1,
        "value": ["maintainers"],
    }
    rule = {
        "id": "policy", "kind": "access_rule", "key": "release", "order": 1,
        "value": {"group": "maintainers", "resource": "publish", "effect": "ALLOW",
                  "priority": 1, "excluded_group": None},
    }
    freeze = {
        "id": "freeze", "kind": "exception", "key": "pause", "order": 2,
        "value": {"user": "Mira", "resource": "publish", "effect": "DENY", "priority": 2},
    }
    waiver = {
        "id": "waiver", "kind": "exception", "key": "override", "order": 2,
        "value": {"user": "Mira", "resource": "publish", "effect": "ALLOW", "priority": 2},
    }

    # Each changed assumption needs its own derived view. No question is sent
    # to the compiler, and the earlier ledger is never mutated.
    return [
        ("Maintainer policy", [member, rule]),
        ("Higher-priority freeze", [member, rule, freeze]),
        ("Equal-priority waiver", [member, rule, freeze, waiver]),
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--show-ledger", action="store_true", help="Print the full model inputs.")
    args = parser.parse_args()
    scenarios = policy_examples()
    print("Can Mira publish a release?\n")
    for title, records in scenarios:
        result = compile_memory(policy(records), mode="materialized")
        fact, = result.trace
        outcome = fact["value"] if fact["status"] == "known" else "UNKNOWN"
        sources = ", ".join(fact["source_ids"])
        print(f"{title:24} {outcome:7}  sources: {sources}")
        if args.show_ledger:
            print(f"\n{result.state_text}\n")
    print("\nOpposing rules tied at the highest priority leave the decision unresolved.")


if __name__ == "__main__":
    main()
