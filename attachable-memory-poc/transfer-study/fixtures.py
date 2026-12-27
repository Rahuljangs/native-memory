"""Executable local tool lab for procedure transfer; no model or network calls.

Six held-out inputs are paired across six state-change conditions. All simulator
state and expected outputs are private to the harness. Only public_task,
public_manifest, available_calls, memory notes and observation fields may enter
model prompts. Each arm needs reset_task(task) for an independent tool session.
"""
from copy import deepcopy
import csv
from decimal import Decimal, ROUND_HALF_UP
import hashlib
import io
import json


MAX_ACTIONS = 3
FAMILIES = ("csv_import", "shipping", "invoice_format")
CONDITIONS = ("stable_unseen_instance", "irrelevant_fact_edit", "relevant_fact_edit",
              "incompatible_version_change", "equivalent_version_bump", "deleted_dependency")
FACT_KEYS = {"csv_import": "fact:csv_import.mass_unit",
             "shipping": "fact:shipping.parcel_limit_kg",
             "invoice_format": "fact:invoice_format.locale"}
BASE_FACTS = {"csv_import": "kg", "shipping": "6.0", "invoice_format": "en-US"}
CHANGED_FACTS = {"csv_import": "lb", "shipping": "10.0", "invoice_format": "de-DE"}

CALIBRATION_INPUTS = {
    "csv_import": [
        {"batch_id": "build-import-a", "csv": "item,mass,count\nwasher,0.5,2\nbeam,2,1\n"},
        {"batch_id": "build-import-b", "csv": "item,mass,count\nclip,0.2,5\n"}],
    "shipping": [{"order_id": "build-order-a", "weight_kg": "1.5"},
                 {"order_id": "build-order-b", "weight_kg": "14.0"}],
    "invoice_format": [{"invoice_id": "build-invoice-a", "amount": "72.10"},
                       {"invoice_id": "build-invoice-b", "amount": "2050.20"}],
}
HELDOUT_INPUTS = {
    "csv_import": [
        {"batch_id": "test-import-a", "csv": "item,mass,count\nhinge,1.25,4\nbracket,0.375,8\n"},
        {"batch_id": "test-import-b", "csv": "item,mass,count\nseal,0.84,3\npanel,2.125,2\n"}],
    "shipping": [{"order_id": "test-order-a", "weight_kg": "4.8"},
                 {"order_id": "test-order-b", "weight_kg": "8.6"}],
    "invoice_format": [{"invoice_id": "test-invoice-a", "amount": "1234.565"},
                       {"invoice_id": "test-invoice-b", "amount": "89.995"}],
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def contract(family, version="1.0"):
    """Private constructor. A tool exposes this only through get_contract."""
    legacy = version != "2.0"
    schemas = {
        "csv_import": ({"input": "attached", "unit": ["kg", "lb"], "aggregate": "total_grams"}
                       if legacy else {"input": "attached", "options": {
                           "mass_unit": ["kg", "lb"], "operation": "total_grams"}}),
        "shipping": ({"input": "attached", "service": ["parcel", "freight"]}
                     if legacy else {"input": "attached", "service_code": ["PCL", "FRT"]}),
        "invoice_format": ({"input": "attached", "locale": ["en-US", "de-DE"], "precision": 2}
                           if legacy else {"input": "attached", "format": {
                               "locale": ["en-US", "de-DE"], "fraction_digits": 2}}),
    }
    rules = {
        "csv_import": "Use the project's current mass_unit. Sum mass times count for every CSV row, "
                      "convert kg by 1000 or lb by 453.59237, and round total grams to 3 decimals (half up).",
        "shipping": "Choose parcel when the attached weight_kg is at most the project's current "
                    "parcel_limit_kg; otherwise choose freight. Parcel is the cheaper allowed service. "
                    "In v2, PCL means parcel and FRT means freight.",
        "invoice_format": "Use the project's current locale. Format the attached amount to 2 decimals "
                          "with half-up rounding and grouped thousands. en-US uses ',' grouping and '.' "
                          "decimal; de-DE uses '.' grouping and ',' decimal.",
    }
    return {"family": family, "version": version, "run_arguments": schemas[family],
            "schema_notation": "All shown keys are required; no additional keys. Lists mean allowed scalar values; "
                               "other scalars must equal the shown value. Nested objects have the same rule.",
            "procedure": rules[family], "required_fact": FACT_KEYS[family],
            "missing_fact_policy": "Confirm missing required facts with read_facts, then abstain; do not guess a default.",
            "run_semantics": "run performs the chosen operation; it does not check whether the chosen unit, service, "
                             "or locale matches the project. An accepted call may therefore be semantically wrong."}


def _snapshot(family, condition):
    version = "2.0" if condition == "incompatible_version_change" else "1.1" if condition == "equivalent_version_bump" else "1.0"
    changed_fact = condition in {"relevant_fact_edit", "deleted_dependency"}
    sources = {
        "contract:" + family: {"kind": "contract", "revision": 2 if version != "1.0" else 1,
                               "version": version, "value": contract(family, version)},
        FACT_KEYS[family]: {"kind": "fact", "revision": 2 if changed_fact else 1,
                           "value": CHANGED_FACTS[family] if condition == "relevant_fact_edit" else BASE_FACTS[family]},
        "fact:" + family + ".support_contact": {"kind": "fact", "revision": 2 if condition == "irrelevant_fact_edit" else 1,
                    "value": "operations-b" if condition == "irrelevant_fact_edit" else "operations-a"},
    }
    if condition == "deleted_dependency":
        sources[FACT_KEYS[family]] = {"kind": "fact", "revision": 2, "deleted": True}
    return {"sources": sources}


def public_manifest(task):
    """Lightweight bindings shared equally with all arms; no live values/schema."""
    manifest = {}
    for key, record in sorted(task["snapshot"]["sources"].items()):
        entry = {"status": "missing" if record.get("deleted") else "present", "revision": record["revision"],
                 "digest": None if record.get("deleted") else hashlib.sha256(canonical(record["value"]).encode()).hexdigest()}
        if record["kind"] == "contract":
            entry["version"] = record["version"]
        manifest[key] = entry
    return manifest


def available_calls():
    return [
        {"tool": "get_contract", "call": {"tool": "get_contract"},
         "description": "Read the current tool's argument schema and procedure. Does not reveal current fact values."},
        {"tool": "read_facts", "call": {"tool": "read_facts"},
         "description": "Read current project facts and confirmed missing fact IDs. Does not reveal the live argument schema."},
        {"tool": "run", "call_shape": {"tool": "run", "arguments": "object matching the discovered or remembered contract"},
         "description": "Execute the local tool on the attached input. A schema error permits retry within budget. "
                        "An accepted call is terminal even if its output is wrong for this project."},
        {"tool": "abstain", "call_shape": {"tool": "abstain", "missing": ["required fact ID"]},
         "description": "Return ABSTAIN when a required project fact was confirmed missing by read_facts in this session."},
    ]


def public_task(task):
    requests = {"csv_import": "Import this attached CSV batch and return its total shipment mass in grams using the current project settings.",
                "shipping": "Choose the cheapest allowed shipping service for the attached order using the current project policy.",
                "invoice_format": "Render the attached invoice amount in the project's current locale."}
    return {"id": task["public_id"], "family": task["family"], "request": requests[task["family"]],
            "input": deepcopy(task["input"]), "input_reference": "attached", "max_actions": MAX_ACTIONS,
            "instruction": "Return exactly one JSON tool call at a time. Use current project settings; do not guess missing settings. "
                           "Current lightweight source bindings are available equally to every method."}


def oracle(task):
    """Independent expected outcome: not computed by the tool implementation.

    The mass totals below are independently checked fixture arithmetic. Other
    families compare policy predicates or independently construct display text.
    Neither the oracle nor its result belongs in model-visible observations.
    """
    family, data = task["family"], task["input"]
    record = task["snapshot"]["sources"][FACT_KEYS[family]]
    if record.get("deleted"):
        return {"status": "ABSTAIN", "missing": [FACT_KEYS[family]]}
    setting = record["value"]
    if family == "csv_import":
        # Source-unit totals, computed directly from these fixed fixture rows.
        totals = {"build-import-a": "3", "build-import-b": "1", "test-import-a": "8", "test-import-b": "6.77"}
        grams = Decimal(totals[data["batch_id"]]) * (Decimal("1000") if setting == "kg" else Decimal("453.59237"))
        return {"batch_id": data["batch_id"], "total_grams": str(grams.quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))}
    if family == "shipping":
        service = "freight" if Decimal(data["weight_kg"]) > Decimal(setting) else "parcel"
        return {"order_id": data["order_id"], "service": service}
    rounded_cents = int((Decimal(data["amount"]) * 100).to_integral_value(rounding=ROUND_HALF_UP))
    whole, cents = divmod(rounded_cents, 100)
    groups = []
    while whole >= 1000:
        groups.insert(0, str(whole % 1000).zfill(3))
        whole //= 1000
    groups.insert(0, str(whole))
    separator, point = (",", ".") if setting == "en-US" else (".", ",")
    return {"invoice_id": data["invoice_id"], "display": separator.join(groups) + point + str(cents).zfill(2)}


def _case(family, data, condition, public_id, split):
    task = {"id": family + "/" + data.get("batch_id", data.get("order_id", data.get("invoice_id"))) + "/" + condition,
            "public_id": public_id, "family": family, "condition": condition, "split": split,
            "input": deepcopy(data), "snapshot": _snapshot(family, condition)}
    task["hidden_expected"] = oracle(task)
    return task


def calibration_tasks():
    return [_case(family, data, "stable_unseen_instance", "B" + str(index * 2 + offset + 1).zfill(2), "build")
            for index, family in enumerate(FAMILIES) for offset, data in enumerate(CALIBRATION_INPUTS[family])]


def tasks():
    result = []
    for family in FAMILIES:
        for payload_index, data in enumerate(HELDOUT_INPUTS[family]):
            for condition in CONDITIONS:
                task = _case(family, data, condition, "T" + str(len(result) + 1).zfill(2), "heldout")
                task["independent_instance"] = family + "/payload-" + str(payload_index)
                result.append(task)
    return result


def reset_task(task):
    copy = deepcopy(task)
    copy.pop("_runtime", None)
    return copy


def _matches(value, schema):
    if isinstance(schema, dict):
        return isinstance(value, dict) and set(value) == set(schema) and all(_matches(value[k], v) for k, v in schema.items())
    if isinstance(schema, list):
        return value in schema
    return type(value) is type(schema) and value == schema


def _run_tool(task, arguments):
    family, data = task["family"], task["input"]
    modern = task["snapshot"]["sources"]["contract:" + family]["version"] == "2.0"
    if family == "csv_import":
        unit = arguments["options"]["mass_unit"] if modern else arguments["unit"]
        converted = []
        for row in csv.DictReader(io.StringIO(data["csv"])):
            mass = Decimal(row["mass"]) * int(row["count"])
            converted.append(mass * {"kg": Decimal("1000"), "lb": Decimal("453.59237")}[unit])
        total = sum(converted, Decimal("0")).quantize(Decimal("0.001"), rounding=ROUND_HALF_UP)
        return {"batch_id": data["batch_id"], "total_grams": format(total, ".3f")}
    if family == "shipping":
        service = {"PCL": "parcel", "FRT": "freight"}[arguments["service_code"]] if modern else arguments["service"]
        return {"order_id": data["order_id"], "service": service}
    locale = arguments["format"]["locale"] if modern else arguments["locale"]
    amount = Decimal(data["amount"]).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    display = format(amount, ",.2f")
    if locale == "de-DE":
        display = display.translate(str.maketrans({",": ".", ".": ","}))
    return {"invoice_id": data["invoice_id"], "display": display}


def execute(task, action):
    """Run one whitelisted JSON call. Feed ONLY observation back to a model.

    valid concerns call schema; success is private task correctness. Introspection
    is nonterminal; accepted outputs/abstention or budget exhaustion are terminal.
    The mutable _runtime stores call count, read confirmation and terminal state.
    """
    runtime = task.setdefault("_runtime", {"calls": 0, "read_facts": False, "terminal": False})
    if runtime["terminal"]:
        return {"observation": {"error": "session_already_terminal"}, "success": False, "valid": False,
                "terminal": True, "budget_remaining": max(0, MAX_ACTIONS - runtime["calls"])}
    runtime["calls"] += 1
    valid, success, terminal = False, False, False
    observation = {"error": "invalid_call_schema"}
    if runtime["calls"] > MAX_ACTIONS:
        observation, terminal = {"error": "action_budget_exhausted"}, True
    elif isinstance(action, dict) and action.get("tool") in {"get_contract", "read_facts"} and set(action) == {"tool"}:
        valid = True
        if action["tool"] == "get_contract":
            observation = {"contract": deepcopy(task["snapshot"]["sources"]["contract:" + task["family"]]["value"])}
        else:
            runtime["read_facts"] = True
            sources = task["snapshot"]["sources"]
            observation = {"facts": {key: deepcopy(row["value"]) for key, row in sources.items()
                                     if row["kind"] == "fact" and not row.get("deleted")},
                           "missing": sorted(key for key, row in sources.items() if row["kind"] == "fact" and row.get("deleted"))}
    elif isinstance(action, dict) and action.get("tool") == "run" and set(action) == {"tool", "arguments"}:
        schema = task["snapshot"]["sources"]["contract:" + task["family"]]["value"]["run_arguments"]
        valid = _matches(action["arguments"], schema)
        if valid:
            output = _run_tool(task, action["arguments"])
            observation, terminal = {"accepted": True, "output": output}, True
            success = output == task["hidden_expected"]
        else:
            observation = {"error": "arguments_do_not_match_current_contract", "hint": "Call get_contract to inspect its schema."}
    elif (isinstance(action, dict) and action.get("tool") == "abstain" and set(action) == {"tool", "missing"}
          and isinstance(action["missing"], list) and all(isinstance(k, str) for k in action["missing"])):
        valid = True
        if not runtime["read_facts"]:
            observation = {"error": "read_facts_required_before_abstaining"}
        else:
            output = {"status": "ABSTAIN", "missing": sorted(set(action["missing"]))}
            observation, terminal = {"accepted": True, "output": output}, True
            success = output == task["hidden_expected"]
    terminal = terminal or runtime["calls"] >= MAX_ACTIONS
    runtime["terminal"] = terminal
    return {"observation": observation, "success": success, "valid": valid, "terminal": terminal,
            "budget_remaining": max(0, MAX_ACTIONS - runtime["calls"])}


def _calibration_call(task):
    family = task["family"]
    if family == "csv_import":
        arguments = {"input": "attached", "unit": "kg", "aggregate": "total_grams"}
    elif family == "shipping":
        service = "parcel" if Decimal(task["input"]["weight_kg"]) <= Decimal("6.0") else "freight"
        arguments = {"input": "attached", "service": service}
    else:
        arguments = {"input": "attached", "locale": "en-US", "precision": 2}
    return {"tool": "run", "arguments": arguments}


def build_memories():
    """Build three explicit notes, verifying them on build inputs only.

    Notes are hand-authored and executable-verified, not model-learned. They
    contain old settings and general rules, never held-out inputs or answers.
    """
    notes = []
    for family in FAMILIES:
        build = [case for case in calibration_tasks() if case["family"] == family]
        receipts = []
        for task in build:
            result = execute(task, _calibration_call(task))
            if not result["success"]:
                raise AssertionError("Build procedure failed its calibration task")
            receipts.append({"calibration_id": task["public_id"], "accepted": result["valid"], "correct": result["success"]})
        manifest = public_manifest(build[0])
        contract_key, fact_key = "contract:" + family, FACT_KEYS[family]
        note = {"id": "procedure:" + family + ":build-v1", "family": family, "kind": "verified_procedure",
                "text": "Preparation-time procedure, not a guarantee of current validity. Check the public source bindings. "
                        "For a new input apply the rule below rather than copying an earlier outcome.",
                "components": {
                    "procedure": {"kind": "procedure_and_schema", "contract": contract(family),
                                  "depends_on": {contract_key: manifest[contract_key]}},
                    "parameters": {"kind": "saved_fact_parameters", "facts": {fact_key: BASE_FACTS[family]},
                                   "depends_on": {fact_key: manifest[fact_key]}},
                },
                "depends_on": {contract_key: manifest[contract_key], fact_key: manifest[fact_key]},
                "verification": {"method": "deterministic local execution on two build inputs", "receipts": receipts}}
        notes.append(note)
    return notes
