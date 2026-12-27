"""Public-information-only JSON Schema interface for the frozen finite tool lab.

This is a new interface intervention, not a correction to old study receipts.
The finite legal-call set is derived from visible schemas, never live task state.
"""
from __future__ import annotations

from copy import deepcopy
import hashlib
from itertools import permutations, product
import json
import math

SCHEMA_URI = "https://json-schema.org/draft/2020-12/schema"
COMPONENTS = ("procedure", "parameters")
PUBLIC_TASK_KEYS = {"id", "family", "request", "input", "input_reference", "max_actions", "instruction"}
DESCRIPTIONS = {
    "get_contract": "Read the current tool contract and its JSON Schema. Does not reveal project fact values.",
    "read_facts": "Read current project facts and confirmed missing fact IDs.",
    "run": "Execute on the attached input. Choose scalar enum values; accepted execution may be semantically wrong.",
    "abstain": "After read_facts confirms a required setting is missing, return its source ID(s). Do not guess defaults.",
}


class InvalidCall(ValueError):
    """A call does not conform to the currently exposed interface."""


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def fingerprint(value):
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def object_schema(properties):
    return {"type": "object", "properties": properties, "required": list(properties),
            "additionalProperties": False}


def _scalar_type(value):
    if value is None:
        return "null"
    if type(value) is bool:
        return "boolean"
    if type(value) is int:
        return "integer"
    if type(value) is float:
        return "number"
    if isinstance(value, str):
        return "string"
    raise ValueError("Only finite JSON scalar enum/constant values are supported")


def notation_schema(value):
    """Translate the old fixture's finite notation; never infer semantic choices."""
    if isinstance(value, dict):
        return object_schema({key: notation_schema(item) for key, item in value.items()})
    if isinstance(value, list):
        if not value or len({canonical(item) for item in value}) != len(value):
            raise ValueError("Enum must be nonempty and unique")
        types = {_scalar_type(item) for item in value}
        return {"type": next(iter(types)) if len(types) == 1 else sorted(types), "enum": deepcopy(value)}
    return {"type": _scalar_type(value), "const": deepcopy(value)}


def finite_values(schema):
    """Enumerate the supported finite JSON Schema subset without task knowledge."""
    if "const" in schema:
        return [deepcopy(schema["const"])]
    if "enum" in schema:
        return deepcopy(schema["enum"])
    if schema.get("type") == "object":
        if schema.get("additionalProperties") is not False:
            raise ValueError("Unbounded object schema is unsupported")
        properties = schema["properties"]
        if set(schema["required"]) != set(properties):
            raise ValueError("Optional fields are unsupported in this finite interface")
        keys = list(properties)
        return [dict(zip(keys, values)) for values in product(*(finite_values(properties[k]) for k in keys))]
    if schema.get("type") == "array":
        items = schema["items"]["enum"]
        if not schema.get("uniqueItems") or schema.get("minItems") != 1:
            raise ValueError("Only nonempty unique public-ID subsets are supported")
        return [list(values) for size in range(1, len(items) + 1) for values in permutations(items, size)]
    raise ValueError("Unsupported or unbounded schema")


def standard_contract(contract):
    result = deepcopy(contract)
    result["arguments_schema"] = notation_schema(result.pop("run_arguments"))
    result.pop("schema_notation", None)
    return result


def _equal_json(left, right):
    if type(left) in (int, float) and type(right) in (int, float):
        return left == right
    return canonical(left) == canonical(right)


def schema_matches(value, schema):
    """Validate the standard JSON Schema subset this module actually produces."""
    if "oneOf" in schema:
        return sum(schema_matches(value, branch) for branch in schema["oneOf"]) == 1
    kind = schema.get("type")
    if isinstance(kind, list):
        return any(schema_matches(value, {**schema, "type": item}) for item in kind)
    if kind == "object":
        if not isinstance(value, dict):
            return False
        props = schema["properties"]
        return (set(schema["required"]) <= set(value) and
                (schema.get("additionalProperties", True) or set(value) <= set(props)) and
                all(schema_matches(item, props[key]) for key, item in value.items()))
    if kind == "array":
        if not isinstance(value, list) or not schema.get("minItems", 0) <= len(value) <= schema.get("maxItems", len(value)):
            return False
        if schema.get("uniqueItems") and any(_equal_json(a, b) for i, a in enumerate(value) for b in value[i + 1:]):
            return False
        return all(schema_matches(item, schema["items"]) for item in value)
    types_match = {
        "null": value is None, "boolean": type(value) is bool, "string": isinstance(value, str),
        "number": type(value) is int or (type(value) is float and math.isfinite(value)),
        "integer": type(value) is int or (type(value) is float and math.isfinite(value) and value.is_integer()),
    }
    if not types_match.get(kind, False):
        return False
    return (("const" not in schema or _equal_json(value, schema["const"])) and
            ("enum" not in schema or any(_equal_json(value, item) for item in schema["enum"])))


def _canonical_types(value, schema):
    # JSON Schema considers 2.0 an integer. Canonicalizing that valid numeric
    # representation avoids the frozen Python simulator's stricter type identity.
    # Missing fields, invalid enums and wrong choices are never repaired.
    if schema.get("type") == "object":
        return {key: _canonical_types(item, schema["properties"][key]) for key, item in value.items()}
    if schema.get("type") == "integer":
        return int(value)
    return deepcopy(value)


def parse_call(text):
    """Whole JSON object, optional single code fence; no substring or field repair."""
    value = text.strip()
    lines = value.split("\n")
    fence = chr(96) * 3
    if len(lines) >= 3 and lines[0] in (fence, fence + "json") and lines[-1] == fence:
        value = "\n".join(lines[1:-1])
    try:
        result = json.loads(value)
    except (ValueError, TypeError):
        return {"tool": "__invalid_json__", "arguments": {}}
    return result if isinstance(result, dict) else {"tool": "__invalid_json_type__", "arguments": {}}


class ToolInterface:
    """State constructed only from public task/manifest, selected note and observations."""

    def __init__(self, task, manifest, memory):
        if set(task) != PUBLIC_TASK_KEYS:
            raise ValueError("Expected public_task only; private or missing task fields")
        for binding in manifest.values():
            if not isinstance(binding, dict) or not set(binding) <= {"status", "revision", "digest", "version"}:
                raise ValueError("Manifest must contain public source bindings, not values")
        self.task, self.manifest = deepcopy(task), deepcopy(manifest)
        self.memory = deepcopy(memory)
        self.fact_ids = sorted(key for key in manifest if key.startswith("fact:"))
        if not self.fact_ids or len(self.fact_ids) > 4:
            raise ValueError("Finite fixture requires 1..4 public fact IDs")
        self.contract = None
        self.contract_origin = "unknown"
        components = (memory or {}).get("components", {})
        if "procedure" in components:
            self._accept_contract(components["procedure"]["contract"], "memory")

    def _accept_contract(self, contract, origin):
        if contract.get("family") != self.task["family"]:
            raise ValueError("Observed/memorized contract family differs from public task")
        standard_contract(contract)  # Validate finite schema before accepting.
        self.contract = deepcopy(contract)
        self.contract_origin = origin

    def memory_view(self):
        original = (self.memory or {}).get("components", {})
        components = {}
        for name in COMPONENTS:
            value = deepcopy(original.get(name))
            if name == "procedure" and value is not None:
                value["contract"] = standard_contract(value["contract"])
            components[name] = {"status": "available" if value is not None else "missing", "value": value}
        header = {key: deepcopy(self.memory[key]) for key in ("id", "family", "text") if self.memory and key in self.memory}
        return {**header, "components": components}

    def argument_schemas(self):
        schemas = {"get_contract": object_schema({}), "read_facts": object_schema({}),
                   "abstain": object_schema({"missing": {"type": "array",
                       "items": {"type": "string", "enum": self.fact_ids},
                       "minItems": 1, "maxItems": len(self.fact_ids), "uniqueItems": True}})}
        if self.contract is not None:
            schemas["run"] = notation_schema(self.contract["run_arguments"])
        return schemas

    def action_schema(self):
        return {"$schema": SCHEMA_URI, "oneOf": [
            object_schema({"tool": {"type": "string", "const": name}, "arguments": schema})
            for name, schema in self.argument_schemas().items()]}

    def allowed_calls(self):
        calls = [{"tool": name, "arguments": arguments} for name, schema in self.argument_schemas().items()
                 for arguments in finite_values(schema)]
        return sorted(calls, key=canonical)

    def prompt_payload(self):
        known = None
        if self.contract is not None:
            known = standard_contract(self.contract)
            known.pop("arguments_schema")  # Current exposed shape is in tool_call_schema.
        return {"task": deepcopy(self.task), "source_manifest": deepcopy(self.manifest),
                "saved_memory": self.memory_view(), "known_contract": known,
                "known_contract_origin": self.contract_origin,
                "tool_call_schema": self.action_schema(),
                "tool_descriptions": {name: DESCRIPTIONS[name] for name in self.argument_schemas()},
                "action_availability": "run is available only when a schema was remembered or observed; "
                                       "inspection calls may be repeated; abstention is not selected for you."}

    def observe(self, observation):
        if not isinstance(observation, dict) or any(key in observation for key in ("success", "hidden_expected", "snapshot")):
            raise ValueError("Pass tool observation only, never evaluator fields")
        result = deepcopy(observation)
        if "contract" in observation:
            self._accept_contract(observation["contract"], "observed")
            result["contract"] = standard_contract(observation["contract"])
        return result

    def to_legacy_action(self, call):
        try:
            canonical(call)  # Reject nonfinite or non-JSON values.
            valid = schema_matches(call, self.action_schema())
        except (ValueError, TypeError):
            raise InvalidCall("Call is not finite JSON") from None
        if not valid:
            raise InvalidCall("Call violates the currently exposed JSON Schema")
        tool, arguments = call["tool"], call["arguments"]
        arguments = _canonical_types(arguments, self.argument_schemas()[tool])
        if tool in ("get_contract", "read_facts"):
            return {"tool": tool}
        if tool == "abstain":
            return {"tool": tool, "missing": deepcopy(arguments["missing"])}
        return {"tool": tool, "arguments": deepcopy(arguments)}
