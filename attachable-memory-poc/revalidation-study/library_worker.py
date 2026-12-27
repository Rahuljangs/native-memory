"""Actual-library CPU worker. Trusted authored source only; observations exclude evaluator labels."""
from contextlib import contextmanager
from copy import deepcopy
import hashlib
import importlib
import importlib.metadata
import inspect
import json
import math
import os
from pathlib import Path
import platform
import socket
import sys
import time
import warnings
from unittest.mock import patch


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def normalize(value):
    if value is None or type(value) in (str, bool, int):
        return value
    if type(value) is float:
        return value if math.isfinite(value) else {"nonfinite_float": repr(value)}
    if isinstance(value, (tuple, list)):
        return [normalize(item) for item in value]
    if isinstance(value, dict):
        if not all(isinstance(key, str) for key in value):
            raise TypeError("Fixture output dictionaries must have string keys")
        return {key: normalize(item) for key, item in value.items()}
    raise TypeError("Fixture must explicitly convert library scalars/objects to JSON: " + type(value).__name__)


def describe(procedure, versions):
    started = time.perf_counter()
    records = {}
    for symbol in procedure["public_features"]["observed_api_symbols"]:
        parts = symbol.split(".")
        try:
            item = importlib.import_module(parts[0])
            for part in parts[1:]:
                item = getattr(item, part)
            try:
                signature = str(inspect.signature(item))
            except (TypeError, ValueError):
                signature = None
            records[symbol] = {"available": True, "signature": signature,
                               "type": type(item).__module__ + "." + type(item).__name__}
        except (ImportError, AttributeError) as error:
            records[symbol] = {"available": False, "signature": None, "error_type": type(error).__name__}
    return {"package_versions": versions, "signatures": records,
            "introspection_seconds": time.perf_counter() - started,
            "introspection_calls": 1}


def execute(procedure, variant, split, index, metadata):
    data = deepcopy(procedure["inputs"][split][index])
    events = []
    seen = set()
    library = procedure["library"]

    def profile(frame, event, arg):
        if event == "call":
            module = frame.f_globals.get("__name__", "")
            name = module + "." + frame.f_code.co_name
        elif event == "c_call":
            module = getattr(arg, "__module__", "") or ""
            name = module + "." + getattr(arg, "__qualname__", getattr(arg, "__name__", "unknown"))
        else:
            return
        if (module == "saved_procedure" or module.startswith((library, "pydantic_core"))) and name not in seen:
            seen.add(name)
            if len(events) < 256:
                events.append(name)

    scope = {"__name__": "saved_procedure"}
    result = None
    error = None
    started = time.perf_counter()
    with warnings.catch_warnings(record=True) as captured:
        warnings.simplefilter("always")
        try:
            # Source strings are frozen, locally authored fixtures, never task data.
            exec(compile(procedure[variant], "<authored-procedure>", "exec"), scope)
            sys.setprofile(profile)
            result = normalize(scope["solve"](data))
        except Exception as exception:
            error = {"type": type(exception).__name__, "message": str(exception)}
        finally:
            sys.setprofile(None)
    elapsed = time.perf_counter() - started
    oracle = {"__name__": "private_oracle"}
    oracle_result = None
    oracle_error = None
    try:
        exec(compile(procedure["oracle_source"], "<private-semantic-oracle>", "exec"), oracle)
        oracle_result = normalize(oracle["solve"](deepcopy(data)))
    except Exception as exception:
        oracle_error = {"type": type(exception).__name__, "message": str(exception)}
    observation = {"accepted": error is None, "result": result, "error": error,
                   "warnings": [{"type": record.category.__name__, "message": str(record.message)} for record in captured],
                   "callable_trace": events, "trace_truncated": len(seen) > 256,
                   "trace_scope": "Observed Python call/C-call profile events only; native ufunc operators can be invisible.",
                   **metadata}
    return {"procedure_id": procedure["id"], "library": library, "variant": variant,
            "split": split, "index": index, "input": data, "observation": observation,
            "evaluation": {"oracle": oracle_result, "oracle_error": oracle_error,
                           "correct": error is None and oracle_error is None and canonical(result) == canonical(oracle_result)},
            "seconds": elapsed}


def main():
    payload = json.load(sys.stdin)
    manifest_path = Path(payload["manifest"])
    manifest_bytes = manifest_path.read_bytes()
    if hashlib.sha256(manifest_bytes).hexdigest() != payload["manifest_sha256"]:
        raise RuntimeError("Manifest hash mismatch")
    manifest = json.loads(manifest_bytes)
    library, environment = payload["library"], payload["environment"]
    specification = manifest["environments"][library][environment]
    versions = {name: importlib.metadata.version(name) for name in specification["packages"]}
    if versions != specification["packages"]:
        raise RuntimeError("Installed packages do not match frozen environment")
    if platform.python_version() != specification["python"]:
        raise RuntimeError("Python differs from frozen environment")
    procedures = {p["id"]: p for p in manifest["procedures"]}
    attempts = []

    def blocked(_socket, address):
        attempts.append(str(address))
        raise RuntimeError("Network disabled for library workers")

    with patch.object(socket.socket, "connect", blocked), patch.object(socket.socket, "connect_ex", blocked):
        metadata = {}
        rows = []
        for request in payload["requests"]:
            procedure = procedures[request["procedure_id"]]
            if procedure["library"] != library:
                raise ValueError("A batch may contain only its declared library")
            if request.get("operation") == "describe":
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    description = describe(procedure, versions)
                rows.append({"procedure_id": procedure["id"], "library": library,
                             "observation": description})
                continue
            reused_description = procedure["id"] in metadata
            if environment == "old" and not reused_description:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore")
                    metadata[procedure["id"]] = describe(procedure, versions)
            variant = request.get("variant", "source")
            split = request["split"]
            index = request["index"]
            if variant not in {"source", "repair_source"} or split not in {"build", "probes", "downstream"}:
                raise ValueError("Unknown fixture selection")
            if type(index) is not int or index < 0 or index >= len(procedure["inputs"][split]):
                raise ValueError("Invalid fixture input index")
            visible_metadata = deepcopy(metadata[procedure["id"]]) if environment == "old" else {"package_versions": versions}
            if environment == "old":
                visible_metadata["introspection_reused"] = reused_description
                if reused_description:
                    visible_metadata["introspection_seconds"] = 0.0
                    visible_metadata["introspection_calls"] = 0
            row = execute(procedure, variant, split, index, visible_metadata)
            row["environment"] = environment
            rows.append(row)
    if attempts:
        raise RuntimeError("Worker attempted network access")
    response = {"rows": rows, "package_versions": versions, "python": platform.python_version(),
                "platform": sys.platform, "machine": platform.machine(),
                "manifest_sha256": payload["manifest_sha256"], "network_attempts": attempts,
                "model_calls": 0, "mlx_imported": any(name == "mlx" or name.startswith("mlx.") for name in sys.modules)}
    print(json.dumps(response, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
