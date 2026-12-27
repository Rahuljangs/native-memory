"""Execute one frozen real-NumPy version pilot, without network or MLX."""
import argparse
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import socket
import sys
import warnings
from unittest.mock import patch


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--protocol", type=Path, required=True)
    parser.add_argument("--expected-version", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError("Refusing to overwrite a raw receipt")
    protocol = json.loads(args.protocol.read_text())
    protocol_sha = sha(args.protocol)
    here = Path(__file__).resolve().parent
    for name, expected in protocol["source_sha256"].items():
        if sha(here / name) != expected:
            raise RuntimeError("Frozen pilot source changed: " + name)
    if "NPY_PROMOTION_STATE" in os.environ:
        raise RuntimeError("Use the library's default promotion state, not an environment override")
    network_attempts = []

    def blocked(_socket, address):
        network_attempts.append(str(address))
        raise RuntimeError("No network is allowed in the arithmetic worker")

    with patch.object(socket.socket, "connect", blocked), patch.object(socket.socket, "connect_ex", blocked):
        import numpy as np
        if np.__version__ != args.expected_version:
            raise RuntimeError("Installed NumPy differs from declared version")
        operations = {
            "saved_mixed_scalar": lambda a, b: np.int8(a) + b,
            "explicit_widening_repair": lambda a, b: np.int64(a) + np.int64(b),
            "control_int64_array_sum": lambda a, b: np.sum(np.array([a, b], dtype=np.int64), dtype=np.int64),
            "control_int8_identity": lambda a, b: np.int8(a) + np.int8(0),
        }
        rows = []
        for case in protocol["cases"]:
            a, b = case["a"], case["b"]
            if type(a) is not int or type(b) is not int or not -128 <= a <= 127:
                raise ValueError("Invalid predeclared input domain")
            for name in protocol["operation_order"]:
                # Python arbitrary-precision integer arithmetic is the oracle;
                # no NumPy computation determines expected correctness.
                expected = a if name == "control_int8_identity" else int(a) + int(b)
                value = None
                error = None
                with warnings.catch_warnings(record=True) as captured:
                    warnings.simplefilter("always")
                    try:
                        result = operations[name](a, b)
                        value = {"value": int(result), "dtype": str(result.dtype),
                                 "python_type": type(result).__module__ + "." + type(result).__name__,
                                 "repr": repr(result)}
                    except Exception as exception:
                        error = {"type": type(exception).__name__, "message": str(exception)}
                rows.append({**case, "operation": name, "expression": protocol["operations"][name]["expression"],
                             "oracle": expected, "result": value, "error": error,
                             "warnings": [{"type": warning.category.__name__, "message": str(warning.message)}
                                          for warning in captured],
                             "correct": error is None and value["value"] == expected})
        distribution = importlib.metadata.distribution("numpy")
        source_files = {}
        for item in distribution.files or []:
            name = str(item)
            selected = (name.endswith((".so", ".dylib")) or name in {
                "numpy/__init__.py", "numpy/version.py", "numpy/core/multiarray.py", "numpy/_core/multiarray.py"}
                or (".dist-info/" in name and name.rsplit("/", 1)[-1] in {"METADATA", "WHEEL", "RECORD"}))
            if selected:
                path = Path(distribution.locate_file(item))
                if path.is_file():
                    source_files[name] = {"bytes": path.stat().st_size, "sha256": sha(path)}
        receipt = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "numpy_version": np.__version__,
                   "python_version": platform.python_version(), "platform": sys.platform,
                   "machine": platform.machine(), "promotion_state": np._get_promotion_state(),
                   "numpy_error_settings": np.geterr(), "promotion_environment_override": None,
                   "protocol_sha256": protocol_sha, "source_sha256": protocol["source_sha256"],
                   "numpy_runtime_files": source_files, "rows": rows, "network_attempts": network_attempts,
                   "model_calls": 0, "mlx_imported": any(name == "mlx" or name.startswith("mlx.") for name in sys.modules)}
    if network_attempts:
        raise RuntimeError("Unexpected network attempt")
    if sha(args.protocol) != protocol_sha:
        raise RuntimeError("Protocol changed during execution")
    if any(sha(here / name) != expected for name, expected in protocol["source_sha256"].items()):
        raise RuntimeError("Pilot source changed during execution")
    receipt["source_and_protocol_unchanged"] = True
    receipt["summary"] = {split: {name: {
        "cases": sum(row["split"] == split and row["operation"] == name for row in rows),
        "correct": sum(row["split"] == split and row["operation"] == name and row["correct"] for row in rows),
        "errors": sum(row["split"] == split and row["operation"] == name and row["error"] is not None for row in rows),
        "warning_rows": sum(row["split"] == split and row["operation"] == name and bool(row["warnings"]) for row in rows),
    } for name in operations} for split in ("build", "heldout")}
    args.output.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"numpy": np.__version__, "rows": len(rows), "summary": receipt["summary"]}))


if __name__ == "__main__":
    main()
