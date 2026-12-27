"""CPU orchestration and public projection for a frozen real-library fixture lab."""
import argparse
import ast
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys


ROOT = Path(__file__).resolve().parent
MANIFEST = ROOT / "library_manifest.json"
ENVIRONMENTS = {
    "numpy": {"old": {"python": "3.12.14", "packages": {"numpy": "1.26.4"}},
              "target": {"python": "3.12.14", "packages": {"numpy": "2.0.2"}}},
    "pandas": {"old": {"python": "3.11.14", "packages": {"pandas": "1.5.3", "numpy": "1.26.4"}},
               "target": {"python": "3.11.14", "packages": {"pandas": "2.0.3", "numpy": "1.26.4"}}},
    "pydantic": {"old": {"python": "3.11.14", "packages": {"pydantic": "1.10.21"}},
                 "target": {"python": "3.11.14", "packages": {"pydantic": "2.10.6"}}},
}


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_manifest(path=None):
    return json.loads(Path(path or MANIFEST).read_text())


def public_procedure(procedure, include_downstream=False):
    """Selector inputs only: never gold, author change labels, or repair source."""
    fields = ("id", "library", "objective", "source", "public_features")
    result = {key: deepcopy(procedure[key]) for key in fields}
    result["inputs"] = {split: deepcopy(values) for split, values in procedure["inputs"].items()
                        if include_downstream or split != "downstream"}
    return result


def validate_manifest(manifest):
    procedures = manifest["procedures"]
    assert len(procedures) == 30 and len({p["id"] for p in procedures}) == 30
    for library in ENVIRONMENTS:
        assert sum(p["library"] == library for p in procedures) == 10
    for procedure in procedures:
        values = procedure["inputs"]
        assert {key: len(items) for key, items in values.items()} == {"build": 2, "probes": 4, "downstream": 2}
        serialized = [canonical(item) for items in values.values() for item in items]
        assert len(set(serialized)) == 8, (procedure["id"], "input overlap")
        for source_name in ("source", "repair_source", "oracle_source"):
            parsed = ast.parse(procedure[source_name])
            assert any(isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "solve" for node in parsed.body)
            if source_name == "oracle_source":
                for node in ast.walk(parsed):
                    imports = ([a.name.split(".")[0] for a in node.names] if isinstance(node, ast.Import)
                               else [node.module.split(".")[0]] if isinstance(node, ast.ImportFrom) and node.module else [])
                    assert all(name in sys.stdlib_module_names for name in imports), (procedure["id"], "non-stdlib oracle")
        public = public_procedure(procedure)
        assert not ({"private", "oracle_source", "repair_source"} & public.keys())
        assert "downstream" not in public["inputs"]
    return True


def freeze_manifest(output=MANIFEST):
    output = Path(output)
    if output.exists():
        raise FileExistsError("Refusing to replace a frozen manifest")
    from numpy_cases import CASES as numpy_cases
    from pandas_cases import CASES as pandas_cases
    from pydantic_cases import CASES as pydantic_cases
    sources = ["library_lab.py", "library_worker.py", "numpy_cases.py", "pandas_cases.py", "pydantic_cases.py"]
    manifest = {"schema": "real-library-revalidation-v1", "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "classification": "Directed authored real-library procedure revalidation lab; no LLM calls; cases and repairs frozen before target execution.",
        "environments": ENVIRONMENTS, "procedures": numpy_cases + pandas_cases + pydantic_cases,
        "source_sha256": {name: sha(ROOT / name) for name in sources},
        "policy_boundary": "Public projection excludes private class, oracle, repair source and downstream inputs. Only selected probe observations may be shown to a policy.",
        "repair_boundary": "Repairs are authored before execution, not learned. The evaluator may invoke a uniformly available explicit repair action; do not use repair source as a free selector label.",
        "old_validity": "Old source must be checked on every frozen old-version input. Keep invalid cases and exclusions in evidence; do not tune after target/downstream observation.",
        "tracing": "Native package calls execute normally. Python profile trace is incomplete for native operators; supplied symbol inventory is static metadata, not a claim of complete dynamic tracing."}
    validate_manifest(manifest)
    output.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def run_batch(library, environment, requests, manifest_path=None):
    path = Path(manifest_path or MANIFEST).resolve()
    manifest = load_manifest(path)
    if library not in manifest["environments"] or environment not in {"old", "target"}:
        raise ValueError("Unknown environment")
    for name, expected in manifest["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError("Frozen library source changed: " + name)
    executable = ROOT / "envs" / (library + "-" + environment) / ".venv/bin/python"
    payload = {"manifest": str(path), "manifest_sha256": sha(path), "library": library,
               "environment": environment, "requests": requests}
    env = dict(os.environ)
    env.pop("NPY_PROMOTION_STATE", None)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    completed = subprocess.run([str(executable), str(ROOT / "library_worker.py")], input=json.dumps(payload),
                               text=True, capture_output=True, check=True, env=env, timeout=180)
    result = json.loads(completed.stdout)
    if result["manifest_sha256"] != payload["manifest_sha256"]:
        raise RuntimeError("Worker returned a different manifest")
    result["worker_stderr"] = completed.stderr
    return result


def run_cases(library, environment, requests, manifest_path=None):
    return run_batch(library, environment, requests, manifest_path)["rows"]


def run_case(procedure_id, *, environment="old", variant="source", split="probes", index=0, manifest_path=None):
    manifest = load_manifest(manifest_path)
    procedure = next(p for p in manifest["procedures"] if p["id"] == procedure_id)
    return run_cases(procedure["library"], environment, [{"procedure_id": procedure_id,
        "variant": variant, "split": split, "index": index}], manifest_path)[0]


def collect(output, *, environment):
    """Raw complete receipt; selection policies must not read target gold/downstream rows."""
    output = Path(output)
    if output.exists():
        raise FileExistsError("Raw evidence destination must be new")
    manifest = load_manifest()
    output.mkdir(parents=True)
    protocol = {"created_at_utc": datetime.now(timezone.utc).isoformat(), "manifest_sha256": sha(MANIFEST),
                "environment": environment, "source_sha256": manifest["source_sha256"],
                "scope": "Raw evaluator-only full grid; no selector may inspect unselected probes or downstream outcomes."}
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2, sort_keys=True) + "\n")
    results = []
    for library in manifest["environments"]:
        requests = [{"procedure_id": p["id"], "variant": variant, "split": split, "index": index}
                    for p in manifest["procedures"] if p["library"] == library
                    for variant in ("source", "repair_source") for split, values in p["inputs"].items()
                    for index in range(len(values))]
        receipt = run_batch(library, environment, requests)
        (output / (library + ".json")).write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n")
        results.extend(receipt["rows"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("freeze")
    collector = sub.add_parser("collect")
    collector.add_argument("--environment", choices=["old", "target"], required=True)
    collector.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        value = freeze_manifest()
        print(json.dumps({"procedures": len(value["procedures"]), "manifest_sha256": sha(MANIFEST)}))
    else:
        rows = collect(args.output, environment=args.environment)
        print(json.dumps({"rows": len(rows), "environment": args.environment}))
