"""Reproduce the original selector in an isolated workspace using verified source.

No model or library execution occurs: the original runner consumes only the
already recorded old/target grids. Existing study sources and receipts are never
overwritten. Changed live sources resolve through the explicit archive index.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def resolve_source(relative, expected):
    original = ROOT / relative
    if original.is_file() and sha(original) == expected:
        return original, {"original_path": relative, "sha256": expected, "resolved_from": "live"}
    index = json.loads((HERE / "source-archive/index.json").read_text())
    matches = [entry for entry in index["entries"]
               if entry["original_path"] == relative and entry["sha256"] == expected]
    if index.get("schema") != "native-memory-source-archive-v1" or len(matches) != 1:
        raise ValueError("No unique indexed source archive for " + relative)
    entry = matches[0]
    archived = (ROOT / entry["archive_path"]).resolve()
    if not archived.is_relative_to((HERE / "source-archive").resolve()):
        raise ValueError("Archive path escapes the declared archive directory")
    if not archived.is_file() or archived.name != expected + ".py" or sha(archived) != expected:
        raise ValueError("Source archive content/name does not match its recorded hash")
    return archived, {"original_path": relative, "sha256": expected,
                      "resolved_from": "archive", "archive_path": entry["archive_path"]}


def replay():
    evidence = HERE / "evidence"
    freeze = json.loads((evidence / "selection-freeze.json").read_text())
    protocol = json.loads((evidence / "selection-run-protocol.json").read_text())
    expected_result = json.loads((evidence / "selection.json").read_text())
    manifest = json.loads((HERE / "library_manifest.json").read_text())
    required = {}
    for mapping in (freeze["sha256"], protocol["source_sha256"],
                    {"revalidation-study/library_lab.py": manifest["source_sha256"]["library_lab.py"]}):
        for relative, expected in mapping.items():
            if relative in required and required[relative] != expected:
                raise ValueError("Frozen protocols disagree about " + relative)
            required[relative] = expected
    resolutions = []
    supporting = {}
    with tempfile.TemporaryDirectory(prefix="frozen-nmem-selection-") as temporary:
        staged = Path(temporary)
        for relative, expected in required.items():
            source, receipt = resolve_source(relative, expected)
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
            if sha(target) != expected:
                raise ValueError("Staged frozen source differs")
            resolutions.append(receipt)
        # These common storage modules were unchanged by the hardening. The old
        # selector protocol did not separately pin them; expose current hashes
        # rather than pretending they were part of the original source manifest.
        for relative in ("src/attachable_memory/store.py", "src/attachable_memory/__init__.py"):
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(ROOT / relative, target)
            supporting[relative] = sha(target)
        for relative, expected in protocol["inputs"].items():
            source = ROOT / relative
            if sha(source) != expected:
                raise ValueError("Frozen raw grid changed: " + relative)
            target = staged / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, target)
        for name in ("selection-freeze.json", "selection-run-protocol.json"):
            shutil.copyfile(evidence / name, staged / "revalidation-study/evidence" / name)
        # Deliberately do not copy selection.json or any generated output.
        bootstrap = (
            "import runpy,sys,socket,subprocess\nfrom pathlib import Path\n"
            "sys.path[:0]=['src','revalidation-study']\n"
            "def forbidden(*args,**kwargs): raise RuntimeError('External execution/network forbidden in offline replay')\n"
            "socket.socket.connect=forbidden\n"
            "socket.socket.connect_ex=forbidden\n"
            "subprocess.Popen=forbidden\n"
            "runpy.run_path(str(Path('revalidation-study/run_selection.py').resolve()),run_name='__main__')\n"
            "assert not any(m in sys.modules for m in ['numpy','pandas','pydantic','mlx.core','torch','tensorflow','jax'])\n"
        )
        completed = subprocess.run([sys.executable, "-S", "-c", bootstrap], cwd=staged,
                                   text=True, capture_output=True, timeout=300)
        if completed.returncode:
            raise RuntimeError("Frozen offline replay failed:\n" + completed.stderr)
        replayed_path = staged / "revalidation-study/evidence/selection.json"
        replayed = json.loads(replayed_path.read_text())
        equal = canonical(replayed) == canonical(expected_result)
        result = {
            "schema": "frozen-selection-replay-v1", "passed": equal,
            "semantic_result_equal": equal,
            "original_selection_sha256": sha(evidence / "selection.json"),
            "replayed_selection_sha256": sha(replayed_path),
            "source_resolution": resolutions,
            "supporting_live_sources_sha256": supporting,
            "archive_index_sha256": sha(HERE / "source-archive/index.json"),
            "frozen_protocol_sha256": sha(evidence / "selection-freeze.json"),
            "raw_input_files_checked": len(protocol["inputs"]),
            "primary_rows": len(replayed["primary"]), "curve_rows": len(replayed["curves"]),
            "model_calls": 0, "library_executions": 0,
            "limits": ["Replays selector/storage decisions from previously executed observation grids.",
                       "Original run protocol is rewritten only inside the disposable workspace; original evidence is unchanged.",
                       "Common store.py and __init__.py were not pinned by the original selector protocol; their current hashes are reported separately."],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = replay()
    text = json.dumps(result, indent=2, sort_keys=True) + "\n"
    if args.output:
        with args.output.open("x") as stream:
            stream.write(text)
    else:
        print(text, end="")
    raise SystemExit(0 if result["passed"] else 1)


if __name__ == "__main__":
    main()
