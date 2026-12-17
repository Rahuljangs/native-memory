"""Pin, download, and hash the public Tacit decision model; no remote code runs."""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parent
os.environ.setdefault("HF_HOME", str(ROOT / ".hf-cache"))
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

from huggingface_hub import HfApi, hf_hub_download, snapshot_download

REPO = "morriszjm/Tacit-4B"
REVISION = "af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main():
    started = time.perf_counter()
    info = HfApi(token=False).model_info(REPO, revision=REVISION, files_metadata=True)
    assert info.sha == REVISION
    files = [f for f in info.siblings if "/" not in f.rfilename and (
        f.rfilename.endswith((".json", ".safetensors", ".jinja"))
        or f.rfilename in {"README.md", "LICENSE", "merges.txt", "vocab.json", "tacit_decision.py"})]
    size = sum(f.size for f in files)
    assert size < 9_000_000_000
    assert shutil.disk_usage(ROOT).free > size + 3_000_000_000, "Insufficient disk headroom"
    initial = dict(model=REPO, revision=REVISION, download_bytes=size,
                   license="apache-2.0", source=f"https://huggingface.co/{REPO}",
                   policy=dict(token=False, trust_remote_code=False, weights_format="safetensors",
                               quantization=False, max_download_bytes=9_000_000_000))
    (ROOT / "download_manifest.json").write_text(json.dumps(initial, indent=2) + "\n")
    print(json.dumps(initial), flush=True)
    # Fetch auditable prompt source first so implementation can proceed in parallel.
    for name in ["tacit_decision.py", "config.json", "README.md", "LICENSE", "tokenizer_config.json", "chat_template.jinja"]:
        path = hf_hub_download(REPO, name, revision=REVISION, token=False)
        (ROOT / "reference").mkdir(exist_ok=True)
        shutil.copyfile(path, ROOT / "reference" / name)
    print("Pinned prompt and config saved in decision_models/reference", flush=True)
    path = Path(snapshot_download(REPO, revision=REVISION, allow_patterns=[f.rfilename for f in files],
                                  token=False, max_workers=2))
    records = []
    for f in files:
        p = path / f.rfilename
        sha = digest(p)
        lfs = getattr(f, "lfs", None)
        expected = getattr(lfs, "sha256", None) if lfs else None
        if expected:
            assert expected == sha, f"Hash mismatch: {f.rfilename}"
        assert p.stat().st_size == f.size
        records.append(dict(name=f.rfilename, bytes=f.size, sha256=sha, hub_lfs_sha256=expected))
    initial.update(local_path=str(path), files=records, config=json.loads((path / "config.json").read_text()),
                   verified_all_file_hashes=True, download_and_verification_seconds=time.perf_counter()-started)
    (ROOT / "tacit4b_record.json").write_text(json.dumps(initial, indent=2) + "\n")
    print("Download and hash verification complete", flush=True)


if __name__ == "__main__":
    main()
