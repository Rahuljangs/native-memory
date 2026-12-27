"""Integrity checks for explicit archived-source resolution, with no execution."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import replay_frozen_selection as replay


class ArchiveResolutionTests(unittest.TestCase):
    def test_study_sources_resolve_to_exact_pre_hardening_archives(self):
        protocol = json.loads((replay.HERE / "evidence/selection-run-protocol.json").read_text())
        for relative in ("src/attachable_memory/revalidation.py", "revalidation-study/json_memory.py"):
            expected = protocol["source_sha256"][relative]
            source, receipt = replay.resolve_source(relative, expected)
            self.assertEqual(receipt["resolved_from"], "archive")
            self.assertEqual(replay.sha(source), expected)
        with self.assertRaises(ValueError):
            replay.resolve_source("src/attachable_memory/revalidation.py", "f" * 64)

    def test_indexed_but_corrupted_archive_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            here = root / "revalidation-study"
            archive = here / "source-archive"
            archive.mkdir(parents=True)
            expected = hashlib.sha256(b"original bytes").hexdigest()
            target = archive / (expected + ".py")
            target.write_bytes(b"changed bytes")
            (archive / "index.json").write_text(json.dumps({
                "schema": "native-memory-source-archive-v1", "entries": [{
                    "original_path": "src/attachable_memory/revalidation.py",
                    "sha256": expected, "archive_path": str(target.relative_to(root)),
                    "reason": "test",
                }]}))
            with patch.object(replay, "ROOT", root), patch.object(replay, "HERE", here):
                with self.assertRaisesRegex(ValueError, "content/name"):
                    replay.resolve_source("src/attachable_memory/revalidation.py", expected)


if __name__ == "__main__":
    unittest.main()
