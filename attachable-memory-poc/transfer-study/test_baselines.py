"""CPU integration tests against actual pinned packages, with sockets blocked."""
import json
from pathlib import Path
import socket
import tempfile
import unittest
from unittest.mock import patch

from baselines import LangGraphAdapter, Mem0Adapter


class ActualBaselineIntegrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.attempts = []

        def blocked(_socket, address):
            self.attempts.append(str(address))
            raise AssertionError(f"Unexpected network connection: {address}")

        self.blocker = patch.object(socket.socket, "connect", blocked)
        self.blocker.start()

    def tearDown(self):
        self.blocker.stop()
        self.tmp.cleanup()
        self.assertEqual(self.attempts, [], "All task operations must remain offline")

    def test_exact_roundtrip_overwrite_and_explicit_dependency_retention(self):
        note = {"text": "For urgent cargo use AIR", "depends_on": {"state": {"revision": 1}},
                "unicode": "café", "nested": [None, True, {"x": 1.25}]}
        for cls in (Mem0Adapter, LangGraphAdapter):
            with self.subTest(system=cls.__name__):
                with cls(Path(self.tmp.name) / cls.__name__) as adapter:
                    adapter.put("procedure", note)
                    adapter.put("state", {"revision": 1})
                    self.assertEqual(adapter.get("procedure"), note)
                    adapter.put("state", {"revision": 2})
                    self.assertEqual(adapter.current(), {"procedure": note, "state": {"revision": 2}})
                    self.assertTrue(adapter.delete("state"))
                    self.assertFalse(adapter.delete("state"))
                    self.assertEqual(adapter.current(), {"procedure": note})
                    got = adapter.get("procedure")
                    got["text"] = "caller mutation"
                    self.assertEqual(adapter.get("procedure"), note)
                    self.assertIsNone(adapter.get("missing"))

    def test_native_semantic_retrieval_and_saved_id_update(self):
        for cls in (Mem0Adapter, LangGraphAdapter):
            with self.subTest(system=cls.__name__):
                with cls(Path(self.tmp.name) / cls.__name__) as adapter:
                    adapter.put("soup", {"text": "Tomato soup recipe: boil tomatoes, add basil, then serve hot."})
                    adapter.put("planet", {"text": "Saturn has rings and many moons orbiting the planet."})
                    rows = adapter.retrieve("Tomato soup recipe with basil", limit=1)
                    self.assertEqual([row["key"] for row in rows], ["soup"])
                    self.assertIsInstance(rows[0]["score"], (float, int))
                    original_id = next(row["backend_id"] for row in adapter.list() if row["key"] == "soup")
                    replacement = {"text": "Updated tomato soup recipe: add garlic and basil."}
                    adapter.put("soup", replacement)
                    rows = adapter.retrieve("Tomato soup recipe with basil", limit=1)
                    self.assertEqual(rows[0]["value"], replacement)
                    self.assertEqual(rows[0]["backend_id"], original_id)

    def test_reopen_delete_reinsert_and_namespace_isolation(self):
        for cls in (Mem0Adapter, LangGraphAdapter):
            with self.subTest(system=cls.__name__):
                directory = Path(self.tmp.name) / cls.__name__
                with cls(directory, namespace="one") as adapter:
                    adapter.put("key", {"text": "memory for namespace one"})
                with cls(directory, namespace="two") as adapter:
                    self.assertEqual(adapter.current(), {})
                    adapter.put("key", {"text": "memory for namespace two"})
                with cls(directory, namespace="one") as adapter:
                    self.assertEqual(adapter.get("key"), {"text": "memory for namespace one"})
                    adapter.delete("key")
                    self.assertEqual(adapter.current(), {})
                    adapter.put("key", {"text": "reinserted"})
                with cls(directory, namespace="two") as adapter:
                    self.assertEqual(adapter.get("key"), {"text": "memory for namespace two"})
                with cls(directory, namespace="one") as adapter:
                    self.assertEqual(adapter.get("key"), {"text": "reinserted"})

    def test_non_json_and_invalid_limits_fail_closed(self):
        for cls in (Mem0Adapter, LangGraphAdapter):
            with self.subTest(system=cls.__name__):
                with cls(Path(self.tmp.name) / cls.__name__) as adapter:
                    for value in ({"x": float("nan")}, {"x": object()}, ["not-dict"]):
                        with self.assertRaises((ValueError, TypeError)):
                            adapter.put("bad", value)
                    for limit in (0, -1, True, 10000):
                        with self.assertRaises(ValueError):
                            adapter.retrieve("query", limit)
                    self.assertEqual(adapter.current(), {})
                    json.dumps(adapter.provenance())


if __name__ == "__main__":
    unittest.main()
