"""Offline checks for retained actual-system mechanical lifecycle receipts."""
import hashlib
import json
from pathlib import Path
import unittest

HERE = Path(__file__).resolve().parent
DIRECTORY = HERE / 'evidence/existing-controls'


class ExistingControlsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.protocol = json.loads((DIRECTORY/'protocol.json').read_text())
        cls.summary = json.loads((DIRECTORY/'summary.json').read_text())
        cls.systems = {s:json.loads((DIRECTORY/(s+'.json')).read_text()) for s in ('sepm','langgraph')}

    def test_protocol_source_and_input_identity(self):
        for path, expected in ((HERE/'existing_controls.py',self.protocol['source_sha256']),
                               (HERE/'evidence/selection.json',self.protocol['selection_sha256']),
                               (DIRECTORY/'protocol.json',self.summary['protocol_sha256'])):
            self.assertEqual(hashlib.sha256(path.read_bytes()).hexdigest(),expected)

    def test_lifecycle_scope_and_negative_receipts(self):
        self.assertEqual(self.summary['receipt_count'],60)
        self.assertEqual(self.summary['positive_receipts']+self.summary['negative_receipts'],60)
        self.assertGreater(self.summary['negative_receipts'],0)
        checks = self.summary['native_checks']
        self.assertEqual(len(checks),540)
        self.assertEqual(len({row['id'] for row in checks}),540)
        for scenario in self.protocol['scenarios']:
            rows = [row for row in checks if row['scenario']==scenario]
            self.assertEqual(len(rows),60)
            expected_hit = scenario in {'exact_reopen','irrelevant_environment_write'}
            self.assertTrue(all((row['native_payload_sha256'] is not None)==expected_hit for row in rows))
            if expected_hit:
                self.assertEqual(sum(row['native_reuse'] is False for row in rows),self.summary['negative_receipts'])

    def test_actual_system_receipts_match_full_native_payload(self):
        native = {row['id']:row for row in self.summary['native_checks']}
        for system in self.systems.values():
            self.assertEqual({row['id'] for row in system['rows']},set(native))
            self.assertEqual(len(system['rows']),len(native))
            for row in system['rows']:
                expected = native[row['id']]
                self.assertEqual(row['payload_sha256'],expected['native_payload_sha256'])
                self.assertEqual(row['reuse'],expected['native_reuse'])
                self.assertTrue(row['matches_native'])
            self.assertFalse(system['mlx_imported'])
            self.assertEqual(system['network_attempts'],[])
            self.assertEqual(system['model_calls'],0)
        self.assertEqual(self.systems['sepm']['provenance']['commit'],'c26a545cf135d219a97340fbb7a139e0dba70a2e')
        self.assertEqual(self.systems['langgraph']['provenance']['versions']['langgraph-checkpoint-sqlite'],'3.2.0')


if __name__=='__main__':
    unittest.main()
