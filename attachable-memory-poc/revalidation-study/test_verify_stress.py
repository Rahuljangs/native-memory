"""Offline stress-evidence tamper checks; no scientific-library/model execution."""
from contextlib import contextmanager
import json
from pathlib import Path
import shutil
import tempfile
import unittest

from verify_stress import verify, transformed

HERE=Path(__file__).resolve().parent


@contextmanager
def evidence_copy():
    # Never copy ignored interpreters or modify shared original evidence.
    with tempfile.TemporaryDirectory(prefix='stress-verifier-test-') as temporary:
        root=Path(temporary)/'revalidation-study'
        (root/'evidence').mkdir(parents=True)
        shutil.copyfile(HERE/'library_manifest.json',root/'library_manifest.json')
        for name in ('selection-freeze.json','selection-run-protocol.json','selection.json'):
            shutil.copyfile(HERE/'evidence'/name,root/'evidence'/name)
        for name in ('old-grid','target-grid'):
            (root/'evidence'/name).symlink_to(HERE/'evidence'/name,target_is_directory=True)
        shutil.copytree(HERE/'evidence/stress',root/'evidence/stress')
        yield root


def mutate_file(path,mutator):
    value=json.loads(path.read_text())
    mutator(value)
    path.write_text(json.dumps(value))


class StressVerifierTests(unittest.TestCase):
    def test_valid_frozen_evidence(self):
        result=verify(HERE,True)
        self.assertTrue(result['passed'],result['errors'])
        self.assertEqual(result['raw_operations_verified'],344)
        self.assertEqual(result['rows_verified'],845)

    def test_integer_halving_is_exact_and_booleans_unchanged(self):
        self.assertEqual(transformed(10**100+1,'halve'),(10**100+1)//2)
        self.assertEqual(transformed('-9','halve'),'-5')
        self.assertIs(transformed(True,'increment'),True)

    def test_rejects_eligibility_tampering(self):
        with evidence_copy() as root:
            def mutate(value):
                next(r for r in value['eligibility'] if not r['eligible'])['eligible']=True
            mutate_file(root/'evidence/stress/results.json',mutate)
            result=verify(root)
            self.assertFalse(result['passed'])
            self.assertTrue(any('eligibility ledger' in message for message in result['errors']))

    def test_rejects_raw_to_local_index_error(self):
        with evidence_copy() as root:
            def mutate(value):
                row=next(r for r in value['rows'] if r['raw_index']!=r['downstream_index'])
                row['raw_index']=row['downstream_index']
            mutate_file(root/'evidence/stress/results.json',mutate)
            result=verify(root)
            self.assertFalse(result['passed'])
            self.assertTrue(any('mapping/ranking' in message for message in result['errors']))

    def test_rejects_unselected_probe_substitution(self):
        with evidence_copy() as root:
            def mutate(value):
                row=next(r for r in value['rows'] if r['policy']=='selective')
                row['paid_probes'][0]['index']=6
            mutate_file(root/'evidence/stress/results.json',mutate)
            result=verify(root)
            self.assertFalse(result['passed'])

    def test_rejects_changed_reference_bank(self):
        with evidence_copy() as root:
            def mutate(value):
                value['procedures'][0]['inputs']['probes'][0]={'unapproved_stress_reference':True}
            mutate_file(root/'evidence/stress/manifest.json',mutate)
            result=verify(root)
            self.assertFalse(result['passed'])
            self.assertTrue(any('changed sources, probes' in message for message in result['errors']))

    def test_rejects_summary_tampering(self):
        with evidence_copy() as root:
            def mutate(value):
                value['summary']['selective']['unsafe_reuse']=0
            mutate_file(root/'evidence/stress/results.json',mutate)
            result=verify(root)
            self.assertFalse(result['passed'])
            self.assertTrue(any('aggregate differs' in message for message in result['errors']))


if __name__=='__main__':
    unittest.main()
