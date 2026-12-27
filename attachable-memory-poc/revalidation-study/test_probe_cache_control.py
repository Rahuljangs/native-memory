"""Small actual-store tests for the new observation-cache control, without libraries."""
from pathlib import Path
import tempfile
import unittest

from probe_cache_control import Pair, cache_key, digest


class ProbeCacheControlTests(unittest.TestCase):
    def setUp(self):
        self.temporary=tempfile.TemporaryDirectory(prefix='probe-cache-unit-')
        self.directory=Path(self.temporary.name)/'stores'
        self.pair=Pair(self.directory)
        self.pair.environment('toy',{'version':'1'})
        self.pair.install('procedure',{'source':'toy identity'},['toy'])

    def tearDown(self):
        self.pair.close()
        self.temporary.cleanup()

    def ticket(self,scope=None):
        return self.pair.capture('procedure',scope or {'query':'first'},'toy-validator')

    def test_exact_probe_cache_reuses_across_query_scopes(self):
        first=self.ticket()
        payload=self.pair.put(first,{'x':1},{'accepted':True,'result':1,'error':None,'warnings':[]})
        second=self.ticket({'query':'another','strategy':'different'})
        self.assertEqual(cache_key(first[0],{'x':1}),cache_key(second[0],{'x':1}))
        self.assertEqual(self.pair.get(second,{'x':1})[1],payload)
        self.assertIsNone(self.pair.get(second,{'x':1.0})[1])

    def test_rejection_survives_reopen_without_becoming_success(self):
        observation={'accepted':False,'result':None,'error':{'type':'ValueError','message':'test'},'warnings':[]}
        payload=self.pair.put(self.ticket(),{'x':1},observation)
        receipt=self.pair.record(self.ticket(),[{'id':'one','input':{'x':1},'expected':1,'observation':observation}])
        self.assertFalse(receipt['reuse'])
        self.pair.close()
        self.pair=Pair(self.directory)
        self.assertEqual(self.pair.get(self.ticket(),{'x':1})[1],payload)
        self.assertEqual(digest(self.pair.lookup(self.ticket())),digest(receipt))

    def test_relevant_environment_restore_does_not_revive(self):
        self.pair.put(self.ticket(),{'x':1},{'accepted':True,'result':1})
        self.pair.environment('unrelated',{'version':'2'})
        self.assertIsNotNone(self.pair.get(self.ticket(),{'x':1})[1])
        self.pair.environment('toy',{'version':'2'})
        self.assertIsNone(self.pair.get(self.ticket(),{'x':1})[1])
        self.pair.environment('toy',{'version':'1'})
        self.assertIsNone(self.pair.get(self.ticket(),{'x':1})[1])

    def test_source_change_expires_exact_probe(self):
        self.pair.put(self.ticket(),{'x':1},{'accepted':True,'result':1})
        self.pair.install('procedure',{'source':'changed toy identity'},['toy'])
        self.assertIsNone(self.pair.get(self.ticket(),{'x':1})[1])


if __name__=='__main__':
    unittest.main()
