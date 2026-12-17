"""Backend-neutral state-machine tests, including operation-sensitive outputs."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

from storage_bridge.engine import (StateBridge, SessionCapacityError,
                                  SessionHistoryMismatch, SessionStateUnavailable)
from storage_bridge.types import Generation, GenerationCancelled


class FakeBackend:
    chunk_size = 4
    max_context_tokens = 10000
    identity = {'model': 'operation-sensitive-test', 'chunk': 4, 'policy': 'greedy'}

    def __init__(self):
        self.calls = 0

    def new_state(self):
        return {'tokens': [], 'blocks': []}

    def clone_state(self, state):
        return copy.deepcopy(state)

    def offset(self, state):
        return len(state['tokens'])

    def state_bytes(self, state):
        return len(state['tokens']) * 8

    def prefill(self, state, token_ids):
        self.calls += 1
        state['tokens'].extend(token_ids)
        state['blocks'].append(len(token_ids))

    def generate(self, state, token_ids, max_tokens, capture_logprobs=False, *,
                 on_token=None, cancel=None):
        def check():
            if cancel is not None and cancel():
                raise GenerationCancelled()
        check()
        ids = list(token_ids)
        while len(ids) > 1:
            check()
            n = min(self.chunk_size, len(ids)-1)
            self.prefill(state, ids[:n])
            ids = ids[n:]
        self.prefill(state, ids)
        out, probabilities = [], []
        for _ in range(max_tokens):
            check()
            # Different operation partitioning deliberately changes the oracle.
            token = (sum(state['tokens']) + sum((i+1)*b for i,b in enumerate(state['blocks']))) % 101
            out.append(token)
            probabilities.append((token, tuple(state['blocks'])))
            self.prefill(state, [token])
            if on_token is not None:
                on_token(token, probabilities[-1] if capture_logprobs else None)
            check()
        return Generation(out, probabilities if capture_logprobs else None, False)

    def save_state(self, state, path, metadata):
        Path(path).write_text(json.dumps({'state': state, 'metadata': metadata}))

    def load_state(self, path, metadata):
        data = json.loads(Path(path).read_text())
        if data['metadata'] != metadata:
            raise ValueError('metadata mismatch')
        return data['state']

    def synchronize(self):
        pass

    def release_memory(self):
        pass


class EngineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.backend = FakeBackend()
        self.bridge = StateBridge(self.backend, self.tmp.name, 100000, 0)

    def tearDown(self):
        self.bridge.close()
        self.tmp.cleanup()

    def native(self, tokens, state=None):
        state = self.backend.new_state() if state is None else state
        return self.backend.generate(state, tokens, 3, True), state

    def check_result(self, result, reference):
        self.assertEqual(result.token_ids, reference.token_ids)
        self.assertEqual(result.logprobs, reference.logprobs)

    def test_auto_growth_reuse_and_restart_preserve_operations(self):
        for suffix in [17, 19, 21]:
            prompt = list(range(8)) + [suffix]
            expected, _ = self.native(prompt)
            result = self.bridge.generate(prompt, 3, capture_logprobs=True)
            self.check_result(result, expected)
            self.assertEqual(result.reused_tokens, 0 if suffix == 17 else 8)
            if suffix == 19:
                self.bridge.close()
                self.bridge = StateBridge(self.backend, self.tmp.name, 100000)

    def test_frozen_pool_reads_but_does_not_admit(self):
        self.bridge.generate(list(range(9)), 3)
        self.bridge.set_growth(False)
        self.assertEqual(self.bridge.generate(list(range(8))+[80], 3).cache_source, 'disk_prefix')
        before = self.bridge.stats()['disk']['writes']
        result = self.bridge.generate([90]+list(range(1,9)), 3)
        self.assertEqual(result.cache_source, 'none')
        self.assertEqual(self.bridge.stats()['disk']['writes'], before)

    def test_suffix_similarity_does_not_match_changed_history(self):
        self.bridge.generate(list(range(9)), 3)
        prompt = [99]+list(range(1,9))
        expected, _ = self.native(prompt)
        result = self.bridge.generate(prompt, 3, capture_logprobs=True)
        self.assertEqual(result.cache_source, 'none')
        self.check_result(result, expected)

    def test_corrupt_prefix_falls_back(self):
        prompt = list(range(9))
        self.bridge.generate(prompt, 3)
        entry = self.bridge.store.find_prefix(self.bridge.identity, prompt, 4)
        entry.path.write_bytes(b'corrupted')
        expected, _ = self.native(prompt)
        result = self.bridge.generate(prompt, 3, capture_logprobs=True)
        self.assertEqual(result.cache_source, 'none')
        self.assertTrue(any(e.startswith('prefix_rejected') for e in result.events))
        self.check_result(result, expected)

    def test_session_resume_matches_incremental_reference(self):
        prompt = list(range(9))
        expected, state = self.native(prompt)
        result = self.bridge.generate(prompt, 3, session_id='a', capture_logprobs=True)
        self.check_result(result, expected)
        self.bridge.close()
        self.bridge = StateBridge(self.backend, self.tmp.name, 100000)
        new_tokens = [80, 81, 82, 83, 84, 85]
        expected2, _ = self.native(new_tokens, state)
        result2 = self.bridge.generate(prompt+result.token_ids+new_tokens, 3,
                                      session_id='a', capture_logprobs=True)
        self.assertEqual(result2.cache_source, 'disk_session')
        self.check_result(result2, expected2)

    def test_session_mismatch_rejected_before_mutation(self):
        prompt = list(range(9))
        self.bridge.generate(prompt, 3, session_id='a')
        with self.assertRaises(SessionHistoryMismatch):
            self.bridge.generate(prompt+[88], 3, session_id='a')
        self.assertIsNotNone(self.bridge.store.find_session(self.bridge.identity, 'a'))

    def test_lost_session_remains_known_after_restart_and_reset(self):
        prompt = list(range(9))
        initial = self.bridge.generate(prompt, 3, session_id='a')
        entry = self.bridge.store.find_session(self.bridge.identity, 'a')
        self.bridge.store.remove(entry)
        self.bridge.close()
        self.bridge = StateBridge(self.backend, self.tmp.name, 100000)
        full = prompt+initial.token_ids+[77]
        with self.assertRaises(SessionStateUnavailable):
            self.bridge.generate(full, 3, session_id='a')
        self.bridge.reset_session('a')
        result = self.bridge.generate(full, 3, session_id='a', capture_logprobs=True)
        expected, _ = self.native(full)
        self.check_result(result, expected)

    def test_oversized_prefix_is_optional_but_session_must_commit(self):
        self.bridge.close()
        self.bridge = StateBridge(self.backend, self.tmp.name, 1)
        prompt = list(range(9))
        expected, _ = self.native(prompt)
        result = self.bridge.generate(prompt, 3, capture_logprobs=True)
        self.check_result(result, expected)
        self.assertEqual(result.admitted_prefix_tokens, 0)
        with self.assertRaises(SessionCapacityError):
            self.bridge.generate(prompt, 3, session_id='a')

    def test_zero_budget_makes_no_backend_calls_or_writes(self):
        result = self.bridge.generate([1], 0)
        self.assertEqual(result.token_ids, [])
        self.assertEqual(self.backend.calls, 0)
        self.assertEqual(self.bridge.stats()['disk']['writes'], 0)

    def test_retained_ram_bound_and_prefix_clone_isolation(self):
        self.bridge.close()
        self.bridge = StateBridge(self.backend, self.tmp.name, 100000, ram_budget_bytes=64)
        self.bridge.generate(list(range(9)), 3)
        result = self.bridge.generate(list(range(8))+[99], 3, capture_logprobs=True)
        expected, _ = self.native(list(range(8))+[99])
        self.check_result(result, expected)
        self.assertEqual(result.cache_source, 'ram_prefix')
        self.assertEqual(self.bridge.stats()['ram_retained_bytes'], 64)
        self.bridge.generate([99]+list(range(1,9)), 3)
        self.assertLessEqual(self.bridge.stats()['ram_retained_bytes'], 64)
        self.assertEqual(self.bridge.stats()['ram_entries'], 1)

    def test_no_prefix_without_nonempty_suffix(self):
        prompt = list(range(9))
        self.bridge.generate(prompt, 3)
        result = self.bridge.generate(prompt[:8], 3, capture_logprobs=True)
        expected, _ = self.native(prompt[:8])
        self.assertEqual(result.cache_source, 'none')
        self.check_result(result, expected)

    def test_invalid_inputs_and_identity_rejected(self):
        for tokens, count in [([],3), ([True],3), ([1],-1), ([1],True)]:
            with self.assertRaises(ValueError):
                self.bridge.generate(tokens, count)
        self.bridge.identity['model'] = 'changed'
        with self.assertRaises(ValueError):
            self.bridge.generate([1], 3)


if __name__ == '__main__':
    unittest.main()
