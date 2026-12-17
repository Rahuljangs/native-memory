"""Durability and measurement contracts independent of an accelerator."""
import threading
import unittest
from unittest.mock import patch

from storage_bridge.engine import StateBridge, SessionCommittedError
from storage_bridge.types import GenerationCancelled
from tests import test_engine


class StreamingEngineTests(unittest.TestCase):
    # Reuse the operation-sensitive oracle without duplicating its test cases.
    setUp = test_engine.EngineTests.setUp
    tearDown = test_engine.EngineTests.tearDown
    native = test_engine.EngineTests.native
    check_result = test_engine.EngineTests.check_result
    def test_callback_parity_and_nonoverlapping_timings(self):
        prompt = list(range(9))
        expected, _ = self.native(prompt)
        seen = []
        result = self.bridge.generate(prompt, 3, capture_logprobs=True,
                                      on_token=lambda t, p: seen.append((t, p)))
        self.check_result(result, expected)
        self.assertEqual(seen, list(zip(result.token_ids, result.logprobs)))
        self.assertLess(result.timings['first_token'], result.seconds)
        self.assertLessEqual(result.timings['first_token'], result.timings['last_token'])
        phase_names = ('initial_sync', 'lookup', 'restore', 'prefill', 'prefix_save',
                       'generation', 'session_save', 'retention', 'cleanup', 'stats', 'other')
        self.assertAlmostEqual(sum(result.timings[k] for k in phase_names), result.seconds, places=8)

    def test_cancel_after_token_preserves_ram_and_disk_session(self):
        self.bridge.ram_budget_bytes = 100000
        prompt = list(range(9))
        first = self.bridge.generate(prompt, 3, session_id='x')
        old = self.bridge.store.find_session(self.bridge.identity, 'x')
        history = prompt + first.token_ids + [78, 81]
        cancel = threading.Event()
        with self.assertRaises(GenerationCancelled):
            self.bridge.generate(history, 3, session_id='x', cancel=cancel.is_set,
                                 on_token=lambda *_: cancel.set())
        saved = self.bridge.store.find_session(self.bridge.identity, 'x')
        self.assertEqual(old.key, saved.key)
        expected = self.backend.generate(self.bridge.store.load(saved, self.backend.load_state),
                                         [78, 81], 3, True)
        self.check_result(self.bridge.generate(history, 3, session_id='x', capture_logprobs=True), expected)

    def test_cancel_before_request_has_no_calls_or_writes(self):
        calls = self.backend.calls
        before = self.bridge.stats()['disk']['writes']
        with self.assertRaises(GenerationCancelled):
            self.bridge.generate([1], 1, session_id='new', cancel=lambda: True)
        self.assertEqual(calls, self.backend.calls)
        self.assertEqual(before, self.bridge.stats()['disk']['writes'])
        self.assertIsNone(self.bridge.session_receipt('new'))

    def test_cancel_preserves_resident_session_when_disk_copy_evicted(self):
        self.bridge.ram_budget_bytes = 100000
        first = self.bridge.generate([1], 1, session_id='x')
        old = self.bridge.store.find_session(self.bridge.identity, 'x')
        self.bridge.store.remove(old)
        cancel = threading.Event()
        with self.assertRaises(GenerationCancelled):
            self.bridge.generate([1] + first.token_ids + [2], 1, session_id='x',
                                 cancel=cancel.is_set, on_token=lambda *_: cancel.set())
        result = self.bridge.generate([1] + first.token_ids + [2], 1, session_id='x')
        self.assertEqual(result.cache_source, 'ram_session')
        self.assertTrue(result.session_committed)

    def test_cancel_prefill_does_not_publish_session(self):
        original = self.backend.prefill
        cancel = threading.Event()
        def prefill(*args):
            original(*args)
            cancel.set()
        with patch.object(self.backend, 'prefill', side_effect=prefill):
            with self.assertRaises(GenerationCancelled):
                self.bridge.generate(list(range(9)), 2, session_id='new', cancel=cancel.is_set)
        self.assertIsNone(self.bridge.session_receipt('new'))

    def test_reentrant_mutations_rejected(self):
        actions = [lambda: self.bridge.generate([3], 1), self.bridge.clear_ram,
                   self.bridge.close, lambda: self.bridge.set_growth(False),
                   lambda: self.bridge.reset_session('a')]
        for action in actions:
            with self.subTest(action=action):
                with self.assertRaisesRegex(RuntimeError, 'reenter'):
                    self.bridge.generate([1], 1, on_token=lambda *_: action())
        self.bridge.generate([1], 1)  # Guard must clear after callback failure.

    def test_postcommit_delete_failure_reconciles_success(self):
        first = self.bridge.generate([1], 1, session_id='x')
        original = self.bridge.store._delete_files
        def fail_old_delete(keys):
            if keys:
                raise OSError('injected unlink failure after database commit')
            return original(keys)
        with patch.object(self.bridge.store, '_delete_files', side_effect=fail_old_delete):
            result = self.bridge.generate([1] + first.token_ids + [2], 1,
                                          session_id='x', request_id='receipt-test')
        self.assertTrue(result.session_committed)
        self.assertIn('session_commit_reconciled:OSError', result.events)
        receipt = self.bridge.session_receipt('x')
        self.assertEqual(receipt['output_token_ids'], result.token_ids)
        self.assertEqual(receipt['request_id'], 'receipt-test')
        self.bridge.close()
        self.bridge = StateBridge(self.backend, self.tmp.name, 100000)
        self.assertEqual(self.bridge.session_receipt('x'), receipt)

    def test_write_failure_keeps_prior_receipt(self):
        first = self.bridge.generate([1], 1, session_id='x', request_id='prior')
        with patch.object(self.backend, 'save_state', side_effect=OSError('disk full')):
            with self.assertRaises(OSError):
                self.bridge.generate([1] + first.token_ids + [2], 1, session_id='x')
        self.assertEqual(self.bridge.session_receipt('x')['request_id'], 'prior')

    def test_cancel_during_commit_finishes_commit(self):
        cancel = threading.Event()
        original = self.backend.save_state
        def save(*args):
            cancel.set()
            return original(*args)
        with patch.object(self.backend, 'save_state', side_effect=save):
            result = self.bridge.generate([1], 1, session_id='x', cancel=cancel.is_set,
                                          on_token=lambda *_: None)
        self.assertTrue(result.session_committed)
        self.assertIsNotNone(self.bridge.session_receipt('x'))

    def test_postcommit_cleanup_error_reports_committed_receipt(self):
        with patch.object(self.backend, 'release_memory', side_effect=RuntimeError('cleanup failed')):
            with self.assertRaises(SessionCommittedError) as caught:
                self.bridge.generate([1], 1, session_id='x', request_id='saved')
        self.assertTrue(caught.exception.session_committed)
        self.assertEqual(caught.exception.request_id, 'saved')
        self.assertEqual(caught.exception.receipt, self.bridge.session_receipt('x'))

    def test_larger_commit_invalidates_smaller_ram_snapshot(self):
        self.bridge.ram_budget_bytes = 16
        first = self.bridge.generate([1], 1, session_id='x')
        second = self.bridge.generate([1] + first.token_ids + [2], 1, session_id='x')
        self.assertEqual(second.cache_source, 'ram_session')
        third = self.bridge.generate([1] + first.token_ids + [2] + second.token_ids + [3],
                                     1, session_id='x')
        self.assertEqual(third.cache_source, 'disk_session')

    def test_zero_budget_has_no_callbacks_or_commit(self):
        seen = []
        result = self.bridge.generate([1], 0, session_id='x', on_token=lambda *a: seen.append(a))
        self.assertEqual(seen, [])
        self.assertFalse(result.session_committed)
        self.assertIsNone(self.bridge.session_receipt('x'))


if __name__ == '__main__':
    unittest.main()
