"""CPU tests for owner-thread delivery, cancellation, and bounded queues."""
import copy
import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from storage_bridge.engine import StateBridge, SessionCommittedError, SessionCommitUnknown
from storage_bridge.streaming import CompletedEvent, StreamingService, TokenEvent
from storage_bridge.types import BridgeResult, Generation, GenerationCancelled


class StreamingBackend:
    chunk_size = 4
    max_context_tokens = 1000
    identity = {"model": "streaming-test", "chunk": 4}

    def __init__(self):
        self.owner = threading.get_ident()
        self.pause = threading.Event()
        self.paused = threading.Event()
        self.release = threading.Event()
        self.second_token = threading.Event()
        self.generated = 0
        self.generations = 0

    def check_owner(self):
        if threading.get_ident() != self.owner:
            raise AssertionError("Backend called outside its owner thread")

    def new_state(self):
        self.check_owner()
        return {"tokens": [], "blocks": []}

    def clone_state(self, state):
        self.check_owner()
        return copy.deepcopy(state)

    def offset(self, state):
        self.check_owner()
        return len(state["tokens"])

    def state_bytes(self, state):
        self.check_owner()
        return 8 * len(state["tokens"])

    def prefill(self, state, token_ids):
        self.check_owner()
        state["tokens"].extend(token_ids)
        state["blocks"].append(len(token_ids))

    def generate(self, state, token_ids, max_tokens, capture_logprobs=False,
                 *, on_token=None, cancel=None):
        self.check_owner()
        self.generations += 1
        self.generated = 0
        ids = list(token_ids)
        while len(ids) > 1:
            n = min(len(ids) - 1, self.chunk_size)
            self.prefill(state, ids[:n])
            ids = ids[n:]
        self.prefill(state, ids)
        output, logprobs = [], []
        for index in range(max_tokens):
            if cancel is not None and cancel():
                raise GenerationCancelled("Fake backend cancelled")
            token = (sum(state["tokens"]) + sum(state["blocks"])) % 101
            probabilities = (token, tuple(state["blocks"]))
            output.append(token)
            logprobs.append(probabilities)
            self.prefill(state, [token])
            self.generated += 1
            if index == 1:
                self.second_token.set()
            if on_token is not None:
                on_token(token, probabilities if capture_logprobs else None)
            if self.pause.is_set() and index == 0:
                self.paused.set()
                if not self.release.wait(3):
                    raise RuntimeError("Test did not release paused generation")
        return Generation(output, logprobs if capture_logprobs else None)

    def save_state(self, state, path, metadata):
        self.check_owner()
        Path(path).write_text(json.dumps({"state": state, "metadata": metadata}))

    def load_state(self, path, metadata):
        self.check_owner()
        saved = json.loads(Path(path).read_text())
        if saved["metadata"] != metadata:
            raise ValueError("Metadata mismatch")
        return saved["state"]

    def synchronize(self):
        self.check_owner()

    def release_memory(self):
        self.check_owner()


class StreamingTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.backends = []
        self.services = []

    def tearDown(self):
        for backend in self.backends:
            backend.release.set()
        for service in self.services:
            service.close()
        self.tmp.cleanup()

    def service(self, queue_size=8, ram_budget=0):
        directory = Path(self.tmp.name) / str(len(self.services))

        def factory():
            backend = StreamingBackend()
            self.backends.append(backend)
            return StateBridge(backend, directory, 1_000_000, ram_budget)

        service = StreamingService(factory, queue_size)
        self.services.append(service)
        return service, self.backends[-1]

    def test_tokens_completion_and_buffered_convenience_match(self):
        service, backend = self.service()
        prompt = list(range(9))
        with service.stream(prompt, 5, capture_logprobs=True,
                            request_id="stream-one") as request:
            events = list(request)
        tokens = [event for event in events if isinstance(event, TokenEvent)]
        self.assertEqual(len(tokens), 5)
        self.assertIsInstance(events[-1], CompletedEvent)
        result = events[-1].result
        self.assertIs(request.result, result)
        self.assertEqual([event.index for event in tokens], list(range(5)))
        self.assertEqual([event.token_id for event in tokens], result.token_ids)
        self.assertEqual([event.logprobs for event in tokens], result.logprobs)
        self.assertLessEqual(tokens[0].seconds, result.timings["service_total"])
        self.assertEqual(tokens[0].seconds, result.timings["service_ttft"])
        self.assertGreaterEqual(result.timings["service_queue_wait"], 0)
        self.assertGreaterEqual(result.timings["delivery_wait"], 0)
        self.assertNotEqual(backend.owner, threading.get_ident())
        buffered = service.generate(prompt, 5, capture_logprobs=True)
        self.assertEqual(buffered.token_ids, result.token_ids)
        self.assertEqual(buffered.logprobs, result.logprobs)
        self.assertEqual(buffered.cache_source, "disk_prefix")

    def test_zero_tokens_completes_without_backend_generation(self):
        service, backend = self.service()
        with service.stream([1, 2], 0) as request:
            events = list(request)
        self.assertEqual(len(events), 1)
        self.assertIsInstance(events[0], CompletedEvent)
        self.assertEqual(events[0].result.token_ids, [])
        self.assertIsNone(events[0].result.timings["service_ttft"])
        self.assertEqual(backend.generations, 0)

    def test_cancellation_preserves_prior_session_in_ram_and_disk(self):
        for ram_budget in (0, 10_000):
            with self.subTest(ram_budget=ram_budget):
                service, backend = self.service(ram_budget=ram_budget)
                prompt = list(range(9))
                initial = service.generate(prompt, 3, session_id="conversation")
                continuation = prompt + initial.token_ids + [33, 44]
                backend.pause.set()
                with service.stream(continuation, 5,
                                    session_id="conversation") as request:
                    self.assertIsInstance(next(request), TokenEvent)
                    self.assertTrue(backend.paused.wait(1))
                    request.cancel()
                    backend.release.set()
                    with self.assertRaises(GenerationCancelled):
                        list(request)
                self.assertIsNone(request.result)
                backend.pause.clear()
                # The same full input must still extend the *prior* durable
                # session; a partially committed cancellation would reject it.
                resumed = service.generate(continuation, 5,
                                           session_id="conversation")
                self.assertEqual(resumed.reused_tokens, len(prompt) + 3)
                self.assertTrue(resumed.session_committed)

    def test_queued_cancellation_does_not_call_backend(self):
        service, backend = self.service()
        backend.pause.set()
        with service.stream([1, 2], 3) as first:
            self.assertIsInstance(next(first), TokenEvent)
            self.assertTrue(backend.paused.wait(1))
            with service.stream([3, 4], 3) as second:
                second.cancel()
                backend.release.set()
                list(first)
                with self.assertRaises(GenerationCancelled):
                    list(second)
        self.assertEqual(backend.generations, 1)

    def test_early_exit_unblocks_a_full_delivery_queue(self):
        service, backend = self.service(queue_size=1)
        with service.stream([1, 2], 20) as request:
            self.assertTrue(backend.second_token.wait(1))
            # The first token fills the queue; publication of the second waits.
            self.assertEqual(backend.generated, 2)
        self.assertIsNone(request.result)
        self.assertTrue(request._done.is_set())
        self.assertLess(backend.generated, 20)
        self.assertEqual(len(service.generate([5], 2).token_ids), 2)

    def test_closing_queued_request_does_not_wait_for_blocked_consumer(self):
        service, backend = self.service(queue_size=1)
        with service.stream([1], 20) as first:
            self.assertTrue(backend.second_token.wait(1))
            second = service.stream([2], 20).__enter__()
            closed = threading.Event()

            def close_queued():
                second.close()
                closed.set()

            closer = threading.Thread(target=close_queued, daemon=True)
            closer.start()
            try:
                self.assertTrue(closed.wait(1), "Queued cancellation waited for active consumer")
                self.assertFalse(first._done.is_set())
                self.assertEqual(backend.generations, 1)
                self.assertEqual(backend.generated, 2)
            finally:
                first.close()
                closer.join(1)
        self.assertTrue(second._done.is_set())

    def test_backpressure_time_is_reported_separately(self):
        service, backend = self.service(queue_size=1)
        with service.stream([1, 2], 5) as request:
            self.assertTrue(backend.second_token.wait(1))
            time.sleep(0.04)
            result = list(request)[-1].result
        self.assertGreaterEqual(result.timings["delivery_wait"], 0.03)
        self.assertGreaterEqual(result.timings["service_total"],
                                result.timings["delivery_wait"])

    def test_consumer_exception_cancels_and_service_remains_usable(self):
        service, backend = self.service(queue_size=1)
        with self.assertRaisesRegex(ValueError, "consumer failed"):
            with service.stream([1], 30) as request:
                next(request)
                raise ValueError("consumer failed")
        self.assertTrue(request._done.is_set())
        self.assertEqual(len(service.generate([5], 2).token_ids), 2)

    def test_factory_failure_surfaces_without_leaking_worker(self):
        workers = {thread.ident for thread in threading.enumerate()}

        def factory():
            raise OSError("factory failure")

        with self.assertRaisesRegex(OSError, "factory failure"):
            StreamingService(factory)
        self.assertEqual(workers, {thread.ident for thread in threading.enumerate()})

    def test_service_close_cancels_full_queue_and_pending_request(self):
        service, backend = self.service(queue_size=1)
        first = service.stream([1], 30).__enter__()
        second = service.stream([2], 30).__enter__()
        self.assertTrue(backend.second_token.wait(1))
        service.close()
        self.assertTrue(first._done.is_set())
        self.assertTrue(second._done.is_set())
        self.assertFalse(service._thread.is_alive())
        self.assertEqual(backend.generations, 1)
        first.close()
        second.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            service.generate([3], 2)

    def test_request_snapshot_and_context_requirement(self):
        service, _ = self.service()
        prompt = [1, 2, 3]
        request = service.stream(prompt, 2)
        prompt[:] = [99]
        with self.assertRaisesRegex(RuntimeError, "with statement"):
            next(request)
        with request:
            result = list(request)[-1].result
        expected = service.generate([1, 2, 3], 2)
        self.assertEqual(result.token_ids, expected.token_ids)
        with self.assertRaisesRegex(RuntimeError, "once"):
            request.__enter__()

    def test_commit_wins_cancellation_race_and_result_is_retained(self):
        committed = threading.Event()
        finish = threading.Event()

        class CommittingBridge:
            def generate(self, *, on_token, cancel, **kwargs):
                on_token(10, None)
                committed.set()
                if not finish.wait(3):
                    raise RuntimeError("Test did not release commit")
                return BridgeResult([10], session_committed=True,
                                    request_id=kwargs["request_id"])

            def close(self):
                pass

        with StreamingService(CommittingBridge, queue_size=1) as service:
            with service.stream([1], 1, session_id="session",
                                request_id="committed") as request:
                self.assertTrue(committed.wait(1))
                request.cancel()
                finish.set()
            self.assertIsNotNone(request.result)
            self.assertTrue(request.result.session_committed)
            self.assertEqual(request.result.request_id, "committed")

    def test_worker_errors_propagate_without_masking_consumer_error(self):
        class FailingBridge:
            def generate(self, **kwargs):
                raise OSError("write failed")

            def close(self):
                pass

        with StreamingService(FailingBridge) as service:
            with self.assertRaisesRegex(OSError, "write failed"):
                service.generate([1], 1)
            with self.assertRaisesRegex(OSError, "write failed"):
                with service.stream([1], 1) as request:
                    self.assertTrue(request._done.wait(1))
            with self.assertRaisesRegex(ValueError, "consumer failed"):
                with service.stream([1], 1) as request:
                    self.assertTrue(request._done.wait(1))
                    raise ValueError("consumer failed")

    def test_session_receipt_runs_on_owner_and_survives_lost_event(self):
        service, _ = self.service()
        with service.stream([1, 2, 3], 2, session_id="receipt-session",
                            request_id="receipt-request") as request:
            # Simulate losing the final delivery after persistence completed.
            self.assertTrue(request._done.wait(1))
        receipt = service.session_receipt("receipt-session")
        self.assertEqual(receipt["request_id"], "receipt-request")
        self.assertTrue(request.result.session_committed)
        self.assertEqual(receipt["output_token_ids"], request.result.token_ids)
        self.assertIsNone(service.session_receipt("unknown-session"))
        service.close()
        with self.assertRaisesRegex(RuntimeError, "closed"):
            service.session_receipt("receipt-session")

    def test_commit_status_errors_pass_through_service(self):
        receipt = {"request_id": "committed", "token_ids": [42]}

        class CommitErrorBridge:
            def generate(self, **kwargs):
                if kwargs["request_id"] == "committed":
                    raise SessionCommittedError("committed", receipt)
                raise SessionCommitUnknown("uncertain")

            def session_receipt(self, session_id):
                return receipt

            def close(self):
                pass

        with StreamingService(CommitErrorBridge) as service:
            with self.assertRaises(SessionCommittedError) as failure:
                service.generate([1], 1, request_id="committed")
            self.assertTrue(failure.exception.session_committed)
            self.assertEqual(failure.exception.receipt, receipt)
            with self.assertRaises(SessionCommitUnknown) as failure:
                service.generate([1], 1, request_id="uncertain")
            self.assertEqual(failure.exception.request_id, "uncertain")
            self.assertEqual(service.session_receipt("session"), receipt)

    def test_request_identity_is_available_before_submission(self):
        service, _ = self.service()
        first = service.stream([1], 1)
        second = service.stream([1], 1)
        self.assertIsInstance(first.request_id, str)
        self.assertTrue(first.request_id)
        self.assertNotEqual(first.request_id, second.request_id)
        with first:
            result = list(first)[-1].result
        self.assertEqual(result.request_id, first.request_id)
        explicit = service.stream([1], 1, request_id="known-request")
        self.assertEqual(explicit.request_id, "known-request")

    def test_invalid_queue_sizes_are_rejected(self):
        for size in (0, -1, True, 0.5):
            with self.subTest(size=size), self.assertRaises(ValueError):
                StreamingService(lambda: None, queue_size=size)


if __name__ == "__main__":
    unittest.main()
