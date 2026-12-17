"""Bounded token delivery with one thread owning the model and checkpoint store.

Create the bridge inside ``factory``: SQLite connections and all backend work
then stay on the owner thread. A stream must be used as a context manager.
Tokens are provisional until a CompletedEvent, or ``stream.result``, confirms
completion. Closing an unfinished stream cancels and waits for cleanup. A
checkpoint commit that has already begun may finish despite cancellation; its
result is retained even when the consumer abandons token delivery.
An error can follow a successful commit: inspect ``SessionCommittedError`` or
reconcile ``SessionCommitUnknown`` using ``service.session_receipt``. The absence
of a result is not, by itself, proof that a session rolled back.
"""
from __future__ import annotations

from dataclasses import dataclass
import queue
import threading
import time
import uuid
from typing import Any, Callable, Iterator

from .types import BridgeResult, GenerationCancelled


@dataclass(frozen=True)
class TokenEvent:
    """A provisional token; seconds is submission-to-production latency."""

    index: int
    token_id: int
    logprobs: Any | None
    seconds: float


@dataclass(frozen=True)
class CompletedEvent:
    """Generation and required checkpoint persistence have completed."""

    result: BridgeResult


class GenerationStream(Iterator[TokenEvent | CompletedEvent]):
    """One request. Use ``with service.stream(...) as request: ...``.

    ``cancel`` requests cooperative cancellation without discarding events.
    ``close`` also abandons pending token delivery and waits for the worker.
    Neither operation interrupts an active GPU kernel or checkpoint commit.
    Use one consumer per stream; cancellation may be requested from any thread.
    """

    def __init__(self, service: StreamingService, arguments: dict[str, Any]):
        self._service = service
        self._arguments = arguments
        self.request_id: str = arguments["request_id"]
        self._tokens: queue.Queue[TokenEvent] = queue.Queue(service.queue_size)
        self._cancelled = threading.Event()
        self._abandoned = threading.Event()
        self._done = threading.Event()
        self._wake = threading.Event()
        self._entered = False
        self._closed = False
        self._terminal_delivered = False
        self._error_delivered = False
        self._error: BaseException | None = None
        self._submitted = 0.0
        self._started = 0.0
        self._delivery_wait = 0.0
        self._first_token: float | None = None
        self._token_count = 0
        self.result: BridgeResult | None = None

    def __enter__(self) -> GenerationStream:
        if self._entered or self._closed:
            raise RuntimeError("A generation stream can only be entered once")
        self._entered = True
        self._service._submit(self)
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        self._close(propagate=exc_type is None)
        return False

    def __iter__(self) -> GenerationStream:
        return self

    def __next__(self) -> TokenEvent | CompletedEvent:
        if not self._entered:
            raise RuntimeError("Use a generation stream inside a with statement")
        if self._closed or self._terminal_delivered:
            raise StopIteration
        while True:
            # Clear before inspecting state so a publication/completion racing
            # either inspection sets the wakeup that the subsequent wait sees.
            self._wake.clear()
            try:
                return self._tokens.get_nowait()
            except queue.Empty:
                if not self._done.is_set():
                    self._wake.wait()
                    continue
                # The worker publishes all tokens before setting done. Check
                # again to cover a publication racing the first queue read.
                try:
                    return self._tokens.get_nowait()
                except queue.Empty:
                    self._terminal_delivered = True
                    if self._error is not None:
                        self._error_delivered = True
                        raise self._error
                    if self.result is None:
                        raise RuntimeError("Worker ended without a result")
                    return CompletedEvent(self.result)

    def cancel(self) -> None:
        """Ask the owner thread to stop before the next safe cancellation point."""
        self._cancelled.set()
        if self._entered:
            self._service._cancel_queued(self)

    def close(self) -> BridgeResult | None:
        """Cancel, discard unread provisional tokens, and wait for settlement.

        Expected cancellation is suppressed. Other worker failures propagate
        unless already delivered by iteration. Inspect the returned result for
        a commit that completed before cancellation could take effect.
        """
        return self._close(propagate=True)

    def _close(self, *, propagate: bool) -> BridgeResult | None:
        if self._closed:
            return self.result
        if threading.current_thread() is self._service._thread:
            raise RuntimeError("The owner thread cannot wait for its own request")
        self._abandoned.set()
        self.cancel()
        if self._entered:
            # A full delivery queue must never prevent cancellation or join.
            while not self._done.wait(0.01):
                self._drain()
            self._drain()
        self._closed = True
        if (propagate and self._error is not None
                and not self._error_delivered
                and not isinstance(self._error, GenerationCancelled)):
            self._error_delivered = True
            raise self._error
        return self.result

    def _drain(self) -> None:
        while True:
            try:
                self._tokens.get_nowait()
            except queue.Empty:
                return

    def _publish(self, token_id: int, logprobs: Any | None) -> None:
        if self._cancelled.is_set():
            raise GenerationCancelled("Generation cancelled before token delivery")
        produced = time.perf_counter()
        if self._first_token is None:
            self._first_token = produced
        event = TokenEvent(self._token_count, token_id, logprobs,
                           produced - self._submitted)
        self._token_count += 1
        tick = time.perf_counter()
        try:
            while True:
                if self._cancelled.is_set() or self._abandoned.is_set():
                    raise GenerationCancelled("Generation cancelled during token delivery")
                try:
                    self._tokens.put(event, timeout=0.01)
                    self._wake.set()
                    return
                except queue.Full:
                    pass
        finally:
            self._delivery_wait += time.perf_counter() - tick

    def _finish(self, result: BridgeResult | None,
                error: BaseException | None) -> None:
        if result is not None:
            result.timings.update({
                "service_queue_wait": self._started - self._submitted,
                "delivery_wait": self._delivery_wait,
                "service_ttft": (None if self._first_token is None
                                 else self._first_token - self._submitted),
                "service_total": time.perf_counter() - self._submitted,
            })
        self.result = result
        self._error = error
        self._done.set()
        self._wake.set()


class _OwnerCommand:
    def __init__(self, operation: Callable[[Any], Any]):
        self.operation = operation
        self.done = threading.Event()
        self.result: Any = None
        self.error: BaseException | None = None


class StreamingService:
    """Serialize requests through a bridge constructed on its owner thread.

    Only the token delivery queue is bounded; each consumer must promptly close
    abandoned streams. A slow consumer applies backpressure to generation and
    consequently to later requests. ``delivery_wait`` measures time publishing
    tokens (including queue backpressure), separate from ``service_queue_wait``.
    These service timings overlap engine timings and must not be added to them.
    ``service_ttft`` ends when the first token is produced for delivery, and
    ``service_total`` ends after engine cleanup and required persistence. They
    do not include scheduling delay before the consumer reads an event.
    """

    def __init__(self, factory: Callable[[], Any], queue_size: int = 8):
        if not callable(factory):
            raise TypeError("factory must construct a bridge on the owner thread")
        if type(queue_size) is not int or queue_size < 1:
            raise ValueError("queue_size must be a positive integer")
        self.queue_size = queue_size
        self._factory = factory
        self._jobs: queue.Queue[GenerationStream | _OwnerCommand | None] = queue.Queue()
        self._lock = threading.Lock()
        self._pending: set[GenerationStream] = set()
        self._ready = threading.Event()
        self._closed = False
        self._startup_error: BaseException | None = None
        self._close_error: BaseException | None = None
        self._thread = threading.Thread(target=self._run,
                                        name="storage-bridge-owner", daemon=True)
        self._thread.start()
        self._ready.wait()
        if self._startup_error is not None:
            self._thread.join()
            self._closed = True
            raise self._startup_error

    def __enter__(self) -> StreamingService:
        if self._closed:
            raise RuntimeError("Streaming service is closed")
        return self

    def __exit__(self, exc_type, exc_value, traceback) -> bool:
        try:
            self.close()
        except BaseException:
            if exc_type is None:
                raise
        return False

    def stream(self, token_ids: list[int], max_tokens: int = 32, *,
               session_id: str | None = None, capture_logprobs: bool = False,
               request_id: str | None = None) -> GenerationStream:
        """Prepare a request; entering its context submits it to the worker."""
        if self._closed:
            raise RuntimeError("Streaming service is closed")
        return GenerationStream(self, {
            "token_ids": list(token_ids), "max_tokens": max_tokens,
            "session_id": session_id, "capture_logprobs": capture_logprobs,
            "request_id": uuid.uuid4().hex if request_id is None else request_id,
        })

    def generate(self, token_ids: list[int], max_tokens: int = 32, *,
                 session_id: str | None = None, capture_logprobs: bool = False,
                 request_id: str | None = None) -> BridgeResult:
        """Buffered convenience method using the same serial delivery path."""
        with self.stream(token_ids, max_tokens, session_id=session_id,
                         capture_logprobs=capture_logprobs,
                         request_id=request_id) as request:
            for event in request:
                if isinstance(event, CompletedEvent):
                    return event.result
        raise RuntimeError("Stream ended without a completion event")

    def _submit(self, request: GenerationStream) -> None:
        with self._lock:
            if self._closed:
                # Make failed __enter__ safe to close without waiting forever.
                request._finish(None, RuntimeError("Streaming service is closed"))
                raise RuntimeError("Streaming service is closed")
            request._submitted = time.perf_counter()
            self._pending.add(request)
            self._jobs.put(request)

    def _cancel_queued(self, request: GenerationStream) -> None:
        with self._lock:
            if request._started == 0 and not request._done.is_set():
                # Claiming a job and cancelling a queued job use this same
                # lock. A queued cancellation need not wait for an unrelated
                # active consumer to drain its full token queue.
                request._finish(None, GenerationCancelled("Request cancelled before execution"))
                self._pending.discard(request)

    def session_receipt(self, session_id: str) -> dict[str, Any] | None:
        """Read the latest durable completion receipt on the owner thread.

        This is serialized after previously submitted requests, so it can also
        settle uncertainty when a consumer lost the final completion event.
        It waits for an active stream; consume or close that stream first.
        """
        if threading.current_thread() is self._thread:
            raise RuntimeError("The owner thread cannot wait for its own command")
        command = _OwnerCommand(lambda bridge: bridge.session_receipt(session_id))
        with self._lock:
            if self._closed:
                raise RuntimeError("Streaming service is closed")
            self._jobs.put(command)
        command.done.wait()
        if command.error is not None:
            raise command.error
        return command.result

    def close(self) -> None:
        if threading.current_thread() is self._thread:
            raise RuntimeError("The owner thread cannot close its own service")
        with self._lock:
            if not self._closed:
                self._closed = True
                for request in list(self._pending):
                    request._cancelled.set()
                    request._abandoned.set()
                    if request._started == 0 and not request._done.is_set():
                        request._finish(None, GenerationCancelled("Request cancelled before execution"))
                        self._pending.discard(request)
                self._jobs.put(None)
        self._thread.join()
        if self._close_error is not None:
            raise self._close_error

    def _run(self) -> None:
        try:
            bridge = self._factory()
        except BaseException as error:
            self._startup_error = error
            self._ready.set()
            return
        self._ready.set()
        try:
            while True:
                request = self._jobs.get()
                if request is None:
                    break
                if isinstance(request, _OwnerCommand):
                    try:
                        request.result = request.operation(bridge)
                    except BaseException as error:
                        request.error = error
                    finally:
                        request.done.set()
                    continue
                with self._lock:
                    if request._done.is_set():
                        self._pending.discard(request)
                        continue
                    request._started = time.perf_counter()
                result, error = None, None
                try:
                    if request._cancelled.is_set():
                        raise GenerationCancelled("Request cancelled before execution")
                    result = bridge.generate(**request._arguments,
                                             on_token=request._publish,
                                             cancel=request._cancelled.is_set)
                except BaseException as failure:
                    error = failure
                finally:
                    request._finish(result, error)
                    with self._lock:
                        self._pending.discard(request)
        finally:
            try:
                bridge.close()
            except BaseException as error:
                self._close_error = error
