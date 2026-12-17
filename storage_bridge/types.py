"""Backend-neutral contract. Implementations must preserve execution state."""
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Protocol


class GenerationCancelled(RuntimeError):
    """Cooperative cancellation before the session commit boundary."""


@dataclass
class Generation:
    token_ids: list[int]
    logprobs: list[Any] | None = None
    stopped_on_eos: bool = False


@dataclass
class BridgeResult(Generation):
    cache_source: str = "none"
    reused_tokens: int = 0
    admitted_prefix_tokens: int = 0
    seconds: float = 0.0
    events: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)
    timings: dict[str, float | None] = field(default_factory=dict)
    request_id: str | None = None
    session_committed: bool = False


class Backend(Protocol):
    """State includes all observable KV, positions, offsets and buffer layout.

    `prefill` executes exactly one native prefill block. `generate` performs
    ordinary native greedy decoding and materializes every emitted token in
    state, including EOS. Both methods finish their asynchronous work before
    returning. A pooled state may only be mutated after clone_state.
    """

    identity: dict[str, Any]
    chunk_size: int
    max_context_tokens: int

    def new_state(self) -> Any: ...
    def clone_state(self, state: Any) -> Any: ...
    def offset(self, state: Any) -> int: ...
    def state_bytes(self, state: Any) -> int: ...
    def prefill(self, state: Any, token_ids: list[int]) -> None: ...
    def generate(self, state: Any, token_ids: list[int], max_tokens: int,
                 capture_logprobs: bool = False, *,
                 on_token: Callable[[int, Any], None] | None = None,
                 cancel: Callable[[], bool] | None = None) -> Generation: ...
    def save_state(self, state: Any, path: Path, metadata: dict) -> None: ...
    def load_state(self, path: Path, metadata: dict) -> Any: ...
    def synchronize(self) -> None: ...
    def release_memory(self) -> None: ...
