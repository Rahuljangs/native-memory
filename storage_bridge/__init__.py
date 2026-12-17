"""Lossless persistent execution-state reuse for autoregressive inference.

Importing the core package does not initialize an accelerator. The MLX adapter
is loaded explicitly from storage_bridge.mlx_backend.
"""

from .types import Generation, BridgeResult, GenerationCancelled
from .streaming import StreamingService, TokenEvent, CompletedEvent

__all__ = ["Generation", "BridgeResult", "GenerationCancelled", "StreamingService",
           "TokenEvent", "CompletedEvent"]
