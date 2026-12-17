"""Explicit native cleanup without a process-wide Python cyclic-GC collection.

Only after a request has dropped its KV-list references: synchronize, clear MLX
allocator cache, synchronize. Ordinary native KV lists/layers/arrays have no
Python back-reference cycle. This does not collect unrelated interpreter cycles
and does not establish an OS-memory guarantee; repeated-call allocation evidence
is required before choosing this opt-in policy for a workload.
"""
from __future__ import annotations


def release_refcount(backend):
    import mlx.core as mx
    from storage_bridge.mlx_backend import MLXBackend

    if type(backend) is not MLXBackend:
        raise TypeError("Refcount cleanup requires the ordinary native MLXBackend")
    backend.synchronize()
    mx.clear_cache()
    backend.synchronize()
