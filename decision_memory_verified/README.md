# Explicit verified sessions

`SessionVerifiedMemory` is an opt-in integrity lifecycle for the selected-label
native decision adapter. `activate()` hashes the complete checkpoint once and
holds a read-only descriptor. Queries retain no KV tensors or payload-byte cache
between calls. They validate the descriptor, pathname and canonical database
record, then use the unchanged native loader and suffix readout.

This relies on a **trusted immutable local file** for the activated session.
Stat checks are not a fresh cryptographic byte check. They detect ordinary
replacement, deletion, size changes, modification/change-time changes, and
database metadata/digest changes. They do not establish protection against a
malicious writer, races that evade those checks, hardware corruption with
unchanged metadata, or filesystems that do not provide the assumed local stat
semantics. A retained descriptor pins an inode, not an immutable byte snapshot;
the native loader still opens the checked pathname. Use the original
`SelectedLabelMemory` when each query needs a new payload hash.

```python
from decision_memory_verified import SessionVerifiedMemory

# `backend` is the existing immutable ordinary Qwen3 MLXBackend.
settings = dict(
    backend=backend,
    store_dir="verified_decisions/factory_a/sop_v1",
    disk_budget_bytes=512 * 1024**2,
    tenant_id="factory_a",
    version="sop_v1",
    cleanup_policy="refcount",
)
with SessionVerifiedMemory(**settings) as memory:
    memory.compile("A missing inspection result requires hold.")
    activation = memory.activate()  # Separately costed complete SHA256 scan.
    result = memory.decide("Inspection result is missing. What applies?",
                           ["release", "hold", "retest", "UNKNOWN"])

with SessionVerifiedMemory(**settings) as memory:
    memory.activate()  # Every reopened object needs its own explicit activation.
    result = memory.decide(question, options)
```

Activation returns `ActivationReceipt(snapshot_id, payload_sha256,
verified_bytes, metadata_sha256, file_identity)`. Repeated activation of an
unchanged active object is idempotent. Calling either `decide` or `decide_fresh`
before activation raises `SessionNotActive`; compilation and inspection are
available without activation. Source, model, tenant/version and prompt identity
guards remain enforced. The separately bound session readout identity requires
its own store, and `session_readout_identity()` exposes that expected identity
without loading a model.

Every check binds the full database row except its ordinary LRU access time.
The checked file identity includes device, inode, size, nanosecond change and
modification times, mode and link count. The descriptor and path must both
match. Checks occur before and after native loading and in successful request
execution guards. The native loader still validates embedded metadata, tensor
layout, dtype and positions. Any detected mismatch closes the descriptor and
invalidates the session; subsequent calls fail until explicit close/reopen.
Execution/resource failures can be retried only if the recorded identity still
passes. `close()` releases the descriptor and store lock; it does not unload the
shared model. Use a context manager and serialize access to the shared backend.

Under the explicit immutability assumption, the bytes read by each request are
the bytes verified at activation, so changing the verification schedule does
not change the native numerical computation. Metadata checks alone do not
prove that assumption against arbitrary mutation. Whole-API latency and
allocation behavior still require measurement; activation cost must be reported
separately and amortized over the actual session lifetime.

All selected-head limits remain: 2–26 distinct options, one bounded suffix
forward, zero generated tokens, restricted-label probabilities, unavailable
full-vocabulary mass, and no general correctness or calibration guarantee.
The default explicit cleanup is `refcount`; `standard` remains available and
has its own identity. See `decision_memory_fast/README.md` for that contract.

CPU tests:

```sh
.venv/bin/python -m unittest decision_memory_verified.test_runtime \
  decision_memory_fast.test_runtime tests.test_decision_memory -q
```

The actual-model probe acquires the exclusive GPU lock itself:

```sh
.venv/bin/python decision_memory_verified/native_probe.py --run-native \
  --record decision_models/tacit4b_record.json \
  --output decision_memory_verified/results/tacit4b_native_probe.json
```

It compares always-hashed and activated selected-head outputs with matched
prefixes, checks replay parity and two native mutation failures, and records
100 calls with answer hashes and active MLX allocation samples. These are local
plumbing and allocation checks, not industrial capability or OS-memory proofs.
