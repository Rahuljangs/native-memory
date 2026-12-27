# `.nmem` procedure revalidation study

This extension keeps `.nmem` as the durable unit: the file holds saved procedure source, old successful probe results, observed environment bindings and scoped validation receipts. A host can close/reopen the file, reuse retained evidence for the same query, and expire it when a declared dependency or procedure changes. It uses the existing SQLite `.nmem` format; no tensor format, model training or model-weight changes are required.

Two separate experiments test the integration. [Standard tool calling](INTERFACE.md) replaces the earlier finite tool notation with JSON Schema and a uniform `tool`/`arguments` envelope, then compares ordinary and genuinely constrained local decoding. [Real-library revalidation](LIBRARY_LAB.md) executes saved Python procedures against actual NumPy, pandas and Pydantic upgrades. The latter uses a deterministic selector; it does not claim an LLM autonomously generated probes or repairs.

The [combined results](RESULTS.md) report both local models, the real-library study, the shared-probe-cache control and the negative findings. [Machine-readable analysis](evidence/analysis.json) binds every consumed evidence file by hash. The interface experiment reuses previously evaluated synthetic tasks after observing their failures; it is an interface ablation, not a fresh confirmatory test.

## What the runtime adds

`attachable_memory.revalidation.ProcedureMemory` wraps the existing `MemoryFile` API. Its lifecycle is `set_environment → install → capture → lookup/record`. The host supplies current fingerprints, trusted procedure documents and paid probe observations. The library does not execute stored code or automatically discover every dependency.

A stored receipt binds the procedure/document (including the old probe bank), declared environment, validator version and exact query scope. Accepted probe outputs must match old successful outputs. Failed receipts remain failed across reopen. Relevant changes expire evidence; unrelated writes preserve it. Stale writers cannot publish a receipt against a changed snapshot. Evidence remains a disposable artifact and can be evicted by the shared artifact retention policy; zero-probe repeat hits depend on retention.

```python
from attachable_memory import MemoryFile
from attachable_memory.revalidation import ProcedureMemory, digest

# The host supplies these values from its own execution/runtime boundary.
with MemoryFile("project.nmem") as file:
    memory = ProcedureMemory(file)
    memory.set_environment("pydantic", current_environment_fingerprint)
    memory.install("parse-record", source_and_old_probe_bank, ["pydantic"])
    ticket = memory.capture(
        "parse-record",
        input_scope={"input_sha256": digest(current_input)},
        validator="host-validation-policy-v1",
    )
    evidence = memory.lookup(ticket)
    if evidence is None:
        evidence = memory.record(ticket, host_selected_probe_observations)
    reuse_permitted_by_host_policy = evidence["reuse"]
```

This is a host integration sketch; the named host values must be supplied. A successful receipt means the recorded checks matched in that scope, **not** that all possible inputs are compatible. The measured numerical-neighbor policy misses an integral-versus-fractional distinction in the separate stress test.

## Standardized tool-call findings

The same JSON Schema interface was tested with ordinary greedy generation and finite constrained decoding. In the component-filtered memory policy, constraints improve Qwen3-14B from **26/36 to 32/36**, but reduce Tacit-4B from **35/36 to 26/36**. Tacit's unchecked-memory policy also falls from 31/36 to 19/36. Constraints eliminate exposed-schema violations by construction; they can still alter choices and increase semantic errors. Both models use Qwen3 architecture, and the cases were previously observed. These results do not support a universal accuracy improvement.

![Verified tool-interface outcomes](interface-figures/interface-outcomes.svg)

## Verified CPU findings

On 60 directed downstream inputs (30 procedures; three library families), raw reuse is correct on 22 and fails on 38. Selective replay preserves the 22 correct reuses and refuses the other 38, using **60 validation probes versus 170 for full replay in the same nearest-input order**. This is a 64.7% reduction under **per-query accounting without shared probe caching**, not the strongest amortized cost comparison. Full replay in original bank order costs 250; independently tuned random costs 162 with the same decisions. Refused tasks are not completed tasks.

A separate, explicitly post-result stress test generates 240 numeric perturbation attempts, yielding 172 unique candidates and **169 old-valid inputs across 25 procedures**. The unchanged selective policy produces **67 correct reuses, one unsafe reuse, 95 appropriate refusals and six unnecessary refusals**, with 169 probes. Original-bank-order full replay produces 62 correct reuses, no unsafe reuse and eleven unnecessary refusals, with 693 probes. [Stress protocol](STRESS_PROTOCOL.md) and [raw results](evidence/stress/results.json) preserve the failure and eligibility exclusions. Do not merge these denominators with the main60.

The stronger [cross-query probe-cache control](PROBE_CACHE_RESULTS.md), added and frozen after the primary result, reduces the main comparison to **55 new observations versus 85 for full nearest-order validation (35.3% fewer)**. On stress, selective uses **67**, full nearest-order **70**, and tuned random **66**. Selective retains one unsafe reuse while full/random retain zero; its five additional correct reuses trade off against that risk. All decisions remain unchanged. Cache lookups and new target observations are separate costs, and these deterministic fixtures do not establish a safe generic cache for stateful tools.

Matched JSON yields identical receipt bytes and decisions. Actual [SEPM and LangGraph controls](EXISTING_CONTROLS.md) each match `.nmem` on 540 lifecycle comparisons. These are storage/applicability controls with identical host-provided evidence, not independent full-system learning evaluations. The file representation does not create the observed selection advantage.

See the [policy protocol](POLICY_PROTOCOL.md), [independent review](POLICY_REVIEW.md), [primary sources and novelty boundaries](SOURCES.md), and [paper assessment](RESEARCH_ASSESSMENT.md). The [combined result report](RESULTS.md) includes the complete interface results and recorded model receipts.

![Verified shared probe cache control](probe-cache-figures/probe-cache-control.svg)

The original per-query accounting remains below; it excludes cross-query probe reuse.

![Verified procedure outcomes and validation costs](figures/revalidation-overview.svg)

## Offline verification

From `attachable-memory-poc`, with Python3.12:

```sh
PYTHONPATH=src python3.12 -S -m unittest discover -s tests -v
PYTHONPATH=src python3.12 -S -m unittest discover -s revalidation-study -p 'test_*.py' -v
python3.12 -S revalidation-study/verify_library_receipts.py revalidation-study/evidence/old-grid
python3.12 -S revalidation-study/verify_library_receipts.py revalidation-study/evidence/target-grid
python3.12 -S revalidation-study/verify_selection.py --check-current-sources --output /tmp/nmem-selection-audit.json
python3.12 -S revalidation-study/verify_stress.py --check-current-sources --output /tmp/nmem-stress-audit.json
python3.12 -S revalidation-study/verify_probe_cache.py --check-current-sources --output /tmp/nmem-probe-cache-audit.json
python3.12 -S revalidation-study/replay_frozen_selection.py --output /tmp/nmem-frozen-replay.json
python3.12 -S revalidation-study/verify_interface.py --run revalidation-study/evidence/interface-qwen-heldout --run revalidation-study/evidence/interface-tacit-heldout --output /tmp/nmem-interface-heldout-audit.json
python3.12 -S revalidation-study/build_results_report.py --check
python3.12 -S revalidation-study/plot_interface.py --check
```

These commands verify retained evidence and replay selector/storage decisions; they do not rerun scientific libraries or models. [Library setup/reproduction](LIBRARY_LAB.md) uses six separate pinned environments. MLX runs use the existing local model configuration and shared GPU lock, refuse output replacement, and write their source/protocol hashes before inference. Both decoder modes receive the same public schema, action availability and three-call budget. Rejected calls consume budget.

## Evidence preservation

The original transfer study remains unchanged. All new work is in this directory plus the small receipt module/tests. A review after the first selector run found a real API bug on malformed accepted observations lacking a result field. Both native and JSON APIs now reject that case. The original sources were archived byte-exact before hardening; every actual recorded probe has a complete result field. [Frozen replay](evidence/frozen-selection-replay.json) reproduces all 840 primary/curve rows byte-for-byte from those sources. Original receipts and freeze records were not rewritten.

Declared fingerprints in this experiment bind package versions/Python/platform, not all transitive binaries or configuration. Cases were authored from known migration docs; families are held out from policy calibration, not from human knowledge. Exact inputs are distinct, but repeated probes/conditions are not independent samples. Three library clusters, bounded synthetic tool calls and prewritten repairs are pilot evidence, not proof of broad safety, novelty or publication readiness.
