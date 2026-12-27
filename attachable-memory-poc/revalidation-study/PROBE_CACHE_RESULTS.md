# Cross-query probe caching narrows the cost claim

The stronger deterministic observation-cache control preserves every original decision but changes the cost comparison. It was designed **after** the main/stress results and frozen before its own calculation; it must remain a separately labeled follow-up. See the [frozen protocol](PROBE_CACHE_PROTOCOL.md) and [raw ledger](evidence/probe-cache/results.json).

On the **60 main queries**, nearest-one acquired **55** unique target probe observations, tuned random-four **81**, full validation in query-nearest order **85**, and full validation in fixed order **125**. All four reused 22 correct procedures, abstained on 38 incompatible queries and recorded zero unsafe reuse in this set. Nearest-one therefore used **35.3% fewer acquisitions than the stronger full-nearest control**, rather than comparing against repeated uncached executions. Full-nearest also performed 360 cache reads; nearest-one performed 60. These are operation counts, not latency measurements.

On the **169 eligible stress queries**, nearest-one acquired **67** observations, tuned random-four **66**, full-nearest **70**, and full-fixed **102**. Nearest-one retained its one unsafe reuse and six unnecessary abstentions. Random/full retained zero unsafe reuse and eleven unnecessary abstentions. Nearest-one reused 67 correct queries versus 62 for random/full, so the result is a risk/coverage tradeoff: it does not show a general acquisition-cost advantage over tuned random. It saved only three acquisitions against full-nearest on this stress set.

Each corpus, strategy and library starts with an empty cache. The order is fixed by the existing selected-policy query ledger. Observations bind exact probe input, procedure/document identity and declared environment, with native record epochs preventing revival after changes and restoration. Failed observations are cached too. Full validation can reject from any already known failed bank observation because its reuse rule requires all six checks to match; a selective strategy cannot consult unselected failures. No downstream failure triggers automatic retirement in this control.

All actual `.nmem` and persisted JSON cache payloads and query receipts matched. Reopening, unrelated writes, relevant environment changes and restoration, source changes, and changed exact probe inputs were exercised on independent persisted copies. Four additional unit tests passed. JSON retains the previous control's ordinary file writes; this is not a crash-durability equivalence or storage-speed comparison. This control supplies observation caching through the existing artifact interface; it does not add a learned layer or establish a unique `.nmem` capability.

The ledger separates several quantities:

- `original_uncached_probe_calls`: the corresponding original report's repeated per-query cost; for both full controls this refers to the original fixed order.
- `uncached_same_order_probe_calls`: analytical replay cost using this control's ordering without cross-query caching.
- `probe_calls`: observations actually consumed as evidence after cached-failure shortcuts.
- `new_probe_calls`: requested observations absent from the cache, equal to the number of unique inserted observation payloads.
- `cache_lookup_calls`, `cache_hits`, and `consumed_cache_hits`: all inspections, successful inspections, and cached observations actually used as evidence. Full pre-reading can inspect cached evidence it never consumes.

For example, main full-nearest has 250 original reported calls, 170 uncached same-order calls, 170 consumed observations, and 85 new acquisitions. Stress full-nearest has 693 original reported calls, 493 uncached same-order calls, 479 consumed observations after shortcuts, and 70 new acquisitions. Mixing these measures would overstate the advantage of the proposed selector.

All target observations came from previously retained real-library receipts; **this control executed no new library calls or models**. Raw grid materialization costs remain separate. Reuse is justified here only by the deliberately deterministic, state-free fixtures and exact bindings. This is not a safe generic cache for stateful, random, time-sensitive or side-effecting tools. The declared environment fingerprint still omits some transitive code/configuration dependencies.

From `revalidation-study`, unit tests run with:

```sh
envs/numpy-old/.venv/bin/python -m unittest -v test_probe_cache_control
```

The committed `probe_cache_control.py freeze` and `run` commands refuse to overwrite their freeze, run protocol or result files. They document the original reproduction sequence; preserve that evidence before preparing a separately versioned rerun. The independent `verify_probe_cache.py` audit checks the retained ledger without executing scientific libraries or models.
