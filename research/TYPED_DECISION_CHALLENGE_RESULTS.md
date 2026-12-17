# Harder memory decisions: accuracy and latency optimization

**Completed on the local M4 Pro with 48 GiB unified memory, using unchanged BF16 Tacit-4B weights.**

The development-selected pipeline scored **62/96 (64.6%)** on the harder held-out set, versus **40/96 (41.7%)** for the original disk-native reader. The same-model no-memory fast control scored **27/96 (28.1%)**. These are synthetic structured-record tasks, not industrial validation.

**The accuracy gain is uneven:** ordinary/default-state queries improved from **27/60 (45.0%)** to **55/60 (91.7%)**, while counterfactual queries regressed from **13/36 (36.1%)** to **7/36 (19.4%)**. The pipeline remains opt-in; this result does not justify replacing the original reader for every question.

Mean isolated warm API latency was **189.9 ms** for the selected pipeline, **223.8 ms** for the original reader and **218.8 ms** for the fast no-memory control. The selected pipeline's mean time was **0.868×** that no-memory control (-28.9 ms). That is **15.1% less elapsed time** than the original reader. Its activation checksum cost is separate; its trusted immutable-file contract differs from hashing every request. The no-memory control computes its shared 45-token prompt prefix afresh; a hot-prefix no-memory server was not measured.

## What was built

1. A 144-case suite spanning directed records, inventory sums, exact unit thresholds, access exceptions, temporal intervals and fictional inherited attributes. Inputs use tables, JSON and record prose.
2. A query-independent compiler that preserves source history and optionally adds provenance-backed default-state facts. It uses no question, answer options or scoring oracle.
3. A selected-label vocabulary head and cleanup path that avoid unused vocabulary scoring and a forced full Python cyclic-GC sweep on every request.
4. Explicitly activated native-memory sessions that verify bytes once and then check pinned file/database identity, retaining no KV or payload-byte cache.

The compiler performs symbolic work before the model is queried. This is an engineering improvement to the memory pipeline; it is not a newly trained foundation model or evidence that the neural model learned new reasoning skills.

## Development selection, locked before held-out inference

There are 48 development cases and 96 held-out cases, one memory per schema in each split. Identifiers, wording and number ranges differ; the held-out split adds harder compositions. The six schemas themselves are shared. Each split has exactly 25% UNKNOWN answers, with correct option positions balanced within both answerability groups.

| Candidate | Development correct | Mean NLL | Mean prefix tokens |
|---|---:|---:|---:|
| baseline | 23/48 | 1.2120 | 515.2 |
| raw_input | 23/48 | 1.2120 | 515.2 |
| raw_sorted | 21/48 | 1.4159 | 515.2 |
| canonical_input | 18/48 | 1.2164 | 578.8 |
| canonical_sorted | 20/48 | 1.3005 | 578.8 |
| materialized_input | 40/48 | 0.4416 | 876.0 |
| materialized_sorted | 41/48 | 0.4715 | 876.0 |

The frozen criterion selected **`materialized_sorted`**: most correct development answers, then lower NLL, then shorter prefix, then a deterministic name tie break. The original reader was eligible. No held-out result was used to change this selection.

## Held-out accuracy and latency

| Condition | Correct | NLL | Mean / p95 warm API time | Mean peak MLX allocation |
|---|---:|---:|---:|---:|
| Original raw-memory reader | 40/96 (41.7%) | 1.2582 | 223.8 / 291.1 ms | 7.672 GiB |
| Raw + selected-label head | 40/96 (41.7%) | 1.2582 | 220.1 / 280.8 ms | 7.672 GiB |
| Raw + selected head + refcount cleanup | 40/96 (41.7%) | 1.2582 | 207.9 / 266.1 ms | 7.672 GiB |
| Selected compiled-memory pipeline | 62/96 (64.6%) | 0.9915 | 189.9 / 250.6 ms | 7.756 GiB |
| Same pipeline, SHA256 on every query | 62/96 (64.6%) | 0.9915 | 235.3 / 294.9 ms | 7.756 GiB |
| No memory, original runtime | 27/96 (28.1%) | 2.0262 | 233.9 / 274.6 ms | 7.617 GiB |
| No memory, selected head + refcount cleanup | 27/96 (28.1%) | 2.0262 | 218.8 / 261.3 ms | 7.617 GiB |

The fresh full-context control using the selected memory representation scored **62/96 (64.6%)**. It is an accuracy control here; it is not a timed speedup baseline.

Paired correctness: **34** cases became correct, **12** became incorrect, **28** were correct under both, and **22** were wrong under both.

| Data family | Original correct | Optimized correct | No-memory fast correct | Mean ms: original / optimized / no-memory fast |
|---|---:|---:|---:|---:|
| access | 7/16 | 11/16 | 5/16 | 212.7 / 178.0 / 216.2 |
| bio | 6/16 | 12/16 | 4/16 | 255.3 / 231.7 / 228.0 |
| graph | 7/16 | 11/16 | 4/16 | 185.2 / 154.4 / 205.6 |
| inventory | 4/16 | 7/16 | 4/16 | 223.2 / 181.4 / 221.1 |
| temporal | 7/16 | 9/16 | 3/16 | 246.4 / 214.0 / 222.2 |
| threshold | 9/16 | 12/16 | 7/16 | 219.7 / 179.8 / 219.6 |

On answerable questions, optimized memory recovered **40/72 (55.6%)**, versus **29/72 (40.3%)** originally and **4/72 (5.6%)** without memory. On UNKNOWN cases it scored **22/24 (91.7%)**. The full per-category breakdown and every incorrect answer are retained in the audit.

There are only **six held-out source memories**, with 16 correlated questions each. Neither the 96 questions nor repeated option orders are independent customer datasets. No statistical population guarantee is inferred from these percentages.

## Latency attribution and activation cost

Original → selected head changed the mean by **-3.7 ms**; selected head → refcount cleanup changed it by **-12.2 ms**. For identical selected memory and inference, activated verification changed it by **-45.4 ms** relative to rehashing the full snapshot on every query. These are measured API contrasts; they are not an additive decomposition of every GPU or filesystem cost.

With per-query SHA256 retained, the selected-memory pipeline took **235.3 ms**, versus **223.8 ms** originally. The overall speed improvement therefore depends on the activated-session integrity contract in this workload; selected-row projection alone is a small saving.

Timing includes query guards, native-state restore, the suffix forward, label scoring and API cleanup. Model loading, compilation, explicit activation, offline oracle scoring/audit and the caller reset between samples are excluded. The two mirrored orders cover every held-out case; all timed numerical outputs match their evaluation references. This is isolated serial warm API latency, not concurrent serving throughput or cold-storage latency.

| Held-out memory | Raw / selected prefix tokens | Selected snapshot | Compiler CPU time | Native compile + save | Activation checksum |
|---|---:|---:|---:|---:|---:|
| graph | 477 / 934 | 131.4 MiB | 0.23 ms | 1.161 s | 55.8 ms |
| inventory | 536 / 695 | 97.8 MiB | 0.19 ms | 0.864 s | 42.6 ms |
| threshold | 647 / 922 | 129.7 MiB | 0.24 ms | 1.154 s | 56.4 ms |
| access | 593 / 959 | 134.9 MiB | 0.25 ms | 1.173 s | 57.4 ms |
| temporal | 427 / 689 | 96.9 MiB | 0.16 ms | 0.874 s | 42.1 ms |
| bio | 518 / 1263 | 177.7 MiB | 0.28 ms | 1.590 s | 75.2 ms |

Across this mixed query workload, average activation was **54.9 ms** and mean rehash saving was **45.4 ms/query**. Their ratio is **1.21 queries**; this is an aggregate warm-run amortization estimate, not a per-memory guarantee. Compilation and store opening are separate additional setup costs.

Materialized memory retains the ledger and adds default-state facts, so it can use more storage and active attention state. MLX peak allocations include weights and native temporaries, but exclude other process/OS memory and do not account for filesystem-cache residency. No general RAM reduction is claimed.

## Reliability and numerical boundaries

The baseline and selected-row heads produced identical label logits on **96/96** held-out primary cases, and the same choice on **96/96**. Cleanup and verification-policy changes preserved restricted logits/probabilities on all 96 primary comparisons. Different matrix shapes are not assumed universally bitwise equivalent.

All **18 baseline full-vocabulary replay checks** and **18 optimized restricted-distribution replay checks** passed, covering default, counterfactual and unknown queries in each schema. These compare the same numerical execution schedule; ordinary one-shot full-context inference is a separate control.

Across the 72 additional case/order comparisons, baseline decisions changed **6/72** times, and selected-pipeline decisions changed **0/72** times. When lexical ordering is used, caller-order invariance follows from sorting the option set, not from eliminating every model bias.

Both prerequisite 100-request native probes showed zero growth in active MLX allocations under their fixed short/long request pattern. The session probe retained all 100 answer hashes; all matched their references. File mutation with restored modification time and database-digest mutation were rejected, and descriptors closed. These checks do not establish arbitrary-process memory bounds.

**Integrity tradeoff:** activated sessions assume trusted immutable local files. They checksum at activation, then check pinned descriptor/path/database identity, including change timestamps. They do not detect silent byte corruption that preserves all checked metadata, and do not replace per-query cryptographic verification against arbitrary writers. The always-rechecked path remains available. No hidden native KV or byte cache is retained.

Selected-label probabilities are normalized among the supplied options. Full-vocabulary mass is explicitly unavailable in that API. NLL, Brier and calibration-bin results are descriptive on this small synthetic set; they are not calibrated industrial confidence.

## Remaining errors

| Case | Family / category | Expected | Returned | Original correct? |
|---|---|---|---|---|
| graph-holdout-04 | graph / counterfactual_chain | HG-label-0 | HG-label-1 | no |
| graph-holdout-05 | graph / counterfactual_chain | HG-label-0 | HG-label-1 | yes |
| graph-holdout-07 | graph / counterfactual_chain | HG-label-0 | HG-label-1 | yes |
| graph-holdout-08 | graph / counterfactual_chain | HG-label-0 | HG-label-1 | yes |
| graph-holdout-09 | graph / counterfactual_chain | HG-label-0 | HG-label-1 | no |
| inventory-holdout-03 | inventory / counterfactual_sum | 420 | UNKNOWN | no |
| inventory-holdout-04 | inventory / counterfactual_sum | 400 | UNKNOWN | no |
| inventory-holdout-05 | inventory / counterfactual_sum | 80 | UNKNOWN | no |
| inventory-holdout-06 | inventory / counterfactual_sum | 770 | UNKNOWN | yes |
| inventory-holdout-07 | inventory / counterfactual_sum | 740 | UNKNOWN | no |
| inventory-holdout-08 | inventory / counterfactual_sum | 210 | UNKNOWN | no |
| inventory-holdout-09 | inventory / counterfactual_sum | 250 | UNKNOWN | no |
| inventory-holdout-11 | inventory / counterfactual_sum | 300 | UNKNOWN | no |
| inventory-holdout-12 | inventory / counterfactual_sum | 470 | UNKNOWN | no |
| threshold-holdout-07 | threshold / unit_boundary_counterfactual | HT-ACCEPT | HT-HOLD | no |
| threshold-holdout-08 | threshold / unit_boundary_counterfactual | HT-HOLD | HT-ACCEPT | yes |
| threshold-holdout-09 | threshold / unit_boundary_counterfactual | HT-ACCEPT | HT-HOLD | yes |
| threshold-holdout-10 | threshold / unit_boundary_counterfactual | HT-HOLD | HT-ACCEPT | no |
| access-holdout-06 | access / exception_counterfactual | DENY | ALLOW | no |
| access-holdout-08 | access / exception_counterfactual | DENY | ALLOW | no |
| access-holdout-09 | access / exception_counterfactual | ALLOW | DENY | yes |
| access-holdout-11 | access / exception_counterfactual | ALLOW | DENY | no |
| access-holdout-12 | access / exception_counterfactual | DENY | ALLOW | no |
| temporal-holdout-04 | temporal / half_open_precedence | HT-phase-2 | HT-phase-1 | yes |
| temporal-holdout-06 | temporal / interval_counterfactual | HT-phase-0 | HT-phase-1 | no |
| temporal-holdout-09 | temporal / half_open_precedence | HT-phase-2 | HT-phase-1 | yes |
| temporal-holdout-10 | temporal / half_open_precedence | HT-phase-2 | HT-phase-1 | yes |
| temporal-holdout-11 | temporal / interval_counterfactual | HT-phase-0 | HT-phase-1 | no |
| temporal-holdout-12 | temporal / interval_counterfactual | HT-phase-0 | HT-phase-1 | no |
| temporal-holdout-16 | temporal / missing | UNKNOWN | HT-phase-0 | no |
| bio-holdout-03 | bio / inheritance_counterfactual | HB-hue-0 | HB-hue-1 | yes |
| bio-holdout-07 | bio / inheritance_counterfactual | HB-hue-0 | HB-hue-1 | yes |
| bio-holdout-09 | bio / inheritance_counterfactual | HB-hue-0 | HB-hue-1 | no |
| bio-holdout-14 | bio / conflict | UNKNOWN | HB-hue-2 | no |

The error pattern is consistent with over-reliance on default-state facts when a question changes an assumption. The selected pipeline changes both memory representation and option order; this experiment does not isolate the cause of each held-out regression. For example, `graph-holdout-05` asks to ignore the latest edge update; the original reader returns the correct older route, but the optimized reader returns the unchanged current route. In `access-holdout-06`, removing an ALLOW exception should expose a DENY rule, but the optimized reader still selects ALLOW with 96.1% restricted-label probability. The necessary source records were retained, so persistence alone did not ensure correct use.

A specific next experiment is to keep separate default-state and source-history native memories, with explicit request semantics selecting the view for hypothetical queries. That design has not been tested here. It needs a newly frozen evaluation set, more independent memories and independently collected customer data; the exposed held-out cases must become regression tests rather than fresh evidence. The next performance comparison should include cold storage, hot-prefix serving, concurrent tenants and total process/OS memory. These were not measured here.


## Implementation and evidence

[Compiler](../decision_memory_compiler/) · [Decision head](../decision_memory_fast/) · [Session integrity](../decision_memory_verified/) · [Protocol and rerun](../decision_memory_challenge/) · [Recompute the metrics](../tools/verify_results.py)
