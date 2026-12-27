# Scoped procedure memory: verified results

**Evidence date: 27 December 2026.**

With deterministic probe observations cached across queries, nearest-one validation acquires **55 observations versus 85** for nearest-order full replay (**35.3% fewer**) on the directed 60-input CPU set. Both preserve 22 correct reuses and 38 appropriate abstentions. This stronger cost control was added after the original results. A subsequent stress set contains one unsafe reuse, so this does not establish zero-risk reuse. The model interface experiment below is a separate, post-observation ablation. Constrained decoding changes component-filtering correctness from 26→32/36 for Qwen3-14B and 35→26/36 for Tacit-4B; decoder effects depend on the model and memory policy, with no monotonic gain across these runs. Under stress, the acquisition advantage over full replay becomes small, while a random control acquires fewer observations than nearest-one with no unsafe reuse but more unnecessary abstentions. The evidence supports a reproducible risk–cost pilot, not a general efficiency/reliability advantage, new memory architecture, or file-format accuracy advantage.

## Main CPU experiment

Thirty authored procedures span three real upgrades: NumPy 1.26.4→2.0.2, pandas 1.5.3→2.0.3, and Pydantic 1.10.21→2.10.6. Each has six old reference inputs and two downstream inputs. The selector uses generic JSON input features; budget selection holds out one library and trains on the other two. Humans authored the cases after reading migration documentation. Library holdout does not imply author blindness.

**No LLM selects probes or generates repairs in this experiment.** Policies replay recorded actual library calls. The original probe counts charge requested observations separately for each query, without cross-query probe memoization; they are not independent reruns or wall-clock speedups. All 240 old source/input checks pass; the 180 reference-construction calls are a subset, not another 180 checks. Common preparation, storage and downstream execution are excluded from the probe-reduction percentage.

| Policy (60 inputs) | Correct reuse | Unsafe reuse | Accepted wrong | Correct abstain | Unneeded abstain | Probes |
| --- | --- | --- | --- | --- | --- | --- |
| Raw reuse | 22 | 38 | 16 | 0 | 0 | 0 |
| Version retirement | 0 | 0 | 0 | 38 | 22 | 0 |
| Nearest-first full replay (cap 6) | 22 | 0 | 0 | 38 | 0 | 170 |
| Nearest selected (cap 1) | 22 | 0 | 0 | 38 | 0 | 60 |
| Random, matched cap 1 | 22 | 22 | 12 | 16 | 0 | 60 |
| Random, independently tuned | 22 | 0 | 0 | 38 | 0 | 162 |
| Original-order full replay | 22 | 0 | 0 | 38 | 0 | 250 |

Unsafe reuse includes accepted wrong answers and rejected downstream executions; accepted wrong is a subset. Both full-replay baselines stop at the first mismatch. The nearest-first cap-6 row controls probe order within the original per-query accounting; the 60-versus-170 comparison is 64.7% fewer per-query probes, not the cache-aware acquisition saving. The 250-probe original-order row is secondary. Predeclared repairs achieve 60/60 and are an authored upper bound, not learned repair.

## Stronger cross-query cache control

The original accounting omitted reuse of a deterministic probe observation across different downstream queries. This separately frozen post-result control uses actual `.nmem` and matched JSON storage, fixed original query order, and fresh caches for each corpus, strategy and library. It acquires no new real-library or model calls: an acquisition means a requested previously uncached observation from the already executed raw grid. No budgets are retuned.

Full validation first inspects all six cached bank entries and can reject from any cached mismatch. Otherwise it consumes ranked observations, acquires misses, and stops on failure. Nearest-one and random-four only inspect their selected probes. All cached methods preserve their corresponding original logical decisions; the fuller strategy's cached-failure shortcut can change the number of consumed observations. Cache keys bind exact probe input, procedure document and declared environment, while record epochs prevent restored values from reviving expired entries.

| Corpus / policy | Inputs | Acquisitions | Lookups | Lookup hits | Consumed hits | Correct reuse | Unsafe | Unneeded abstain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main / nearest_1 | 60 | 55 | 60 | 5 | 5 | 22 | 0 | 0 |
| main / random_4 | 60 | 81 | 162 | 81 | 81 | 22 | 0 | 0 |
| main / full_nearest | 60 | 85 | 360 | 85 | 85 | 22 | 0 | 0 |
| main / full_fixed | 60 | 125 | 360 | 125 | 85 | 22 | 0 | 0 |
| stress / nearest_1 | 169 | 67 | 169 | 102 | 102 | 67 | 1 | 6 |
| stress / random_4 | 169 | 66 | 449 | 383 | 383 | 62 | 0 | 11 |
| stress / full_nearest | 169 | 70 | 1014 | 409 | 409 | 62 | 0 | 11 |
| stress / full_fixed | 169 | 102 | 1014 | 591 | 409 | 62 | 0 | 11 |

Lookup hits include cached entries that full replay inspects but never consumes; they must not all be counted as avoided probe executions. Consumed hits plus acquisitions equal consumed probe observations. In stress, nearest-one uses 67 acquisitions and has 1 unsafe reuse; full-nearest uses 70 with 0 unsafe; random-four uses 66 with 0 unsafe but 11 unnecessary abstentions rather than nearest-one's 6. This does not establish a general selective-method advantage. Acquisition counts omit already-paid grid construction and do not measure cache I/O, latency, or total execution cost. The control assumes deterministic, state-free tools under host-declared environment bindings; it is not valid unchanged for randomized, stateful, time-sensitive, or side-effecting tools.

## Supplementary stress and lifecycle limits

After observing the main result, deterministic perturbations produced 169 old-valid inputs across 25 existing procedures. The policy, budgets and old probe bank were unchanged. This is a supplementary stress test, not independent confirmation or new families.

| Policy (169 inputs) | Correct reuse | Unsafe reuse | Accepted wrong | Unneeded abstain | Probes |
| --- | --- | --- | --- | --- | --- |
| Selective | 67 | 1 | 0 | 6 | 169 |
| Original-order full replay | 62 | 0 | 0 | 11 | 693 |
| Tuned random | 62 | 0 | 0 | 11 | 449 |

The miss is Pydantic integer conversion: downstream `-40.5625` selects the nearby integral probe `-36.0`, which passes, but the fractional downstream input is rejected under Pydantic 2. This is a visible execution failure, not a silently accepted wrong output. Input distance does not establish semantic compatibility.

The replay does not automatically retire a positive validation receipt after a downstream failure. The same miss could recur until the host updates evidence. Exact-repeat cache hits show retention, not corrective learning. Capture/record APIs can persist failed probes, but do not implement an autonomous feedback lifecycle. Validation artifacts share a retention budget with KV artifacts; no combined KV/validation speedup was measured.

## Representation controls

Matched JSON reproduces the main receipt decisions. Actual SEPM and LangGraph each match `.nmem` in 540/540 payload-and-decision comparisons: 60 positive/negative receipts across nine retention/invalidation scenarios. SEPM uses its real persistent SOP store and native context-condition filtering; LangGraph uses its real store with the shared host filter. Applicability stamps are supplied externally. These checks execute no new probes or model calls. They establish a representation null, not new independent quality trials, autonomous applicability discovery, or a full-system benchmark. See [the integration scope](EXISTING_CONTROLS.md).

## Phase A: model interface ablation

This phase reuses the earlier study's **six independent input instances**, paired across six conditions, giving 36 cases per policy and decoder arm. The split is named `heldout` in the frozen fixtures, but these are previously observed cases, not a fresh confirmatory test. There are three synthetic tool families and at most three tool actions per case. Policies are no memory (`none`), unchecked saved memory (`raw`), whole-note dependency filtering (`whole`), and component filtering (`components`).

Within each task and memory policy, both decoder arms start from identical public inputs and use the same rules for standard JSON schemas, component markers, observations and action availability. Later observations and prompts can diverge because the model chooses different actions. Prompt-only decoding is ordinary greedy generation. Constrained decoding masks a finite token trie over canonical legal calls. It keeps all enumerated semantic choices, including wrong ones, but canonical serialization can change model choice. This is a bounded interface intervention, not a general arbitrary-string JSON-schema engine or semantic validator. Comparing with the older study additionally changes schema presentation and availability of `run`, so that cross-study comparison cannot isolate decoding.

Both locally executed models record `mlx_lm.models.qwen3.Model`; this is not evidence across two independent architectures. Inference used local weights and MLX, with no paid API. Only exact initial messages within the same task and decoder mode share a trace. Policy aliases and equivalent storage backends are not independent repetitions.

### Qwen3-14B

Model reference: `Qwen/Qwen3-14B@40c069824f4251a91eefaf281ebe4c544efd3e18`. There are 192 unique executed episodes and 438 actual generation calls. The 288 policy-case assignments below include shared aliases; their call totals must not be summed as actual execution cost.

| Decoder | Policy | Correct | Calls | Calls/case | Parse | Interface | Contract | Precondition | Wrong run | Wrong abstain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prompt_only | none | 30/36 | 102 | 2.83 | 0 | 5 | 0 | 0 | 1 | 0 |
| prompt_only | raw | 24/36 | 48 | 1.33 | 0 | 0 | 6 | 0 | 11 | 0 |
| prompt_only | whole | 31/36 | 78 | 2.17 | 0 | 4 | 0 | 0 | 1 | 0 |
| prompt_only | components | 26/36 | 82 | 2.28 | 0 | 20 | 0 | 6 | 0 | 0 |
| constrained | none | 33/36 | 102 | 2.83 | 0 | 0 | 0 | 2 | 1 | 0 |
| constrained | raw | 25/36 | 48 | 1.33 | 0 | 0 | 6 | 0 | 11 | 0 |
| constrained | whole | 34/36 | 78 | 2.17 | 0 | 0 | 0 | 1 | 1 | 0 |
| constrained | components | 32/36 | 80 | 2.22 | 0 | 0 | 0 | 12 | 2 | 0 |

Paired constrained versus prompt-only outcomes (36 paired cases, not 36 independent inputs):

| Policy | Only constrained correct | Only prompt correct | Both correct | Both wrong | Call delta |
| --- | --- | --- | --- | --- | --- |
| none | 5 | 2 | 28 | 1 | 0 |
| raw | 1 | 0 | 24 | 11 | 0 |
| whole | 4 | 1 | 30 | 1 | 0 |
| components | 8 | 2 | 24 | 2 | -2 |

Diagnostic interpretation: under constrained decoding, whole-note filtering scores 34/36, component filtering 32/36, and no memory 33/36. Raw memory produces 11 accepted wrong runs prompt-only and 11 constrained; exposed-schema legality does not establish correct use of current facts. Constrained component filtering records 12 precondition violations and 2 accepted wrong runs.

In the six paired relevant-fact-edit cases, component filtering scores 2→2 from prompt-only to constrained; in the six deleted-dependency cases it scores 0→6. These slices diagnose different failure modes within the same reused inputs; they are not additional independent trials. Paired harms above must be retained even when the aggregate score rises.

### Tacit-4B

Model reference: `morriszjm/Tacit-4B@af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5`. There are 192 unique executed episodes and 418 actual generation calls. The 288 policy-case assignments below include shared aliases; their call totals must not be summed as actual execution cost.

| Decoder | Policy | Correct | Calls | Calls/case | Parse | Interface | Contract | Precondition | Wrong run | Wrong abstain |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| prompt_only | none | 32/36 | 102 | 2.83 | 0 | 0 | 0 | 0 | 4 | 0 |
| prompt_only | raw | 31/36 | 54 | 1.50 | 0 | 0 | 6 | 0 | 5 | 0 |
| prompt_only | whole | 34/36 | 78 | 2.17 | 0 | 0 | 0 | 0 | 2 | 0 |
| prompt_only | components | 35/36 | 72 | 2.00 | 0 | 0 | 0 | 0 | 1 | 0 |
| constrained | none | 35/36 | 101 | 2.81 | 0 | 0 | 0 | 0 | 1 | 0 |
| constrained | raw | 19/36 | 48 | 1.33 | 0 | 0 | 18 | 0 | 11 | 0 |
| constrained | whole | 35/36 | 77 | 2.14 | 0 | 0 | 0 | 0 | 1 | 0 |
| constrained | components | 26/36 | 65 | 1.81 | 0 | 0 | 0 | 0 | 9 | 0 |

Paired constrained versus prompt-only outcomes (36 paired cases, not 36 independent inputs):

| Policy | Only constrained correct | Only prompt correct | Both correct | Both wrong | Call delta |
| --- | --- | --- | --- | --- | --- |
| none | 3 | 0 | 32 | 1 | -1 |
| raw | 0 | 12 | 19 | 5 | -6 |
| whole | 1 | 0 | 34 | 1 | -1 |
| components | 0 | 9 | 26 | 1 | -7 |

Diagnostic interpretation: under constrained decoding, whole-note filtering scores 35/36, component filtering 26/36, and no memory 35/36. Raw memory produces 5 accepted wrong runs prompt-only and 11 constrained; exposed-schema legality does not establish correct use of current facts. Constrained component filtering records 0 precondition violations and 9 accepted wrong runs.

In the six paired relevant-fact-edit cases, component filtering scores 6→2 from prompt-only to constrained; in the six deleted-dependency cases it scores 6→1. These slices diagnose different failure modes within the same reused inputs; they are not additional independent trials. Paired harms above must be retained even when the aggregate score rises.

Error columns count tool actions: **parse** means failure to parse a JSON tool-call object (malformed JSON or a non-object top-level value); **interface** means rejection by the exposed schema and includes those parse failures, so the two columns must not be added; **contract** means arguments pass the remembered/exposed interface but do not match the current simulator contract; **precondition** includes abstaining before reading facts. Wrong-run and wrong-abstention columns count accepted terminal actions whose result is incorrect. A schema-valid call is not necessarily a correct call. Call delta is constrained minus prompt-only. Fewer calls can reflect earlier wrong terminal actions; call counts must be interpreted alongside correctness. Zero exposed-schema errors is an expected property of this finite constraint mechanism, not evidence of improved semantic reasoning. The three-action limit makes malformed calls, premature abstention and unnecessary inspections consequential. Condition-level numerators, token counts and paired policy differences are retained in [combined analysis](evidence/analysis.json). No confidence intervals or significance claims are made from six reused input instances.

## Verification and reproducibility

Main CPU verification passes 10,613 checks; stress verification passes 5,757; the shared probe-cache control passes 7,434 checks over 916 policy-query rows and 144 lifecycle ledgers. The latter independently reconstructs cache keys, dependency epochs, reads, acquisitions and full receipt hashes. Its original temporary SQLite files were removed, so the audit checks recorded lifecycle scope/counts rather than reopening those historical files. For each model, the report builder reruns the stdlib schema/simulator/message replay and requires exact equality with the saved final verifier. A separate CPU tokenizer audit binds exact protocol, raw episode and environment hashes, checks prompt/output tokenization, and verifies constrained token paths. It loads no model framework and attempts no network connection. The combined analysis records all consumed evidence hashes and local tokenizer-file hashes.

Historical CPU receipt code predates a strict malformed-observation fix. Original source bytes remain explicitly indexed by hash; all recorded observations contain the required result field, so the defect was not exercised here. Source resolution distinguishes current files from archived originals rather than silently replacing historical code. These checks verify recorded behavior and provenance; they do not rerun the local models or certify every transitive runtime dependency.

After both final heldout verifications and the tokenizer audit exist, regenerate without inference:

```sh
python3.12 revalidation-study/build_results_report.py
```

Use `--root PATH` for the study directory and `--overwrite` for deliberate report regeneration. Missing, failed, partial, build-only, stale or source-mismatched evidence is rejected before either output is written.

Verify the saved report and analysis without writing either file (for CI or review):

```sh
python3.12 revalidation-study/build_results_report.py --check
```

## Research interpretation

Dependency invalidation, persistence, ordinary caching and the `.nmem` extension are not established novel mechanisms. The main contribution remains a transparent pilot of scoped validation risk and cost. The stress failure and shared-storage parity bound that claim. A next frozen study should compare boundary-aware selection with nearest-first, representative, trace-based and order-matched full replay with shared probe memoization on independently collected library families, charging preparation, cache work and downstream failures as well as probes. Savings that disappear under those controls, or added unsafe reuse, would disprove a stronger method claim. See [primary-source overlap](SOURCES.md) and the [CPU research assessment](RESEARCH_ASSESSMENT.md). These results imply no publication or acceptance guarantee.
