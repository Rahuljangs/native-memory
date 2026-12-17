# Open decision models with persistent native memory: measured results

**Completed on the local 48 GiB M4 Pro, using original BF16 Tacit-4B.** All policy data was synthetic and the weights stayed fixed. The runtime compiled each policy once into native KV state, saved it, reopened it in another process, and processed only each new question/options suffix.

The open model is [morriszjm/Tacit-4B](https://huggingface.co/morriszjm/Tacit-4B), revision `af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5`: 4,022,468,096 parameters, 8,044,936,192 bytes of BF16 weight tensors, Apache-2.0. It is a trained AnyJev-family decision model, not TypeSafe's proprietary Jev checkpoint.

## Manufacturing policy results

The frozen primary test has 48 cases: three fictional factories, two versions per factory, and eight questions per version. Of these, 36 are answerable and 12 require UNKNOWN. Four fixed option orders produced 768 accuracy calls; these are repeated measurements of the same 48 cases, not 768 independent examples.

| Condition | Primary-order accuracy | Mean warm API time | Mean peak MLX allocation |
|---|---:|---:|---:|
| No policy | 12/48 (25.0%) | 206.3 ms | 7.621 GiB |
| Fresh full policy | 42/48 (87.5%) | 621.1 ms | 7.823 GiB |
| Native policy on disk | 42/48 (87.5%) | 219.3 ms | 7.634 GiB |

Native memory used **64.7% less elapsed time** than fresh one-pass full-context inference (**2.83×** full-context/native mean-time ratio for this serial query mix). It took **+13.0 ms** relative to no-policy inference. That latter difference includes useful attention over the policy, not just loading overhead.

Timing used all 48 primary-order cases, three balanced method-order repetitions and 432 API calls. All timed numerical answers matched their captured evaluation references. Model startup and one-time compilation are separate; validation, snapshot loading, suffix computation and API cleanup are inside the request timer. The fresh baseline already has the fixed prefix tokenized, making it a strong comparison.

Peak allocations include resident weights and MLX temporaries. They are not total process RAM. The OS could serve checkpoint bytes from its filesystem cache; these are warm-storage measurements, not cold-SSD latency.

### Does changing memory actually change the decision?

On the 36 answerable primary cases, native memory recovered **30/36**, versus **0/36** without the policy. Correct UNKNOWN responses are counted separately in the overall totals.

The deliberately swapped valid factory policy scored **15/48 (31.2%)** against the intended policy, and **42/48 (87.5%)** against the policy actually loaded. This is a controlled memory intervention. Accidentally opening a snapshot under a different tenant/version was separately rejected.

Across nine paired policy-update interventions with identical questions, native memory answered both the old and new version correctly in **5/9** pairs.

The six primary errors are substantive: two three-hop questions and four questions whose answer depends on an updated rule or relationship. The full-context control makes the same six errors. Persistence preserves access to the policy; it does not repair the underlying model's reasoning. All three direct update pairs work, but only two of the six indirect update pairs work in both versions.

### Option order and probability quality

| Condition | Correct counts in the four fixed orders | Changed decisions vs first order | Mean NLL | Brier | Descriptive ECE |
|---|---|---:|---:|---:|---:|
| No policy | 12/48, 12/48, 12/48, 14/48 | 30/144 | 2.3796 | 1.2268 | 0.6065 |
| Fresh full policy | 42/48, 43/48, 43/48, 44/48 | 7/144 | 0.3139 | 0.1652 | 0.0901 |
| Native policy on disk | 42/48, 44/48, 43/48, 44/48 | 8/144 | 0.3151 | 0.1661 | 0.0895 |

Across all 192 case/order combinations, native and fresh full-context decisions differed on **1/192**. These are different floating-point prefill schedules; exact agreement with same-schedule replay does not imply identical answers to the one-shot full-context control in every order.

NLL is the mean negative log probability of the correct option. Brier is the unhalved multiclass score. ECE uses ten fixed confidence bins and is only descriptive on this small correlated set. Returned probabilities are normalized over the supplied label tokens; full-vocabulary label mass is retained separately. These measurements do not prove calibration on a new customer's data.

## Longer native memory

A separately frozen stress probe reused four semantic questions at three lengths: a direct fact near the front, a two-hop chain in the middle, a three-hop chain near the end, and an unknown. Added records are unrelated inventory distractors. This is four correlated questions, not a broad long-context benchmark.

| Saved prefix tokens | Native / full / no-policy correct | Full / native / no-policy mean time | Full ÷ native time | Snapshot size | Estimated break-even |
|---:|---|---|---:|---:|---:|
| 335 | 4/4 / 4/4 / 1/4 | 517.6 ms / 195.6 ms / 185.0 ms | 2.65× | 47.1 MiB | 2 queries |
| 2,035 | 4/4 / 4/4 / 1/4 | 2547.9 ms / 324.4 ms / 187.9 ms | 7.85× | 286.2 MiB | 2 queries |
| 8,185 | 4/4 / 4/4 / 1/4 | 14819.6 ms / 784.5 ms / 200.4 ms | 18.89× | 1151.1 MiB | 1 query |

Break-even includes constructing the store and compiling/writing its policy, then amortizes that cost against the measured average full-context saving. It excludes shared model startup and depends on this query mix. The length probe used 108 balanced timed calls, all with unchanged measured outputs.

| Saved prefix tokens | Compilation and save | Full-context mean peak MLX | Native mean peak MLX | Native peak above idle active allocation |
|---:|---:|---:|---:|---:|
| 335 | 0.442 s | 7.799 GiB | 7.632 GiB | 142.8 MiB |
| 2,035 | 2.690 s | 8.349 GiB | 8.054 GiB | 575.5 MiB |
| 8,185 | 13.281 s | 9.684 GiB | 9.742 GiB | 2304.1 MiB |

At 8,185 tokens, native mean peak MLX allocation was **59.9 MiB higher** than fresh full-context inference, despite its lower latency. Compared with no-policy inference, it used **2.12 GiB more** peak MLX allocation. Native persistence is not a general RAM reduction. The short manufacturing workload's net peak increase of about 13.1 MiB over no-policy inference is not the KV footprint: its saved policies themselves occupy roughly 50–56 MiB, and request temporaries differ between methods.


## Exactness and limits

Restored native state matched the **full vocabulary distribution on all 60 same-operation replay cases** across the two suites. Every disk-native decision used one suffix forward, zero generated tokens and an unchanged committed snapshot. Source/model identity, restart lineage, prompt boundaries and corruption rejection were audited.

Ordinary one-shot full-context inference matched the whole vocabulary exactly on **0/48** manufacturing cases and **0/12** length-probe cases. Different prefill shapes can change floating-point results; the equivalence proof applies to the same execution schedule. Answer accuracy is measured separately from distribution identity.

This implements durable native context. There is no embedding search, passage selection or policy text sent through the transformer again on a normal query. The model still attends to active KV in RAM; memory grows with context and remains bounded by the model. A larger inactive pool can live on disk, but only an explicitly selected compatible snapshot is used. Arbitrary snapshots cannot simply be merged.

The experiment does not establish a new learning rule, replacement for all fine-tuning, nearly free memory at every length, calibrated industrial confidence, or superiority over optimized existing KV-cache servers. It also does not compare these multiple-choice tasks with the earlier open-ended 14B reader scores.

## Next evidence needed

The next quality target is indirect policy updates and multi-hop decisions, measured on a larger held-out set with counterfactual policies and fixed option orders. A further performance study should compare with a hot native-prefix cache and an established KV-serving engine, include cold storage and concurrent tenants, and measure total process and OS memory. Real domain evaluation needs customer-approved data and independent labels. These are future experiments, not results of this run.

## Reproduce

[Runtime API](../decision_memory/) · [Check the saved results](../tools/verify_results.py) · [Run the model locally](../docs/reproduce.md)
