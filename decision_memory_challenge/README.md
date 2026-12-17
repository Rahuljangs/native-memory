# Harder typed-memory evaluation and runtime optimization

This experiment extends the original open Tacit-4B study. It targets two
separate outcomes: more correct decisions on synthetic records modeled on operational tasks, and
lower request latency relative to the original disk-native reader and the same
model without policy memory. It does not train or change the BF16 model weights.

The [published case data](../results/multidomain.csv) comes from the frozen
`tacit4b_multidomain_v1` run. The completed
[results report](../research/TYPED_DECISION_CHALLENGE_RESULTS.md) records
40/96 → 62/96 held-out accuracy and 223.8 → 189.9 ms mean warm API time.
Counterfactual accuracy regressed 13/36 → 7/36; the pipeline remains opt-in.
The faster path uses the explicit immutable-session contract below.

## Data and separation of development from evaluation

There are 144 synthetic cases: 48 development questions and 96 held-out
questions. Each split has one memory in each of six schemas, so there are
**six held-out memories with 16 correlated questions each**, not 96 independent
customer deployments. Domain semantics are shared between splits; identifiers,
wording and numerical ranges differ, with harder held-out compositions.

- Directed records: latest revisions, 4–6-link paths, cycles, ties and omitted updates.
- Inventory: signed quantities, current lot totals, corrections and excluded records.
- Threshold policies: exact mass-unit conversion and strict/inclusive inequalities.
- Access policies: priorities, exclusions, user exceptions and changed memberships.
- Temporal records: half-open intervals, precedence, tied conflicts and omissions.
- Fictional biological catalogs: inherited fields, nearer overrides, missing links and cycles.

The source representations include JSON, tables and record prose. These are
declared typed schemas, not unrestricted natural-language parsing or real
manufacturing, energy, medical or biological validation. Exactly 25% of each
split requires UNKNOWN. Correct answer positions are balanced separately among
known and unknown answers. The independent scoring interpreter and its query
plans are stored separately from model inputs; the inference worker never reads
them. All compiler views are computed from the entire source memory without
knowing a subsequent question or its answer choices.

## Accuracy candidates

The original raw-policy reader is eligible alongside six candidates: raw,
canonical or materialized memory, each with the caller's option order or a
deterministic lexical option order. Candidate execution uses a selected-label
head, reference-count cleanup, and an explicitly activated immutable-file session.

Selection uses development correctness first, then negative log likelihood,
then mean prefix length, then a fixed name tie break. The selected configuration
is saved before any held-out model output. The held-out set is not used for
retuning or selecting a different candidate. All candidate development results
are retained, including unsuccessful ones.

[The compiler](../decision_memory_compiler/README.md) preserves the complete
source ledger. Canonical mode standardizes representation; materialized mode
adds default-state joins, sums or decisions with provenance. Counterfactuals
must still be evaluated against the source ledger. The compiler performs real
symbolic work; an accuracy gain from its derived facts is not evidence that the
model learned new reasoning skills. Keeping the source history can make memory
larger, so compression is not assumed.

Sorting answer strings makes the prompt a function of the option set. If `S`
sorts distinct options and `π` permutes them, `S(π(O)) = S(O)`. Deterministic
execution therefore returns identical semantic probabilities after mapping back
to the caller's order. This removes dependence on the caller's display order,
but does not remove all label bias or guarantee a correct answer. Canonical
option ordering is already used in
[AnyJev's decision implementation](https://github.com/nokia-applied-research/AnyJev/blob/main/anyjev/decider.py).

## Latency changes and their contracts

[The selected-label reader](../decision_memory_fast/README.md) projects the
last hidden vector onto only the answer-label rows. For vocabulary weights `W`,
hidden vector `h` and label indices `I`, in real arithmetic:

$$
(hW^\mathsf{T})_I=h(W_I)^\mathsf{T}.
$$

Restricted-label softmax depends only on those logits. It does not need a
normalizer over the entire vocabulary. The optimized API therefore returns
`label_mass=None`; it does not invent the unavailable full-vocabulary mass.
Different native matrix shapes can round differently, so finite-precision
equivalence is tested. This changes the output projection, not the transformer
backbone or the learned weights.

Reference-count cleanup drops each temporary state, synchronizes and clears the
MLX allocator cache without forcing a full Python cyclic-GC sweep on every
request. Automatic GC remains enabled. The separately saved native test performs
100 requests without caller cleanup and checks answer preservation and active
allocation stability. That is a bounded measured result, not a proof of total
process or OS RAM behavior for arbitrary programs.

[An activated session](../decision_memory_verified/README.md) hashes the complete
snapshot once in `activate()`, retains one file descriptor and metadata, then
checks database and file identity around restore/execution. It keeps no native
KV or payload-byte cache between requests. File identity includes device, inode,
size, modification/change timestamps, mode and link count. Detected changes
invalidate the session and require reopening.

This optimization has an explicit **trusted immutable local-file** contract.
Metadata checks are not a new cryptographic commitment to future bytes; silent
corruption preserving metadata and malicious filesystem writers are outside the
contract. The always-rechecked implementation remains available. The benchmark
includes an otherwise identical optimized pipeline that hashes on every query,
so activation's effect can be isolated without changing arithmetic or memory
content. Activation time is recorded separately. For activation cost `A`, mean
per-query checksum saving `d > 0`, reuse amortizes that cost after `N > A/d`
queries under the same warm-storage conditions.

## Measurement and checks

Preparation, evaluation and timing run in separate processes. Native model,
source, input, oracle, compiler output, protocol and both prerequisite native
probes are hash-bound before inference. CPU tests exercise semantic boundaries,
incorrect labels, source substitutions, stale validation, capture shapes,
snapshot tampering and execution plans.

Development contains 480 typed calls. Held-out evaluation contains 912 calls
(including option-order diagnostics) and 36 additional replay calls. The replay
subset covers one default question, one counterfactual and one final unknown
question per domain. Baseline replay checks full-vocabulary distributions;
selected-head replay checks restricted logits/probabilities. These are sampled
parity checks, not a claim of full-vocabulary equality on every evaluation call.

Timing covers all 96 held-out cases twice, with mirrored per-case orders across
seven methods: 1,344 API samples. Each successful timed output must match its
captured reference. The 42 warmups are excluded and checked separately. Timing
includes query validation, native restore, inference and API cleanup. It excludes
model startup, compilation, explicit activation, offline oracle scoring/audit and caller reset.
Caller reset runs between samples: this is isolated API latency, supplemented by
the uninterrupted native stability probes. It is not end-to-end server throughput.

Memory figures are MLX active/peak allocations including resident weights, not
total process RAM. Filesystem caches are not flushed. No cold-SSD or concurrent
serving advantage is claimed, and the fresh full-context control is scored for
accuracy rather than used as a timed speedup baseline in this experiment.

## Reproduce

On the supported local MLX/Metal environment, with the verified model download:

```sh
.venv/bin/python decision_memory_fast/native_probe.py --run-native \
  --record decision_models/tacit4b_record.json \
  --output decision_memory_fast/results/new_native_probe.json
.venv/bin/python decision_memory_verified/native_probe.py --run-native \
  --record decision_models/tacit4b_record.json \
  --output decision_memory_verified/results/new_native_probe.json
.venv/bin/python -m decision_memory_challenge.run \
  --record decision_models/tacit4b_record.json \
  --runtime-validation decision_memory_fast/results/new_native_probe.json \
  --session-validation decision_memory_verified/results/new_native_probe.json \
  --output decision_memory_challenge/results/new_multidomain_run
```

The runners use the shared exclusive GPU lock. A new run requires a fresh output
directory. Individual incomplete stages can be resumed with `--execute-frozen
--stage ...`; completed outputs are never silently overwritten. Native probe
output paths should also be fresh. Each new run records its own source hashes and model identity.
The original machine-specific run directory is excluded from this distribution.
