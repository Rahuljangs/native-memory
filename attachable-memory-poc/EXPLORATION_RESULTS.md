# Exploring `.nmem` beyond RAG

Recorded on **27 December 2026**. Four application PoCs ran on local models or
real local worker processes. The strongest direction is a portable memory that
tracks whether saved facts, advice and native caches are still valid after
changes. These experiments establish useful mechanisms and expose limitations;
they do not establish a novel memory architecture or a publication-ready result.

The [independent analysis](runs/2026-12-27-analysis.json) verifies raw receipts,
gold answers, scores, coverage, paired cache inputs, failure cases and frozen
source hashes. It completed **7,477 checks with no inconsistencies**. These are
software/evidence checks, not independent statistical samples.

## What actually ran

- **180 decision responses:** six synthetic policy worlds, five state stages,
  three representations, on both Tacit-4B and Qwen3-14B.
- **288 document responses:** 40 synthetic records and 24 questions, five
  methods, plus eight immediate repeats for each of three matched RAG methods,
  on each model.
- **48 update responses and one restart response:** twelve operations, two
  invalidation policies, each paired with fresh generation, on Tacit-4B.
- **48 durable workflow scenarios:** 24 each for `.nmem` and synchronized
  transcript replay, using 160 actual worker processes. Four additional
  volatile-state controls ran separately.
- **30 advice integration checks:** the shipped artifact store reproduced the
  filtered decision prompts exactly. This added **zero model calls**.

That is **517 generated model responses**, with substantial repetition and
template correlation. It is not a 517-question independent benchmark.

The primary fixtures, methods and source hashes were fixed before inference.
After observing Tacit's answer/citation failures, we explicitly added a
**post-observation Qwen retrieval replication**. Its documents, prompts, scoring,
method order and implementation were unchanged. It is exploratory follow-up,
not independent held-out confirmation. No failed model outputs were dropped or
reclassified as correct.

## 1. Effective state and obsolete advice

Each world had a small explicit rule, current state and an initially correct
recommendation. We tested the original state, a temporary change, return to the
original state, a confirmed correction and deletion of the state. The oracle
was an independent deterministic policy evaluator; the model was not needed to
solve these small policies.

Three inputs were compared: chronological events plus old advice; current
effective facts plus old advice; and current facts with advice removed when its
supporting state was no longer valid.

- **Tacit-4B:** event history **23/30**, current facts plus old advice **24/30**,
  dependency-filtered advice **30/30**.
- **Qwen3-14B:** event history **26/30**, current facts plus old advice **27/30**,
  dependency-filtered advice **30/30**.

The cleanest difference is between the second and third inputs. After deletion,
Tacit answered correctly in **0/6 versus 6/6** cases; Qwen in **3/6 versus 6/6**.
Old advice could pull the model toward a decision even when its state was gone.
For example, after a routing state was deleted, both models answered `ROAD`
from the retained old recommendation; the filtered input elicited `UNKNOWN`.

**All three representations already answered all six hypothetical cases
correctly on both models.** We did not demonstrate improved hypothetical
reasoning, and this does not resolve the older project's 96-case experiment.
Temporary overrides left persistent facts unchanged in this harness.

A plain JSON control independently constructed the **identical filtered model
input**. Consequently, the gain belongs to the state/validity policy, not the
`.nmem` extension. The host explicitly supplied state; no automatic extraction,
learned memory, causal world model or weight update was involved.

A subsequent [integration check](runs/2026-12-27-advice-lifecycle/results.json)
stored the initial advice as JSON bytes through `put_view_artifact`, bound to
the rule and state records. Store-managed invalidation after corrections and
deletions, plus an explicit hypothetical-read bypass, reproduced **30/30**
tested prompt strings exactly. Unrelated writes, export/reopen and rule-only
edits were also checked. This connects the renderer experiment to the shipped
store; it is not another independent accuracy result.

**Potential impact:** assistants that retain decisions, plans or tool procedures
need to retire them when their supporting facts change. That is the most useful
next research target found here. Validity of a source dependency does not prove
that the source or the original recommendation is true.

## 2. Selected document memory, links and native reuse

The collection contained 12 project records, 12 relay-directory records and 16
distractors. Questions covered 12 direct facts, six questions requiring a
project-to-relay link, and six absent facts. One-pass lexical BM25 selected up
to three records. Another method added one hop of explicit links already stored
in the corpus, yielding at most six records. These links were supplied metadata,
not learned relations or information from the gold answers.

Primary parsed-answer correctness, followed by correctness of the answer **and
the exact required citation set**:

- **Tacit-4B:** all documents **6/24; 6/24**; BM25 **11/24; 11/24**;
  BM25 plus links **12/24; 12/24**.
- **Qwen3-14B:** all documents **12/24; 10/24**; BM25 **18/24; 9/24**;
  BM25 plus links **24/24; 12/24**.

BM25 missed the second supporting record on **all six bridge questions**. Link
expansion supplied it on all six. Qwen then answered all six bridge questions
correctly with the required sources. Tacit still failed those answers under the
fixed prompt, despite receiving the support.

Qwen's **24/24 answer values are not 24/24 fully grounded responses**: the linked
method overcited all 12 direct questions. Tacit also placed source IDs or values
in the wrong field, and Qwen sometimes emitted the literal word `VALUE` in the
full-context condition. The verifier includes explicitly post-hoc diagnostics
for these failures without changing the primary scores. A calibrated prompt or
structured-output baseline is needed before interpreting these as general
reasoning limits.

The full prefix had **2,633 tokens**; the BM25 prefix averaged **320**; link
expansion averaged **411**. Smaller evidence sets can reduce work and model
confusion, but that is a retrieval/context-selection effect, not a persistence
effect. This is a small lexical baseline, not a comparison with strong modern
retrievers or graph-memory systems.

For the three matched BM25 methods, selected records, question, decoding and
prefill boundaries were identical. Disk and RAM reuse preserved the fresh output
token sequence in **64/64 comparisons per model**, including incorrect answers.

Measured mean completion time for eight immediate repeats:

- **Tacit:** fresh **719 ms**, disk **375 ms**, hot RAM **345 ms**.
- **Qwen:** fresh **3,105 ms**, disk **1,478 ms**, hot RAM **1,505 ms**.

Across all **32 measured requests** per matched method, including misses,
construction and the eight repeats, observed totals were:

- **Tacit:** fresh **22.86 s**, disk **18.92 s**, RAM **19.06 s**.
- **Qwen:** fresh **99.98 s**, disk **74.47 s**, RAM **85.56 s**.

These sums include selection, rendering, cache loading or construction/storage,
generation and decoding. They exclude model startup and corpus ingestion, which
are separately recorded. They do not include the other method's calls interleaved
by the experiment. They are descriptive totals, not isolated service replays.

Disk retention allowed **32 entries / 1 GiB** and hot RAM **4 entries / 256 MiB**.
Those unequal budgets produced different hit rates. The aggregate totals do not
show disk to be intrinsically faster than RAM, nor superiority to an established
prefix-cache implementation under matched capacity. The small Qwen repeat-time
difference is not evidence of a disk advantage.

**Storage tradeoff:** facts/history occupied **52 KiB** before caches. Allocated
files grew to **722.1 MiB for Tacit** and **802.3 MiB for Qwen**. These figures
include SQLite allocation, not just live payloads. Weights and active inference
memory are additional. Portable facts should be the durable core; native tensors
should be optional, bounded and disposable.

## 3. Dependency-based invalidation through edits

Two separate memory files replayed the same twelve operations: initial query,
repeat, four irrelevant writes, relevant correction, repeat, deletion, repeat,
reinsertion and repeat. The legacy host invalidated everything on each write;
the selected-view host invalidated only affected dependencies.

The four irrelevant writes were in a separate `background` scope; queries used
all records in `focus`. This measured sequence establishes cross-scope reuse.
Same-scope excluded-key edits are covered by CPU tests, not this model run;
retrieval reranking during mutation was not tested here.

- **Global invalidation:** **8 compilations, 4 disk hits**, **12/12** correct.
- **Dependency invalidation:** **4 compilations, 8 disk hits**, **12/12** correct.

Every disk request matched its own fresh-input token sequence: **24/24** paired
checks. Relevant changes rebuilt rather than serving stale facts. A new Python
process loaded the exported final artifact and reproduced `violet` with the same
tokens. Model startup was measured separately from that restored request.

The twelve disk requests plus their preceding mutations took **4.255 s** for
global invalidation and **3.729 s** for dependency invalidation. Serialization
differs between hosts, so this cross-policy timing difference is not a clean
algorithmic speedup. Each has a matched fresh reference. Mutation totals were
**33.7 ms** and **27.1 ms**, respectively, on this tiny sequence.

**Potential impact:** frequently edited project memory can preserve computation
for unaffected working views. A standard content-addressed exact-prefix cache
is a necessary stronger baseline. Retrieval also needs to rerun after corpus
changes; current BM25 selection and host capture use separate snapshots, so the
prototype does not promise atomic retrieval-and-answer behavior under concurrent
writers.

## 4. Durable worker handoff and restart

The [handoff report](HANDOFF.md) compares `.nmem` against an append-only transcript
with the same state machine, CAS checks, POSIX locking and `fsync`. Both met
**24/24 declared scenario oracles** across their 80 processes each. Passing these
oracles includes reproducing expected failures; it does not mean every external
action happened exactly once.

Both resumed six workloads, completed four exported handoffs and rejected four
stale transition attempts. Both duplicated a simulated external effect after a
crash between the effect and its checkpoint. Downstream idempotency reduced that
case from **two effects to one**. Both also produced **two false conflicts**
because the global revision changed for an unrelated task. Volatile state was
lost across all three tested restarts.

**No correctness advantage over the synchronized transcript was established.**
This demonstrates a useful common container for task state and receipts, not a
new workflow engine. Failures were actual process exits at declared boundaries,
not power-loss, distributed-service or autonomous-agent reasoning tests.

## Interpretation and next research decision

Keep `.nmem` as **portable explicit state plus dependency-bound derived artifacts**.
The same invalidation mechanism can retire a saved recommendation or a native
prefix when its inputs cease to be valid. Host adapters decide how to select
and present that state; arbitrary LLMs do not read this file without integration.
Facts can cross model boundaries; native tensors remain tied to their exact
model/runtime/tokenizer. No TensorFlow or model architecture change was required.

Portable agent state, persistent memory, checkpointing and cache reuse have
close prior work, including [Agent File](https://github.com/letta-ai/agent-file),
[Mem0](https://arxiv.org/abs/2504.19413),
[LangGraph](https://docs.langchain.com/oss/python/langgraph/persistence) and
[LMCache/CacheBlend](https://docs.lmcache.ai/kv_cache_optimizations/cacheblend.html).
The [novelty review](RESEARCH_DIRECTIONS.md) also covers counterfactual-memory work.
Packaging these capabilities alone is not a sufficient research contribution.

The two highest-value next experiments are:

1. Test saved decisions and tool procedures on **unseen tasks** after source
   corrections, deletions and tool-version changes. Compare ordinary JSON with
   identical filtering, an established memory system, and the older Native
   Memory cases. Count stale advice, unnecessary invalidation, task success and
   the cost of creating/verifying memories. Reproduce the old counterfactual
   regression before claiming to fix it.
2. Replay realistic multi-session edits, reranked retrieval, restarts and model
   switches against ordinary exact-prefix caching with **matched token and
   retention budgets**. Charge writes, misses, construction, loading and startup;
   measure full-sequence cost, stale hits, storage growth and repeated latency
   distributions. A clean isolated serving benchmark is needed for speed claims.

The work is promising as an SDK and as the basis for a memory-validity study.
Publication readiness and originality remain unproven.

## Evidence limits and reproduction

Runs used an Apple M4 Pro with 48 GiB in an ordinary desktop session. The
[environment note](runs/2026-12-27-environment.json) records a mid-run swap
observation; no initial baseline was captured, so it cannot be attributed to
these experiments. No OS cache flush, repeated timing trials, temperature/power
instrumentation, throughput test or population-level confidence claim is present.
Initial method order rotated; immediate repeats always ran fresh, disk, hot.

The records are synthetic, writes explicit, and answers greedy. The two new
model tests use Qwen3 implementations with different weights/sizes, not a broad
architecture sample. There is no automatic memory extraction, real-user
longitudinal evaluation, model training or API-provider integration here.

Install the package/native prerequisites from [README.md](README.md), configure
the local model paths using [exploration-models.example.json](exploration-models.example.json),
and use one shared GPU lock for all local model work. Each run output must be new:

```bash
python -u experiments/run_exploration.py \
  --config models.local.json --output runs/my-exploration
python -u experiments/run_retrieval_followup.py \
  --config models.local.json --original runs/my-exploration \
  --output runs/my-qwen-retrieval
python -S experiments/run_handoff.py --output runs/my-handoff
python -S experiments/verify_exploration.py \
  --primary runs/my-exploration --followup runs/my-qwen-retrieval \
  --handoff runs/my-handoff --advice runs/my-absent-optional-advice \
  --environment runs/my-absent-optional-environment.json \
  --output runs/my-analysis.json
```

Verify the published JSON evidence without loading any model or binary cache:

```bash
python -S experiments/verify_exploration.py --output /tmp/nmem-analysis.json
```

Use `--check-current-sources` only when verifying the frozen implementation; a
legitimate later source edit need not invalidate historical receipts. The
primary experiment source was checkpointed at `d63902c` before inference. Later
commits add evidence, documentation, the explicit follow-up and verification.
Binary memory files, tensors, weights and machine-local configuration are
excluded from Git; the synthetic sources and every model prediction are retained.

Evidence directories: [primary](runs/2026-12-27-exploration/),
[Qwen replication](runs/2026-12-27-qwen-retrieval/),
[handoff](runs/2026-12-27-handoff/) and
[advice lifecycle](runs/2026-12-27-advice-lifecycle/).
