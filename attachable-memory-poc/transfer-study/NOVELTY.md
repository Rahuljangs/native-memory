# Procedural transfer and memory validity: novelty audit

Checked **2026-12-27** against primary papers, author repositories and official documentation. This is a bounded audit of eight core works/systems, with paper and implementation evidence paired where available. It is not an exhaustive search or an acceptance prediction. The literature audit itself used source inspection, not model or benchmark execution. A subsequent actual-core SEPM integration is documented separately in [SEPM_BASELINE.md](SEPM_BASELINE.md), including its explicit seeding limitations and CPU receipts. Other public entrypoints establish implementation availability, not successful local reproduction. Conference acceptance is not inferred from arXiv comments or repository badges.

## Assessment before the transfer experiments

Saving a procedure, moving it between models, attaching dependencies and removing it after a change are useful capabilities. None is, by itself, a new research contribution. The new study should ask:

> On genuinely unseen tasks, can a memory policy prevent harmful reuse after source or tool changes while preserving useful procedures, at a measured cost, without receiving privileged validity labels?

The existing exploration established explicit-state behavior and cache lifecycle mechanics on synthetic fixtures. It did not establish unseen-task procedural transfer or superiority to established memory managers. An equally filtered JSON representation produced the same model input. A result that remains equal to this control supports implementation correctness and portability; it does not show that the file format improves reasoning.

## Eight core sources and what they rule out

### 1. Truth maintenance: dependency retirement has a long history

Jon Doyle's [A Truth Maintenance System, MIT AI Memo 521](https://dspace.mit.edu/entities/publication/5377b306-4ecc-4687-b1f5-78cbb4a0543a) records reasons for beliefs and revises them when assumptions change. This is the fundamental prior-art objection to claiming that dependency-based retraction itself is new.

Our version checks are a narrower engineering mechanism: they can invalidate a derived artifact when a declared input changes. They do not establish that the declared dependency set is complete, the source true, or the procedure applicable. A changed revision may also be semantically harmless. Compare an ordinary JSON/SQLite dependency checker directly, and measure unnecessary retirement as well as stale reuse.

### 2. MemP: the closest established procedural-memory baseline

[MemP, v4](https://arxiv.org/html/2508.06433v4) builds procedures from trajectories, retrieves them for later tasks and studies updates including successful-trajectory validation and failure-driven adjustment. It also studies transfer between models. Procedure construction, refinement and cross-model reuse are already central to this work.

The [author implementation at the inspected commit](https://github.com/zjunlp/MemP/tree/3066a1b280a39c7433ae37d9a745861903a5d3c4) contains `ProcedureMem/run_memp_offline.py` and `run_memp_online.py`. The inspected runner imports ALFWorld and assumes dataset/trajectory paths; configuration includes model and embedding services. Its README's installation-directory spelling does not match the actual `ProcedureMem` directory. This is real released code, but not a verified drop-in local baseline. Porting its policy to our task requires a disclosed adapter; a homemade retrieve-only approximation must not be called the published MemP method.

### 3. SEPM: dependencies, applicability and retirement are direct overlap

[SEPM](https://arxiv.org/html/2610.14515) represents collaborative procedures with task dependency graphs, aligns execution with evidence, and evolves procedures through refinement, specialization and retirement. Its prerequisites concern coordination and execution state, so it is not identical to a file's exact record-revision check. Nevertheless, broad claims about dependency-aware procedural memory or retiring inapplicable procedures overlap substantially.

The [inspected author repository](https://github.com/cookieApril/SEPM/tree/c26a545cf135d219a97340fbb7a139e0dba70a2e) has a Python package, tests, `examples/end_to_end.py` and a `sepm-benchmark` entrypoint. Its core declares Python 3.10+ and Pydantic; the README distinguishes model-free mechanism checks from model-driven evaluations. The subsequent [actual-core comparison](SEPM_BASELINE.md) matches the shared exact-binding policy on 72/72 task/mode pairs using native context-condition filtering, with persistence and explicit host-requested retirement checks. Its supplied annotations, whole-versus-component mapping and disabled causal gate during seeded publication are disclosed. This is a mechanism comparison, not reproduction of the paper's multi-agent task results, and directly rules out treating the mere presence of dependency filtering as unique to `.nmem`.

### 4. COUNTERMEM: verified source experience can still transfer badly

[COUNTERMEM](https://arxiv.org/html/2609.31874) checks alternative actions with executable evaluators, stores corrections and reuse conditions, and learns when to select or skip a memory. It explicitly examines harmful application of valid corrections to unsuitable decisions. Thus, verifying a procedure once and demonstrating negative transfer are not new categories.

The checked paper says code will be released upon acceptance; no executable author release was established in this audit. Treat this as close conceptual prior art, not a completed runnable baseline. Its training and memory-construction costs also differ from our explicit record writes. Our temporary overrides are not this method's verified counterfactual construction or learned selection policy.

### 5. AgingBench: revision and lifecycle evaluation already exists

[AgingBench, revised November 2026](https://arxiv.org/html/2605.26302) evaluates evolving memories using temporal dependencies, revision failures, maintenance events and interventions that distinguish writing, retrieval and utilization problems. A general claim to introduce memory-lifecycle evaluation would be too broad.

The [author repository](https://github.com/VITA-Group/AgingBench) documents installable benchmark code, custom memory-policy/agent interfaces and local-model configurations. Some agent integrations are explicitly described as stubs or only parse-tested; an interface's existence does not prove live compatibility. It is a stronger external validation target than only adding more permutations of our six policy templates. An adapted procedural/version-shift scenario must be labeled an extension rather than a canonical AgingBench result.

### 6. LibEvoBench: API-version errors already have a dedicated benchmark

[LibEvoBench, v2](https://arxiv.org/html/2606.25402v2) evaluates API calling, identification and signature knowledge across library versions, separating stable from evolving APIs. It compares version hints and documentation. This prevents claiming that version-conditioned tool/API evaluation is itself new.

The [inspected author repository](https://github.com/JetBrains-Research/LibEvoBench/tree/d97a81658a9a4e7a97cfe17d5b80d4daf3d022a1) includes an evaluation package, scripts and prompts. Our proposed question differs: whether *previously saved experience* helps or harms later actions after a change. Use real compatible and breaking changes for external validity, with current documentation supplied equally to all methods. A renamed toy parameter alone is a functional check, not evidence of general API evolution competence.

### 7. Mem0: an actual memory manager, not merely a brand on a vector store

The inspected official [Mem0 implementation](https://github.com/mem0ai/mem0/blob/main/mem0/memory/main.py) distinguishes `infer=True`, which uses model-based extraction/update decisions, from `infer=False`, which stores raw supplied memories. It also contains an explicit procedural-memory path, with a comment about possible removal in a future breaking release.

Record the exact installed version, code path, embedding provider, memory model and configuration. Raw insertion with a custom deterministic filter is a valid **Mem0 storage control**, but it does not evaluate automatic extraction or the full published system. Conversely, comparing automatic Mem0 extraction with hand-authored oracle dependencies only in `.nmem` confounds extraction quality with validity policy. Evaluate those stages separately or give both systems the same annotations.

### 8. LangGraph: a strong infrastructure control

[LangGraph's official persistence documentation](https://docs.langchain.com/oss/python/langgraph/persistence) separates thread checkpoints from cross-thread stores and supports continuity, recovery and time travel. Its in-memory examples do not survive process restart; persistent backends are needed for a durability comparison.

This is an appropriate established implementation for the same explicit state and filtering contract. It does not automatically supply a superior procedural-learning algorithm. Report it as a store/checkpointer control unless an actual memory-management policy is implemented and identified. Matching its behavior would demonstrate that `.nmem` provides a compact common container, not a new persistence principle.

A-MEM is adjacent context rather than a ninth core comparison here: the [earlier audit](../RESEARCH_DIRECTIONS.md) covers its linked notes and memory evolution. For this study, a procedural system such as MemP/SEPM and a lifecycle benchmark are closer to the proposed claim than a generic note-organizing system alone.

## Minimum interpretable comparison

Keep the answer/task model, tool interface, event stream, visible current metadata, retrieval opportunity, token budget and decoding settings controlled. Name each arm by what actually executes:

1. **No procedural memory:** current task and available tool documentation only. This establishes whether old experience adds value at all.
2. **Unfiltered saved experience:** the same source procedures without retirement. This exposes stale-memory harm, but is an intentionally weak control.
3. **JSON plus identical validity policy:** the same procedure, declared dependencies and filtering as `.nmem`. This is the decisive null for a file-format claim.
4. **`.nmem` plus that policy:** source records and artifact eligibility through the shipped implementation. Equivalent rendered input should be expected to yield equivalent model behavior.
5. **Actual established implementation:** at least one identifiable Mem0/LangGraph path now, and an actual procedural-memory policy for a later research-strength claim. Distinguish adapted components from full author methods.

Also test a simple **retire everything on any change** policy and a **tool-version-only** gate where applicable. Otherwise, fewer stale actions can hide an overconservative system that discards all useful experience. A declared-dependency oracle is an informative upper bound, not evidence that dependencies can be discovered reliably. If all systems receive oracle dependencies, describe the experiment as controlled applicability enforcement.

For systems that learn their own memories, give every system the same source trajectories and update notices, then charge extraction, embedding, validation and maintenance. Free hand-written procedures or perfect validity labels must not be supplied exclusively to our method.

## What makes transfer meaningfully unseen

Split memory construction, development and evaluation before observing test responses. Distinct task IDs, entity names or random numbers do not establish structural novelty. Hold out task compositions, tool/API families or change patterns where feasible; explicitly name whichever level is actually held out. Keep evaluation labels and future changes out of memory construction.

Include stable conditions, irrelevant edits, relevant fact corrections, deletions, compatible version upgrades, breaking signature changes and behavior changes under unchanged signatures. A semantic compatibility rule can retain useful experience across a harmless version bump; an exact-version rule may needlessly discard it. Hidden changes require detection or revalidation, not a claim of guaranteed validity from unchanged metadata.

Evaluate the generated action with an independent executable task oracle. A tool call that parses or executes is not necessarily correct. Count successful repairs after a rejected stale procedure separately from merely refusing to act. Abstention can be preferable to a harmful action, but it is not automatically task completion.

Report task success and failures by shift type, plus:

- **Harm from memory:** paired tasks solved without the old procedure but broken when it is supplied.
- **Benefit from memory:** paired tasks rescued by the old procedure when its prerequisites still hold.
- **Retirement errors:** stale procedures admitted and valid procedures unnecessarily discarded.
- **End-to-end cost:** building and checking procedures, ingestion, updates, retrieval, retries, storage and model calls; keep optional KV acceleration separate from selection quality.

These are proposed analysis definitions, not claimed new metrics. Repeated variants from one template should not be treated as independent evidence of broad generalization.

## Novelty and paper-readiness decision after the runs

**Engineering result only:** `.nmem` and identically filtered JSON match; an unfiltered baseline fails; explicit dependency changes are detected. This is useful reproducible evidence that the contract works. It is ordinary dependency maintenance applied to agent memory, even if its implementation is convenient.

**Potential empirical contribution:** a well-controlled study reveals a reproducible, previously undercharacterized failure across actual memory systems on realistic unseen tasks and version changes, with an external evaluation and diagnostic controls. It must identify how the failure differs from MemP/SEPM applicability and retirement, AgingBench lifecycle failures and LibEvoBench version confusion. A new combination of old benchmark axes is not automatically sufficient.

**Potential method contribution:** a concrete mechanism discovers, verifies or revises dependencies/applicability conditions with less privileged information, improves the task-success versus stale-use versus unnecessary-retirement tradeoff, and survives matched JSON/infrastructure controls and close procedural baselines. A useful cost advantage could support a systems contribution if it persists under matched capacity and full lifecycle accounting. These are hypotheses, not current capabilities.

**Not ready for a strong originality claim:** only toy schema swaps, one template family, an oracle-gated winner against ungated systems, unavailable baselines described as tested, or improvement attributable solely to a different prompt/model/retriever. Preserve these results as an exploratory technical report and state exactly what remains untested.

After experiments, the verdict should explicitly separate **functional correctness**, **measured benefit**, **external validity**, **novelty against close work** and **remaining validation**. No acceptance probability or publication guarantee follows from a successful run. The current justified position is a promising explicit-state SDK and a testable memory-validity hypothesis; paper readiness depends on the new evidence.
