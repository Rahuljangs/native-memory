# Research directions beyond document RAG

Evidence checked on 2026-12-27. This is a research plan and novelty audit, not a report of measured results. It covers the four application PoCs being developed in this worktree; their results must be read separately.

## Main assessment

The useful abstraction is **portable application state with explicit lifecycle semantics and disposable model-specific acceleration**. A single file can preserve facts, revisions, provenance and optional native cache artifacts. This could help users change models, branch a decision, continue interrupted work, or reuse verified experience. File packaging, persistent memory, updates, checkpointing and KV reuse already have substantial prior art.

The strongest research question is narrower: **Can an attachable memory implementation preserve correct effective state across edits, hypothetical branches, restarts and model changes, while avoiding unnecessary prefill?** A convincing result needs correctness and end-to-end cost evidence against ordinary structured state and ordinary exact-prefix caching. Passing four demonstrations establishes feasibility; it does not establish a new memory algorithm or general improvement in reasoning.

The inspected README, `store.py` and `host.py` support a SQLite record/history store and a model-specific native-cache path. The worktree is adding selected-view dependencies. Portable JSON facts are not portable neural tensors. A source label is provenance metadata, not evidence that a fact is true. A namespace is not an authorization boundary, and deleting an active record while retaining history is not secure erasure.

## Six close primary sources

1. **[Letta Agent File](https://github.com/letta-ai/agent-file)** already packages persistent agent state, memory blocks, prompts, tools, model settings and history for export/import. Compatibility still requires framework mappings; its README identifies archival passages as an unsupported component. This directly limits any claim that a portable, attachable agent-memory file is itself new. Our potential distinction is the smaller data-oriented contract plus optional runtime-bound acceleration, not the general idea of agent portability.

2. **[Mem0](https://arxiv.org/html/2504.19413v1)** extracts and consolidates conversation memories, uses update decisions, and retrieves relevant information. Its graph variant marks conflicting relations obsolete while retaining information for temporal reasoning. Mutable memory and resolving conflicting accumulated history are established ideas. Our explicit writes avoid extraction errors in a controlled test, but that makes an automatic-memory comparison unfair unless extraction is evaluated separately.

3. **[A-MEM](https://arxiv.org/abs/2502.12110)** constructs structured notes, links them and evolves existing memory representations as new memories arrive. It evaluates across multiple foundation models. Organization, evolving memory and use with different backbones are not sufficient novelty claims. Its agentic organization is also more elaborate than this prototype's explicit key-value state.

4. **[COUNTERMEM](https://arxiv.org/abs/2609.31874)** is a September 2026 preprint that verifies alternative actions using executable world models, stores checked corrections and conditions for reuse, and learns a memory-use policy. An ephemeral value override in `.nmem` is a much narrower operation: it changes the supplied state without establishing a causal model, verifying an alternative outcome or learning a policy. Neither “counterfactual memory” nor reuse of verified corrections should be claimed as a new category here. The paper's conference comment is not evidence of acceptance.

5. **[LMCache / CacheBlend](https://docs.lmcache.ai/kv_cache_optimizations/cacheblend.html)** supports reuse beyond a shared prefix by selectively recomputing parts of repeated chunks. Native KV reuse and composition are existing systems work. Exact reuse of an unchanged selected prefix is a simpler case: our experiment should first establish correctness and lifecycle costs there. Independently cached chunks must not simply be concatenated and treated as equivalent to a joint causal prefill.

6. **[LangGraph persistence](https://docs.langchain.com/oss/python/langgraph/persistence)** separates thread checkpoints from long-term stores and explicitly supports continuity, interruption recovery, fault tolerance and time travel. A resumable agent is an established capability. `.nmem` could provide a compact interoperable substrate, but records alone do not implement a workflow engine or guarantee exactly-once external actions.

This is a bounded comparison with close work, not an exhaustive originality search.

## POC 1: portable facts and model handoff

**Impact:** carry a user's explicit project state to a different local model or host without repeating the conversation. Test downstream task completion, not merely whether the second model can print one stored fact.

**Required baselines:** no state; full history; a plain JSON/SQLite record set serialized with the identical prompt; an Agent File import/export route where compatible. Keep facts, question and token budget matched. Compare explicit data portability separately from native-cache compatibility.

**Evidence:** record and provenance preservation after export/reopen; task success before and after a model switch; preparation, first-use and repeat-use costs. A cache miss on an incompatible model should rebuild from source rather than silently reuse tensors.

**Disproof:** if the same JSON state gives the same task quality and comparable cost, `.nmem` demonstrates packaging and interoperability, not superior memory or knowledge transfer. One successful model pair does not establish universal compatibility.

## POC 2: effective state and hypothetical isolation

**Impact:** a planning assistant can use a changed budget, owner or deadline for one scenario without contaminating subsequent real-world answers. Explicit corrections should supersede obsolete values in current-state questions.

**Required baselines:** contradictory raw history; history plus an explicit latest-value instruction; plain JSON containing the same effective values; a plain dictionary with the identical temporary override. The latter two are essential: removing contradictions can explain a gain without any special file mechanism.

**Evidence:** factual updates, retractions, hypothetical questions, then factual questions after the hypothetical branch; persistent values and revision checked before/after. Include unknown fields, misleading old values, and questions asking about history. Current-state and historical questions need different evidence, so a latest-value view should abstain when history is unavailable.

**Disproof:** any persistent write or subsequent factual-answer contamination from an ephemeral branch fails isolation. Equal performance to matched JSON means state preprocessing explains the gain. Do not describe prompt-level scenario changes as causal reasoning, neural model editing or a new counterfactual-memory method.

## POC 3: selective views and cache survival under irrelevant edits

**Impact:** a busy project memory can change frequently while a stable, small working view remains fast. This is useful for task planning, personalized assistants and shared project state as well as retrieval.

**Required baselines:** selected records with cache disabled; identical selected records with ordinary exact-prefix caching; global-revision invalidation; dependency-aware durable caching. Report BM25 selection separately, with both actual retrieval and an oracle set, so retrieval quality is not credited to caching.

**Evidence:** edits to selected and unselected records, insertion/deletion, absent selected keys becoming present, delete/recreate cycles, process restart, model/template change, and concurrent edits. Rerun retrieval when the corpus changes: an old unselected record can become relevant, and a new record can outrank the old selection. Global BM25 statistics can also alter rankings. Validate the newly selected set before reusing its compiled prefix.

**Metrics:** answer/task quality, stale-answer rate, cache hits and invalidations, prefill work, load/serialization cost, p50/p95 time to first token, total completion latency and artifact bytes. Include cold construction and amortization across repeated queries. Prefill reuse does not eliminate decoding attention over retained KV.

**Disproof:** a relevant edit that produces a stale hit fails correctness; excluding construction/loading or only reporting warm hits fails the cost claim. If a standard content-addressed prefix cache matches the result, the contribution is lifecycle integration and evaluation, not a new caching algorithm. Identical visible text alone is insufficient if model, tokenizer, template, positions or preceding causal context differ.

## POC 4: resumable agent workflow

**Impact:** a model or process can stop midway through a local task, then another process/model continues from explicit task state and receipts instead of guessing from a transcript.

**Required baselines:** transcript replay; a deterministic SQLite task ledger with the same fields; a LangGraph checkpoint/store workflow. Match tool definitions and task information.

**Evidence:** interrupt before a tool call, after its effect but before its receipt is saved, and after saving progress. Use local reversible operations with independently observable outcomes. Record operation identifiers, pending/completed status and results; reconcile uncertain outcomes before retrying. Change the model on a subset of resumptions.

**Disproof:** duplicated actions, lost progress, invented receipts or continuation from a stale revision fail the workflow claim. Atomic writes to `.nmem` do not make a separate tool's side effect atomic with them. If the ordinary ledger matches, this is a portable workflow-state demo rather than a new agent-execution method.

## Optional fifth POC: verified procedural experience across new tasks

This is distinct from recalling facts or resuming the same task: reuse a tested tool procedure on a *new* task. For example, a local import tool has a particular schema/version requirement. After a failed attempt, verify a correction using a small executable test and store its preconditions, tool version, procedure and observed outcome. A different model then receives an unseen task using that tool; an incompatible tool version should cause the procedure to be skipped or reverified.

Use no memory, raw failure transcript, the same procedural note in plain JSON, and a manually supplied correct procedure as controls. Measure new-task success, repeated mistakes, tool calls and harmful negative transfer under changed preconditions. Freeze memories before held-out evaluation; count the cost of discovering/verifying them. COUNTERMEM already makes verified reusable corrections close prior art, so this would demonstrate a useful deployment capability, not establish the idea's novelty.

Only add this after the four core PoCs pass their matched controls. It is worth doing if it shows model handoff preserves useful verified experience while reliably retiring stale procedures; otherwise the simpler demonstrations already cover the file's practical value.

## Research decision

Prioritize state-correctness under edits/branches and the exact-prefix lifecycle experiment. These can yield a concrete, reproducible contribution if they expose failures in strong baselines and improve the quality/cost tradeoff under realistic mutation and restart workloads. Portable facts and resumable workflows are valuable impact demonstrations. A novel general-purpose memory architecture, universal tensor format, learned long-term memory or publication-ready improvement is not established by the current prototype.
