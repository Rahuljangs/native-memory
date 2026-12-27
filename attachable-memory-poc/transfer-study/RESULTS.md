# Saved procedures after facts and tool versions change

Study date: 2026-12-27. Protocol and comparator construction were checkpointed
at `94cef739407e52b529041465f8d874c4d87cd537` before held-out inference.

## What the comparison establishes

The tested implementation can persist verified procedure components, invalidate
the components whose declared sources changed, and preserve unaffected ones.
All **588 prepared candidate rows** match the independent reference selection:
126 each for persisted JSON, `.nmem`, Mem0 and LangGraph, and 84 for SEPM's two
native applicability modes. These include six build inputs and 36 held-out
conditions. They are functional checks, not 588 independent reasoning trials.

The **JSON control is equal**: after the same policy, every visible memory
payload is identical to `.nmem`. Actual SEPM native applicability selects the
same payload too. Mem0 and LangGraph preserve the explicit note through source
updates; applying the shared dependency filter produces the same selection.
This supports interoperability and the correctness of this implementation.
It supplies no evidence that the `.nmem` extension improves reasoning.

Whole-note retirement removes all saved information in 24/36 held-out conditions.
Component retirement preserves the unchanged component in all those cases.
Both preserve the full note on stable inputs and irrelevant edits. Both also
retire an otherwise usable procedure after the deliberately harmless v1.1
version bump. Exact source matching cannot infer semantic compatibility.

## Qwen3-14B: completed primary model run

Across the same 36 conditions, success / total tool calls / accepted wrong runs:

- No saved memory: **26/36**, **108** calls, **4** accepted wrong runs.
- Raw saved note: **27/36**, **62** calls, **6** accepted wrong runs.
- Whole-note retirement: **28/36**, **88** calls, **2** accepted wrong runs.
- Component retirement: **26/36**, **84** calls, **2** accepted wrong runs.

There are **96 unique executed episodes and 238 actual model calls** in this
held-out run. Policy totals reuse explicitly aliased traces and must not be
summed to estimate actual inference count. The four policies represent 144
task-policy cases over six independent input instances.

The condition-level effects point in different directions:

- **Stable and irrelevant edits:** each saved-memory policy solves 6/6 using
  eight calls in each condition; no memory solves 5/6 using 18 calls. Reuse helps
  on new input values when the saved information remains applicable.
- **Changed relevant facts:** raw notes solve 3/6; both retirement policies solve
  6/6. Component retirement uses 14 calls versus whole-note retirement's 18.
  This is a clean local benefit for retaining the still-valid procedure while
  refreshing its parameters.
- **Incompatible version:** raw notes solve 6/6 after inspection/recovery, whole
  retirement 5/6, and component retirement 4/6. Every policy uses 18 calls here.
  Removing a stale schema did not guarantee better model execution.
- **Harmless version bump:** raw notes solve 6/6 with eight calls; whole
  retirement solves 5/6 with 18, and component retirement 4/6 with 18. Strict
  version binding discards useful information and introduces unnecessary work.
- **Deleted setting:** every policy scores 0/6 under the strict tool contract.
  Raw memory produces three accepted wrong runs and three invalid abstention
  calls; the other policies produce six invalid abstention calls and no accepted
  wrong runs. Avoiding a bad action is distinct from completing the task.

Against raw memory, component retirement rescues **three** task conditions but
harms **four**. Against no memory, it rescues two and harms two, with 20 fewer
calls among the 24 conditions both solve. Thus it is neither an accuracy win
overall nor a uniformly better reuse policy. Whole-note retirement rescues two
conditions versus no memory and harms none in this small run.

One concrete regression is shipping case T16: raw memory tries the old schema,
reads the new contract after rejection, and succeeds. With only the parameter
component retained, the model supplies task-data fields as arguments, reads the
contract, then still emits invalid fields. This is an observed representation
effect, not proof of a general cause. Qwen also omits the required `missing`
field in its abstention calls. All failures remain in the raw receipts; no
held-out-driven prompt repair was performed.

## Tacit-4B: weak tool-adherence replication

Across the same 36 conditions:

- No saved memory: **9/36** correct, **108** calls, **27** schema errors.
- Raw saved note: **0/36** correct, **108** calls, **66** schema errors.
- Whole-note retirement: **6/36** correct, **108** calls, **42** schema errors.
- Component retirement: **2/36** correct, **106** calls, **49** schema errors.

All four policies have zero accepted wrong runs, largely because unsuccessful
calls are rejected. This is not evidence of stronger memory safety. There are
**96 unique held-out episodes and 286 actual model calls**. The same fixed
prompt and decoding were used; no Tacit-specific tuning followed Qwen's results.

The tool-adherence problem was already visible on build inputs: no memory
solved 1/6 and the saved-note aliases 0/6. Examples include copying
`["parcel","freight"]` as the argument instead of selecting one scalar,
submitting task input fields as the tool schema, and omitting required run or
abstention fields. JSON parsing itself succeeds; the calls violate the tool
contract or fail to finish within budget.

This is a retained negative stress test of the checkpoint/prompt/interface
combination. It does not replicate a general memory-quality benefit and does
not isolate storage quality. Do not pool these results with Qwen into one
headline success rate. A separately frozen standard-JSON-Schema/constrained-call
ablation is the immediate next control; it must not retroactively repair this run.

![Held-out policy outcomes and tool calls](figures/transfer-overview.png)

[SVG](figures/transfer-overview.svg) and [PDF](figures/transfer-overview.pdf) exports are available,
along with the [condition-level figure](figures/transfer-conditions.png). These visualize
the same six independent inputs, paired across conditions; there are no
confidence intervals or significance claims.

## Controls and interpretation

Four policies use the same model, task, current manifest and three-action budget:
no memory, raw note, whole-note retirement and component retirement. The raw
policy's model can inspect the manifest itself; it is not denied change notices.
Every task is solvable without memory by reading the contract and facts before
executing. The notes supply general rules and settings verified on build inputs.
They contain no held-out inputs or answers and were not learned by a model.

The held-out set has **six independent input instances**, repeated across six
conditions: stable, irrelevant edit, relevant fact edit, incompatible tool
version, harmless version bump and deleted setting. The three families are CSV
mass aggregation, shipping-policy decisions and invoice formatting. Families,
procedural structure and change categories are known. These results do not
establish transfer to an unseen tool family or production workload.

The authored shipping rule mentions v2 code meanings even in v1 notes, although
the future `service_code` argument field is absent from the old schema. The
version-change arm therefore measures adaptation to a changed call shape within
a known family, not discovery of wholly unseen API semantics. Both local models
use the Qwen3 architecture: this is checkpoint/size replication, not evidence
across unrelated model architectures.

Dependency annotations are authored and correct, and a current manifest is
supplied to every arm. Discovering those dependencies, detecting unannounced
changes, and obtaining trustworthy current manifests are outside the measured
cost. The models generate JSON text; grammar-constrained/native function calling
is not used. The three-call budget and strict schema validation can expose
formatting and recovery failures in addition to harmful stale-memory reuse.

The main comparison routes by the public tool family, keeping retrieval fixed.
Separate native semantic retrieval found the matching note first in 36/36 cases
for both Mem0 and LangGraph, but this repeats only **three distinct queries**
over three notes and source-binding records. It is an integration check, not a
retrieval benchmark.

Mem0 2.2.1 uses explicit writes with `infer=False`; LangGraph uses the actual
SqliteStore 3.2.0. Neither comparison evaluates an automatic memory-writing
agent. SEPM uses its actual native applicability filtering at commit
`c26a545cf135d219a97340fbb7a139e0dba70a2e`, seeded with authored procedures and
the causal publication gate disabled. This is not a reproduction of SEPM's
complete training or multi-agent evaluation. Details and source links are in
[BASELINES.md](BASELINES.md) and [SEPM_BASELINE.md](SEPM_BASELINE.md).

Exact duplicate initial messages within a task share one recorded model trace.
Equivalent backend payloads are joined to that trace only after equality checks.
They are **not separately run backend-quality trials**. Runtime timings describe
a shared Apple M4 Pro desktop, with source/model hashing during the run; they
are not isolated server latency measurements. Tool-call counts include failed
actions. A one-call wrong answer is not an efficiency win.

## Separate real-library upgrade pilot

A bounded post-observation pilot tests actual NumPy 1.26.4 versus 2.0.2. It is
separate from the frozen LLM study and does not evaluate a `.nmem` intervention.
Its inputs, repair and controls were frozen before executing its arithmetic
cases, based on documented scalar-promotion changes.

The saved expression `np.int8(a) + b` passes both easy build inputs in both
versions. On six different held-out pairs it falls from **6/6 to 3/6** after
the upgrade: two accepted wrong results with RuntimeWarnings and one visible
OverflowError. For example, `110 + 30` changes from int64 `140` to int8 `-116`
with an overflow warning. These are warned errors, not silent ones.

The predeclared repair `np.int64(a) + np.int64(b)` passes all tested inputs in
both versions, as do the unaffected-operation controls. The repair was authored
from documentation, not discovered by an agent. All tested sums fit int64.
The 64 recorded operations reuse eight input pairs; there are only six held-out
pairs. [Raw receipts, protocol and verification](real-api-pilot/README.md) retain
the actual dtypes, values, warnings, exceptions and runtime hashes.

This illustrates why passing a few easy replay tests does not establish that a
stored procedure remains applicable at an unseen boundary. It also shows why
retiring everything after a version bump discards still-correct operations.
This documented NumPy behavior is not a new bug or research discovery.

## Novelty verdict

**The current evidence does not support a strong new-method claim for an
ACL/NeurIPS main-track paper.** Persistent memory, procedural transfer,
applicability conditions, dependency retirement and API-version evaluation all
have close prior work. The actual SEPM and matched JSON null comparisons make
this especially concrete. The [bounded novelty audit](NOVELTY.md) covers MemP,
SEPM, COUNTERMEM, AgingBench, LibEvoBench, truth maintenance and infrastructure
controls, with primary sources. This is not an exhaustive novelty search or an
acceptance prediction.

The present contribution is a reproducible engineering prototype and a small
controlled study of memory-selection behavior. The portable container remains
useful as a host integration and evidence format. No learned dependency
discovery, semantic compatibility detection, generic tensor transfer or broader
reasoning improvement follows from these results.

The prioritized next experiment is [budgeted revalidation across real library
upgrades](NEXT_EXPERIMENT.md): construct memories from old-release trajectories,
withhold entire library families during policy tuning, remove perfect source
bindings, and compare selective checks against full replay, trace-based test
selection and matched JSON/SEPM. Count validation costs and silent failures.
Passing a few probes yields a scoped receipt, not a proof of compatibility.

## Verification and retained development attempts

The final [machine-readable analysis](evidence/analysis.json) passes **11,249
offline checks** across candidate selection and all four completed build/held-out
model runs. It replays actual tool actions and verifies prompts, aliases,
coverage and scoring; it does not regenerate inference or prove measured timing.
There are **192 unique held-out episodes and 524 actual held-out model calls**,
plus 24 final build episodes and 62 build calls. Each model still has only six
independent held-out inputs. Store-equivalent prompts are shared traces.

Development attempts remain preserved: the first Qwen build attempt failed
while serializing missing build metadata, and the second was stopped after five
completed episodes to clarify inspection-call syntax. Their protocols and
available receipts are labeled failed/superseded. Responses lost at serialization
or during termination are unavailable and excluded; no total-inference claim
includes them. Final Qwen build calibration and every held-out response remain
unchanged. External-store preparation pilots and their reset bug are similarly
preserved and identified by the clean candidate receipt.

Local validation also passed 176 repository tests (two skipped), 38 existing
PoC tests, 11 new fixture tests, eight verifier tampering/coverage tests, four
actual-package integration tests, and the separate 64-record NumPy receipt
verification. [Reproduction instructions](README.md) include the offline audit;
[runtime provenance](evidence/runtime-provenance.json) records exact local
model/backend files without paths or weights. The independent model-file hash
audit is filesystem provenance, not a per-episode capture of in-memory weights.
