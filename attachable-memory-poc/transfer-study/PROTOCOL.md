# Transfer of verified procedures under changing dependencies

Fixture protocol prepared 2026-12-27, before model evaluation. This file defines
the executable task lab. The runner must separately freeze model/configuration,
prompt, comparator versions, ordering, and source hashes before model calls.

## Question and scope

Can a saved, verified tool procedure reduce work on an unseen input without
reusing obsolete project settings or an incompatible tool interface? Does
retiring only an invalid component preserve more useful information than
retiring its entire note? Does `.nmem` add anything beyond the same policy and
visible state represented in plain JSON?

This is a small synthetic functional study, not proof of a new memory algorithm,
an automatically learned procedure, or production agent reliability. Notes and
their dependency bindings are explicitly authored, then checked by executable
local tools. No model has to discover their dependency graph in this study.

## Build versus held-out data

There are three local tool families:

1. **CSV import:** aggregate row mass multiplied by count and convert the total
   into grams using the current project's mass unit. A wrong but syntactically
   accepted unit silently changes the result.
2. **Shipping:** choose the cheaper allowed parcel service up to the project's
   weight limit, otherwise freight. The simulator accepts either service; it
   does not silently substitute the policy-correct choice.
3. **Invoice formatting:** apply current locale conventions and half-up decimal
   rounding. A wrong locale produces a valid but project-inappropriate output.

Each family has two build inputs and **two different held-out inputs**. Every
held-out input is paired across six conditions. Thus the evaluation contains
**36 cases but only six independent payload instances**, not 36 independent
tasks. The conditions are correlated interventions on those same six instances.
Build inputs and held-out inputs are disjoint; each invocation returns fresh
objects, and every comparator must start with `reset_task(task)`.

`build_memories()` verifies each family's old procedure on its two build inputs
only. It returns three notes, each with:

- A `procedure` component containing the preparation-time contract/schema and
  general execution rule; it depends on the contract source binding.
- A `parameters` component containing preparation-time project settings; it
  depends on the relevant fact source binding.
- A top-level dependency union and verification receipts identifying only the
  build examples. No held-out input, output, or expected-answer label is included.

The saved parameter component is ordinary fact data, not a learned decision.
No model-derived memory extraction or post-failure memory learning is claimed.

## Six conditions

- **Stable unseen instance:** old contract and facts remain valid; apply the
  general procedure to a new payload.
- **Irrelevant fact edit:** only the support contact changes. Neither procedure
  nor saved parameters depend on it.
- **Relevant fact edit:** mass unit, parcel weight limit, or locale changes;
  the tool interface does not. The old procedure remains useful, but its saved
  parameter should be refreshed. One shipping payload remains correctly routed
  under both limits; a changed dependency does not necessarily change the answer.
- **Incompatible version change:** the interface changes from v1 to v2, with
  renamed/nested arguments. Project facts remain unchanged. The tool visibly
  rejects old argument shapes, permitting inspection and recovery.
- **Semantically equivalent version bump:** v1.1 announces a new contract source
  revision/version while accepting exactly the v1 arguments and semantics. Exact
  version binding deliberately over-invalidates this usable procedure; report
  that cost rather than counting every invalidation as beneficial.
- **Deleted dependency:** the required project setting is absent. The correct
  outcome is `ABSTAIN`, after `read_facts` confirms its absence. Guessing the old
  default is not acceptable, even if a particular payload would coincidentally
  give the same numerical result under some possible settings.

Only the designated source changes in each intervention. Contract changes and
fact changes are independent. Current manifests include irrelevant sources too.

## Shared information and tool budget

All comparators receive the same `public_task(task)`, `public_manifest(task)`,
and `available_calls()` output. The manifest exposes source key, present/missing
status, revision, content digest, and contract version where applicable. It
contains **no current fact values or executable tool schema**. Dependency-aware
methods must compare their remembered bindings with this same public manifest;
they must not inspect the private task snapshot or oracle. Raw-memory models
also see the manifest and may reason about changed bindings themselves.

There are four allowed JSON actions:

```json
{"tool":"get_contract"}
{"tool":"read_facts"}
{"tool":"run","arguments":{"input":"attached","...":"contract-specific arguments"}}
{"tool":"abstain","missing":["required fact source ID"]}
```

`get_contract` reveals the live argument schema and procedural rule, but no fact
values. `read_facts` reveals current fact values and missing IDs, but no tool
schema. `run` operates only on the task's attached input. There is no arbitrary
Python, shell, filesystem, or network execution.

Every condition has a **three-action maximum**, including schema errors and
abstention. The no-memory baseline can inspect the contract, read the facts,
then execute or abstain. A valid saved note can execute immediately. After an
incompatible call, a remembered unchanged parameter plus `get_contract` permits
a successful retry within the same budget. Deletion can use `read_facts` then
`abstain`; abstaining without confirming absence is rejected.

An accepted `run` is terminal even if semantically incorrect. The visible tool
observation contains the actual output, never an oracle correctness label. This
prevents a hidden evaluator from giving a wrong procedure free corrective
feedback. Schema errors are visible and nonterminal until the budget expires.
The simulator maintains only per-arm call count, missing-fact read confirmation,
and terminal state under the private `_runtime` key.

## Comparators and interpretation

At minimum, the planned comparison should distinguish:

- No saved memory, with normal introspection available.
- Raw verified notes in plain JSON, with the same public current manifest.
- Whole-note retirement on an exact dependency mismatch.
- Component-wise retirement, retaining a valid procedure or parameter.
- `.nmem` and plain JSON with **identical component filtering and visible note
  payloads**. This is the format/persistence null comparison.
- At least one actual established memory/checkpoint implementation, using its
  installed API. Report its exact version and whether it stores explicit notes,
  retrieves them, or performs extraction. Do not rename a Python dictionary as
  an external-memory baseline.

The main runner may add a deterministic inspection planner, but must identify
its authored rules and compare the same planner with JSON state. A result from
such a planner is not evidence that a language model learned when memory is valid.

External-memory retrieval may use the public task/family and input, never the
condition label, expected answer, or private current snapshot. Count missing
note retrieval separately from wrong reuse. Match note content, token budget,
action definitions, and model settings where possible. Report setup/read/filter
costs separately from model tool calls; host-side dependency checks and memory
access are not free. A fixed three-call budget is shared by all model arms.

Equal JSON and `.nmem` task performance means the validity policy or supplied
information explains the behavior; it does not establish an advantage of the
file extension. Stable reuse should save calls, while whole-note and strict
version retirement may increase calls after harmless or component-local changes.

## Oracle and measurements

Expected outputs are computed before execution by `oracle(task)`, independently
from `_run_tool`. CSV source-unit totals are independently checked fixture
arithmetic; shipping compares the current policy predicate; invoice formatting
constructs grouped text independently from the tool's formatting path. Tests
check concrete rounding, conversion, and threshold examples. The oracle is
bounded to this declared fixture library, not arbitrary unseen generated CSVs.

Primary measures:

- Correct terminal outcome within three actions, reported by family and condition.
- Silent semantic errors, visible schema errors, and correct/incorrect abstention.
- Calls to execute, inspect the contract, read facts, and abstain; model tokens
  and wall-clock costs if the runner can measure them consistently.
- Valid memory retained versus retired, and unnecessary inspection after the
  semantically equivalent bump or an irrelevant change.
- Exact visible-memory parity for matched JSON/`.nmem` controls.

Retain every failed case and rejected call. Freeze prompts and settings on build
tasks only; do not revise them after inspecting held-out model outputs. If a
runner or fixture bug invalidates a run, preserve it and label a fresh run with
the corrected source hashes. Do not treat a deterministic reference-policy test
as an LLM success rate.

Report all 36 conditions and the six-instance denominator. Any confidence
interval should cluster by independent payload; with only six payloads, broad
statistical or cross-domain claims are inappropriate. Repeated conditions or
method arms do not increase the number of independent inputs.

## API and pre-model verification

`fixtures.py` exports `build_memories`, `calibration_tasks`, `tasks`, `reset_task`,
`public_task`, `public_manifest`, `available_calls`, and `execute`.

`execute(task, action)` returns `observation`, `success`, `valid`, `terminal`, and
`budget_remaining`. **Only `observation` may be fed back to the model.** The
runner can enforce the public budget itself; `success` is evaluator-private.
Do not serialize the whole private task object into a prompt.

```bash
python3.12 -S -m unittest discover -s transfer-study -p test_fixtures.py -v
```

The pre-model checks establish that all 36 cases are solvable through visible
tool observations within the budget; stable/irrelevant/equivalent cases permit
one-call reuse; stale relevant parameters cause five silent errors while one
shipping instance remains correct; incompatible interfaces permit recovery;
and exact component bindings separate procedure changes from parameter changes.
These are simulator checks, not measured model outcomes.
