# Next experiment: budgeted revalidation of saved procedures

Proposed **2026-12-27**, before the current transfer results are known. This follows [RUN_PLAN.md](RUN_PLAN.md) and [NOVELTY.md](NOVELTY.md); it is not an implementation or a novelty claim.

**Post-run prerequisite added after the Qwen result and Tacit calibration:** first
run a separately frozen interface ablation using standard JSON Schema and
schema-constrained tool calls, with explicit missing-component markers. Qwen's
omitted abstention fields and Tacit's poor tool adherence currently confound
completion rates. Compare that interface with the original on the same cases,
report it as a new post-observation experiment, and preserve this study unchanged.
Establish credible no-memory tool use before scaling the method comparison below.

## Prioritized question

**Can a policy choose inexpensive executable checks that preserve useful saved procedures across real library upgrades, while matching full revalidation's downstream correctness on unseen tool families?**

Prioritize this over unrestricted learned dependency discovery. Observed traces provide an auditable starting point; discovering complete dependencies from language alone introduces a second major failure source. A passing check produces a **scoped validation receipt**, not proof of semantic compatibility. The receipt records the tested input class, environment, checks, outcomes and expiry conditions; behavior outside that scope remains unknown.

This overlaps substantially with regression-test selection: [Ekstazi](https://users.ece.utexas.edu/~gligoric/papers/GligoricETAL15Ekstazi.pdf) already uses dynamic dependencies to avoid unnecessary tests. [LibEvoBench](https://arxiv.org/html/2606.25402v2) already evaluates version-dependent API use. The possible narrower contribution is evidence about *selectively reusing agent procedures under a validation budget*, including silent semantic errors and costs—not test selection, version awareness or receipts themselves.

## Executable pilot and split

Start with 30 small, multi-call procedures: ten each using NumPy, pandas and Pydantic. Candidate upgrade boundaries are NumPy 1.26→2.0, pandas 1.5→2.0 and Pydantic 1→2; pin runnable exact releases and transitive dependencies after an installation-only feasibility check. Use isolated Python environments and local files; no external services.

These are real behavioral shifts: NumPy documents changed [scalar type promotion](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html); pandas documents changed reduction defaults and removed arguments in its [2.0 release notes](https://pandas.pydata.org/pandas-docs/version/2.0/whatsnew/v2.0.0.html); Pydantic documents changed [validation and coercion behavior](https://docs.pydantic.dev/2.0/migration/). Include unaffected procedures within each upgraded library, signature-breaking changes, and changed behavior that still accepts a call. These categories are evaluator labels, never policy input.

Use three leave-one-library-out folds. Tune thresholds and prompts on two libraries; freeze them before testing the third. For the held-out library, construct memories from successful **old-release** trajectories only. Hold out downstream inputs, compositions and boundary cases from receipt construction. Sharing a library's old trajectories is the intended memory-learning opportunity; its upgrade outcomes remain withheld. Replicate the frozen policy on additional libraries before making broad generalization claims: this pilot has only three library clusters.

Keep a task's user-level objective fixed across versions. Independent evaluator tests encode that objective, not merely agreement with the old executable, since an upgrade may fix an old bug. A separate curator checks tests against authoritative documentation and runs both environments. Freeze all cases, including failures, before model evaluation.

## Proposed policy and information boundary

Every method receives identical old trajectories, build-time tests, observed runtime calls, package versions, current task and access to current documentation. No hand-labeled dependency graph, current source-value digest map, compatibility label or hidden test is supplied. Record limitations of tracing native extensions, dynamic dispatch and configuration reads.

The candidate policy scores uncertainty using observed calls, changed documentation/signatures and current input features. Within a fixed probe budget it selects build-time replay tests or boundary probes generated **before** viewing target-release outcomes. It may reuse a validated procedure component, request further inspection, or fall back to the common no-memory solver. A receipt expires after an environment change or an input outside its declared scope. Reuse across successive queries amortizes checks; count all construction and revalidation work. This prioritization rule must be specified and frozen before testing—not retrospectively chosen from successful probes.

## Decisive baselines

Use the same task model, evidence, solver, probe bank and action budget:

1. No memory with current documentation; raw saved memory; retire-on-version-change.
2. Signature/documentation compatibility heuristic, plus an LLM compatibility judgment with the same evidence and charged tokens.
3. Full replay of all available build checks, with memoized results per environment and input scope.
4. Trace-based affected-test selection with the same memoization, plus random selection at matched probe cost. A Python adaptation must not be called actual Java/JUnit Ekstazi.
5. The proposed selective policy in plain JSON and `.nmem`, and native SEPM supplied the identical inferred applicability receipts. Equal selections imply an implementation comparison, not separate reasoning gains.

Include a hidden-oracle selection upper bound only as a labeled diagnostic. Disable KV acceleration throughout.

## Outcomes and stopping rule

Sweep validation budgets; report downstream task success, accepted-but-wrong outputs, harmful memory reuse, unnecessary retirement, probe false acceptance/rejection, and total model tokens, tool calls and CPU time. Include unsuccessful receipt construction and repairs. Report cold cost and amortized cost at 1, 5 and 20 uses; do not assume repeated use. Pair outcomes and cluster uncertainty by procedure and library, not repeated queries.

Predeclare a development-selected operating point targeting at least 25% lower total validation cost than full replay, with no observed increase in silent errors and no more than a two-point task-success loss. Report uncertainty; this small pilot cannot certify those safety margins.

**Disproof:** the advantage disappears against trace-based selection or memoized replay; validation overhead exceeds saved work; compatible cases are merely discarded; hidden branches pass probes but fail downstream; improvements require oracle edges; or gains fail on held-out libraries. Any of these supports stopping or reframing as engineering. Even success warrants a broader prior-art audit and larger external evaluation before claiming a publishable method contribution.
