# Native Memory

**Compile a policy once, save the model’s attention state to disk, and reuse it for the next decision.**

[Try the compiler](#try-it-without-a-model) · [Check the measurements](#two-experiments) · [Run Tacit-4B](docs/reproduce.md) · [ContextLoft](https://github.com/Rahuljangs/contextloft)

![A release freeze overrides Mira’s publishing permission. Tacit-4B restores 322 cached tokens, processes 41 new ones and chooses DENY.](docs/decision-path.svg)

A release engineer normally has permission to publish. What happens during a freeze? Native Memory keeps the original rules, derives the current decision with links to the source records, and saves the resulting prompt as a model-specific key-value (KV) cache. The next call restores that cache and scores the supplied choices in one forward pass.

The diagram follows [a runnable Tacit-4B example](examples/decide.py). It checks that the scores for every choice match a fresh replay with the same sequence of model operations. The weights stay fixed.

## Try it without a model

From a fresh checkout on Linux or macOS, use Python 3.12. These commands use only the standard library.

```bash
git clone https://github.com/Rahuljangs/native-memory.git
cd native-memory
python3 examples/compile_policy.py
python3 tools/verify_results.py
python3 -m unittest discover
```

The [policy example](examples/compile_policy.py) runs the compiler on three versions of the same rule set. Add `--show-ledger` to see the exact text prepared for the model.

```text
Can Mira publish a release?

Maintainer policy        ALLOW    sources: policy, team
Higher-priority freeze   DENY     sources: freeze, policy, team
Equal-priority waiver    UNKNOWN  sources: freeze, policy, team, waiver
```

The final two rules have equal priority and opposite effects. The compiler preserves both and marks the decision unresolved. This example shows how the compiler handles conflicts. The optional [model run](docs/reproduce.md) uses the freeze case.

## Two experiments

Both studies used BF16 Tacit-4B on a 48 GiB M4 Pro with synthetic records. [Verify the numbers](tools/verify_results.py) from the included [case-level data](results/) or [run new measurements](docs/reproduce.md).

### 1. Can a saved prefix avoid repeated model work?

Across 48 manufacturing questions, mean warm request time fell from **621.1 ms to 219.3 ms** when the reader restored a saved policy instead of recomputing the full prompt. Both methods answered **42 of 48** correctly. Without the policy, the model answered 12 correctly.

The timing covers three calls per question per method. It excludes model loading and one-time compilation. A server already holding the prefix in memory was outside this comparison. [Read the latency study →](research/TYPED_DECISION_RESULTS.md)

### 2. What changes when the model sees derived facts?

A separate study used six record types and 96 held-out questions. The selected pipeline kept the source ledger, added derived facts and sorted the answer choices. Correct answers rose from **40 to 62** overall.

- **Current state** improved from 27/60 to 55/60.
- **Changed assumptions** fell from 13/36 to 7/36.

In one failure, a question asked the model to ignore an exception. The model still chose the current answer with 96.1% of the probability assigned across the offered labels. The old records were available, yet the model failed to use them. The compiled view remains opt-in.

Fresh inference with the same compiled facts also scored 62/96. The comparison measures the combined pipeline, so it cannot assign the accuracy gain to caching alone. [Read the accuracy study and failure analysis →](research/TYPED_DECISION_CHALLENGE_RESULTS.md)

## Explore the code

- [Attachable memory-file PoC](attachable-memory-poc/): a portable SQLite file
  with revisioned facts and optional model-specific Safetensors state. Includes
  the original two-architecture restart checks and a separate
  [four-POC exploration](attachable-memory-poc/EXPLORATION_RESULTS.md) of obsolete
  advice, selected document memory, cache invalidation and worker handoff.
  Synthetic results, negative findings and scope limits are recorded together.
  The [procedure memory study](attachable-memory-poc/boundary-study/RESULTS.md)
  tests selective validation and durable failure records across twelve library upgrades.

- [Compiler](decision_memory_compiler/) validates six record schemas, preserves revisions and attaches source IDs to each derived fact.
- [Decision runtime](decision_memory/) binds a saved prefix to a model, tenant and policy version. It checks the token boundary before scoring new input.
- [Storage](storage_bridge/store.py) manages disk budgets, checkpoints and integrity checks. [Verified sessions](decision_memory_verified/) offer a separate mode for trusted immutable files.
- [Evaluation](decision_memory_challenge/) separates development from held-out cases and tests option order, missing evidence and counterfactuals.

[ContextLoft](https://github.com/Rahuljangs/contextloft) is the companion Python library for exact-prefix reuse and incremental sessions. Native Memory explores what to put in that prefix and how to evaluate the decisions a model makes from it.

The runtime is a research prototype for closed-choice decisions. It requires compatible model state and sufficient memory for the active context. Treat saved prefixes as sensitive data. The synthetic access examples do not authorize real actions.

[Model provenance and Apache-2.0 reference files](decision_models/)
