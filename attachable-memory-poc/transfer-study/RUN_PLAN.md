# Model run plan

Recorded before held-out inference on 2026-12-27.

Primary model: local Qwen3-14B, pinned to
`40c069824f4251a91eefaf281ebe4c544efd3e18`. Planned replication: local Tacit-4B,
pinned to `af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5`. Both use greedy MLX
decoding, thinking disabled, at most 192 generated tokens per action and three
actions per episode. Each action uses fresh model state. No KV-cache speedup is
being tested in this study. Models run serially under the shared GPU lock.

Four policies are evaluated: no saved memory, raw saved note, whole-note
retirement, and component-wise retirement. Every policy sees the same current
lightweight manifest and tool options. A raw-memory model can itself recognize
that a binding has changed. No arm receives a hidden current setting, correct
answer, or validity label. Notes are hand-authored general rules and settings,
verified on two build inputs per family; they are not learned memories.

The main comparison deliberately routes the note by the public tool-family
identifier. This holds retrieval constant to isolate validity enforcement. A
separate actual Mem0/LangGraph semantic retrieval diagnostic is small: three
notes, three unique family/request queries, with repeated change conditions.
It cannot establish general retrieval quality.

Actual persisted JSON, `.nmem`, Mem0 explicit writes, LangGraph SqliteStore, and
SEPM seeded native applicability produce candidate receipts before inference.
For Mem0/LangGraph the filtering is application code; automatic extraction and
published end-to-end agents are not evaluated. For SEPM the native conditions
perform filtering, but authored notes are seeded with the causal publication
gate disabled. Its full learning/coordination system is not evaluated.

The same visible note bytes imply the same model question. Within each task,
policies with exactly identical initial messages share **one actual episode**.
These aliases are explicitly listed in every receipt. External-system
comparisons join only after exact candidate equality is independently checked;
they do not claim separate model trials for each backend. There are 36 task
conditions and six independent held-out inputs per policy, not hundreds of
independent samples. Results count each policy case once; unique episodes and
actual model calls are reported separately. Backend timings are actual local
preparation/read measurements, not assigned from aliased model latency.

Build calibration may adjust shared instructions only. Preserve failed and
superseded runs. After calibration, freeze the prompt and source hashes, then
run all held-out cases once with seed 20261227 determining job order. No
held-out-driven prompt changes, selection of favorable cases, or replacement
of failed model responses. A software defect requires preserving the invalid
run and explicitly labeling any corrected rerun.

Report success and call count by condition, silent accepted errors, schema and
format failures, abstention, paired benefit/harm, and excess inspections after
harmless version bumps. Exact binding retirement is intentionally conservative.
No method learns semantic compatibility or missing dependency edges here.

The test input values are unseen; **task families, procedural structure and
change categories are known**. This is instance transfer within three synthetic
families, not new-domain or new-tool generalization. Shared-desktop elapsed
times are descriptive; prefer action counts for the efficiency comparison.
