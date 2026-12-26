# Real-model functional results — December 24, 2026

The attachable-file mechanism worked with **two model architectures** through
the same MLX backend interface. It did not give the two models equal semantic
reliability. These are small, fixed synthetic functional checks, not an NLP
benchmark or a research-quality performance comparison.

## Executed protocol

The final run is `runs/2026-12-24-v2/`; the preliminary v1 run remains intact.
The recorded v2 changes add payload corruption checks, enforce the recorded runtime-source
hashes, check RAM token parity, and weight all timing averages by the same four
questions. No prompts or expected answers were changed after observing v1.

Local models on the M4 Pro:

- **SmolLM2-135M-Instruct**, Llama-style implementation, original BF16 weights.
- **Tacit-4B**, Qwen3 implementation, original BF16 weights.

Each model had four synthetic facts to recall. The modes were no memory,
fresh inference with identical memory, disk-compiled memory, and native warm RAM
prefix reuse. The file was then exported and each model was loaded in a new
Python process to query the saved tensors. Finally, an update and deletion
invalidated the compiled state; five checks tested an updated value, an explicit
hypothetical override, the unchanged value afterwards, the deleted fact, and a
different scope. Native generation used a maximum of 24 output tokens.

## Functional observations

- **Both models:** disk, fresh and RAM generation produced identical token IDs
  on the four matched recall questions. All four separate-process restart
  responses per model also matched the original token IDs and loaded persisted
  tensors. This is observed token parity, not proof of universal numerical
  equivalence; full probability vectors were not compared.
- Model bindings and artifact keys differed. In the supplementary check,
  attempting to load a Tacit tensor payload through the Smol backend raised
  `Stored backend identity does not match this model/runtime`.
- Updating memory from revision 5 to 7 invalidated all old artifacts. No
  hypothetical/inference call changed the stored fact snapshot.
- **Tacit-4B:** 4/4 initial values returned exactly; 0/4 values without memory.
  All 5 update/hypothetical/deletion/scope checks returned the expected answer.
- **SmolLM2-135M:** 0/4 initial answers met the requested exact-value format,
  though all four contained the target value. It added text and sometimes
  invented qualifiers (for example, `Thursday, 2023`). All five change checks
  failed strict exact matching; two contained the requested value but added
  prose, while the corrected-value and deleted-fact answers were wrong. This
  demonstrates the difference between correct state restoration and reliable
  memory use by the model.

Tacit's actual update sequence was:

```text
saved launch_word = cobalt       -> cobalt
reopen in a new process          -> cobalt
change launch_word to amber      -> amber
temporary override to violet     -> violet
ask again without override      -> amber
delete base_city, ask city       -> UNKNOWN
select bob scope, ask launch_word -> brass
```

The hypothetical value was supplied explicitly through the SDK. The experiment
does not demonstrate automatically understanding arbitrary counterfactual
instructions or repairing the older Native Memory 96-question benchmark.

## Size and timing observations

The exported facts/history-only file is **28,672 bytes (28 KiB)**. The tested
updated file holding two models' caches for two scopes is **51,834,880 bytes
(49.4 MiB)**. Cache tensors are optional and can be rebuilt. The small portable
file was `runs/2026-12-24-v2/memory-only.nmem` in the local run; binary memory
files are not published. Regenerate a compact file with the CLI export command. A separate compact-export check
rebuilt the state in both models and reproduced the original updated-answer
tokens, including the small model's error.

Mean diagnostic timings across the same four questions in the final run:

- Tacit: fresh context **490.1 ms**, disk restored **252.1 ms**, warm RAM
  **217.2 ms**.
- Smol: fresh context **47.5 ms**, disk restored **42.0 ms**, warm RAM
  **33.0 ms**.

These are not a validated speed claim. There was one measured request per
question for these averages, fixed mode ordering, no confidence interval, and
no operating-system cache eviction. Timings cover snapshot/render and
restoration or prefill plus GPU generation. They exclude model startup, final
text decoding and result serialization. First-time compilation is retained in
raw rows but excluded from the disk-restoration means. Warm RAM caching is
faster than disk in this test. Startup measurements are reported separately.

## Reproduction and evidence

- `runs/2026-12-24-v2/protocol.json`: predetermined questions, expected values,
  model locations, runtime-source hashes and timing scope.
- `runs/2026-12-24-v2/*-baseline.json`: raw generations in all modes.
- `runs/2026-12-24-v2/*-restart.json`: separate-process IDs and outputs.
- `runs/2026-12-24-v2/*-changed.json`: update/hypothetical/deletion/scope outputs.
- `runs/2026-12-24-v2/summary.json`: aggregate checks and diagnostic timings.
- `runs/2026-12-24-v2/portability.json`: compact export and incompatible-tensor
  rejection, with the supplementary script hash.
- **18 tests passed**, covering transactional persistence, rollback, source
  scopes, compact export, stale compilation, corrupted payload rejection,
  exact-prefix checks and independent request state.

See `README.md` for the runnable commands and limitations. No model download,
paid API call, training or deployment was used in those experiments.
The code and normalized JSON evidence were subsequently published on a branch.
`runs/EXPORT.json` records path-only normalization and source/public file hashes;
reported predictions, token IDs, timings and checks are preserved.

## What remains to demonstrate

Automatic conversation-to-memory extraction; reliable conflict resolution;
efficient selective rebuilds; long histories beyond the context window;
additional inference engines and cache layouts; learned memory access; and
generalization across held-out domains/models remain unimplemented or untested.

The strongest next experiment is a frozen sequence of new facts, corrections,
contradictions and hypothetical queries across several models, compared against
full-context replay, native prefix caching, and an established retrieval-memory
system with equal information. Account for extraction, rebuilding, loading,
storage and inference cost. A new file extension alone is not the research
contribution.
