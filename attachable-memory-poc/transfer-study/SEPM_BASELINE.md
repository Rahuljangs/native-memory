# SEPM seeded applicability baseline

Checked and executed locally on **2026-12-27**, using the actual [author package at commit `c26a545cf135d219a97340fbb7a139e0dba70a2e`](https://github.com/cookieApril/SEPM/tree/c26a545cf135d219a97340fbb7a139e0dba70a2e). The adapter imports and invokes the package; it is not a reimplementation of SEPM. This is a CPU mechanism comparison, **not a reproduction of SEPM's full model-driven method or paper results**.

## Result

The three hand-authored, executable-verified notes were published into two native SQLite SOP pools: three whole-note SOPs and six component SOPs. Across the shared 36 tasks, native SEPM selection matched an independently computed exact-binding policy for **72/72 task/mode pairs**. Reopening the database preserved the selected payload on **72/72 checks**. Explicit host-requested retirement through the native store persisted after reopening in **2/2 checks**. Overall: **146 CPU checks, zero failures**. These are selection and persistence checks, not additional LLM task-success cases.

For each mode there are six rows per condition:

- Stable unseen input and irrelevant edit: both modes retain both components in all six rows per condition.
- Relevant fact edit or fact deletion: whole-note mode returns no note; component mode keeps the procedure/schema and removes the saved fact parameter.
- Incompatible API revision: whole-note mode returns no note; component mode keeps the saved parameter and removes the procedure/schema.
- Equivalent API version bump: the same conservative revision policy removes the procedure/schema even though its operational semantics remain compatible. This baseline does not infer semantic equivalence.

This is direct evidence that an existing procedural-memory core can implement the study's dependency policy. A model-quality advantage shared by JSON, `.nmem`, and this SEPM adapter would support the policy and granularity choice, not a unique `.nmem` capability.

## What the package does and what this adapter supplies

The [native retriever](https://github.com/cookieApril/SEPM/blob/c26a545cf135d219a97340fbb7a139e0dba70a2e/src/sepm/retrieval.py) first requires every `SOPMetadata.context_conditions` token to be present in the caller's `context_facts`, and excludes SOPs with conflicting exclusion tokens. It then ranks eligible SOPs with hybrid BM25 and vector features. Its default `HashingEmbedder` uses deterministic 256-dimensional word features; it is not a learned semantic embedding and makes no network or LLM call.

The adapter supplies the same externally authored dependencies and public manifests as the other arms. It turns each `(source identity, full binding stamp)` into a deterministic opaque token. The stamp includes the shared revision, digest, status and, for contracts, version. Opaque tokens preserve exact equality despite native case folding. A family token comes only from the public task family. The adapter never receives the private condition, live fact values, current tool schema or held-out expected answer in its query input.

Whole-note mode attaches the dependency union to one SOP containing both stored components. Component mode creates separate SOPs with their respective dependencies. This **granularity mapping is adapter-supplied**, not SEPM autonomously splitting or discovering a procedure. Both pools request enough results to include all eligible SOPs; native ranking runs, but top-k retrieval quality is not tested by a three-note corpus. Selected content is decoded from the retrieved, persisted native `ProcedureStep` payload, not substituted from an external answer table.

The [native service](https://github.com/cookieApril/SEPM/blob/c26a545cf135d219a97340fbb7a139e0dba70a2e/src/sepm/service.py) supplies publication and retrieval. The adapter calls `create_workspace`, `propose_sop`, `record_reproduction`, `promote_candidate` and `retrieve_sops`. Persisted retrieval scores, features, weights and source SOP IDs are retained in the receipts. The [native store](https://github.com/cookieApril/SEPM/blob/c26a545cf135d219a97340fbb7a139e0dba70a2e/src/sepm/storage.py) supplies SQLite persistence and optimistic-version checked deactivation.

### Explicit seeding limitation

The shared fixture verifies each authored note on two build inputs. That establishes correctness on those inputs, but **does not establish causal improvement over a control or automatic synthesis**. Consequently, seeding uses the package's explicit `MemoryConfig(require_causal_gate=False)` option. Candidate causal confidence is zero and every supplied trial has `causal_supported=False`. The causal gate remains disabled in the resulting service configuration; no held-out query writes procedures.

SEPM's required numeric trial fields are neutral bookkeeping: baseline and candidate reward both equal the supplied calibration correctness, cost is zero, claimed benefit and cost are zero. These are **not observed paired agent rewards, measured cost estimates or causal effect estimates**. The native nonnegative-utility threshold is satisfied by zero. After the first qualified supplied receipt, the package publishes the SOP; the second is recorded as additional supplied evidence. A later idempotent promotion receipt means publication already occurred, not that every gate independently established scientific validity. Supplied component validation inherits the parent note's build verification; component SOPs were not independently learned or executed as complete tasks.

This configuration makes a fair **seeded native applicability** control for other methods receiving the same authored notes. It must not be labeled unmodified full SEPM, learned procedural memory, SEPM paper reproduction, or default causal validation. Blackboards, multi-agent coordination, divergent-plan diagnosis, LLM induction, reflective refinement, and automatic feedback-driven optimization are outside this test.

### Retirement limitation

Query-time non-applicability leaves SOPs in the pool and may permit reuse when their conditions hold again. That is distinct from durable retirement. The separate smoke check explicitly calls `SQLiteStore.deactivate_sop(sop_id, expected_version=...)`, reopens the pool and verifies the retired SOP is absent. The host chooses the target. This does not claim autonomous change detection, automatic dependency extraction, or evidence-gated retirement via a learned DELETE proposal. Smoke retirement happens only after all measured selection rows have been saved.

## Reproduction and interface

Run from the PoC repository directory. The isolated environment uses Python **3.12.14**, SEPM **0.1.0**, Pydantic **2.14.4**; all installed package versions are recorded in [the lock file](sepm/requirements.lock.txt). The script checks the installed package's direct-URL commit and rejects a different or unverifiable revision.

```sh
python3.12 -m venv transfer-study/sepm/.venv
transfer-study/sepm/.venv/bin/python -m pip install -r transfer-study/sepm/requirements.lock.txt
transfer-study/sepm/.venv/bin/python transfer-study/sepm_baseline.py \
  --input transfer-study/sepm/smoke-input.json \
  --output /tmp/sepm-reproduced.json --smoke
```

Without `--input` or `--output`, the CLI reads JSON from stdin and writes JSON to stdout. The input is `{notes: [...], tasks: [{id, public_task, manifest}], modes: ["whole", "components"]}`. Output `rows` contains `id`, `mode`, `selected_notes`, `selected_component_ids`, `payload_sha256`, `retrieval_receipts`, `context_facts` and `retrieval_seconds`. The model-facing host should canonicalize selected notes to the same `{id, family, text, components}` shape used by every arm. Extra stored metadata and native scores are audit evidence, not extra model instructions. No subprocess startup time is included in `retrieval_seconds`.

All databases are temporary and removed after execution; only JSON receipts and source are retained. The default run creates fresh pools each time. `--smoke` additionally tests a new service instance reopening the same real SQLite files and native deactivation after the selection rows are complete. Reopening checks exercise persistence, not a reboot or operating-system process crash.

Evidence files:

- [Public-only fixture input](sepm/smoke-input.json): 3 notes, 36 public tasks and manifests.
- [Raw native output](sepm/smoke-output.json): 72 retrieval rows, publication records, 74 native smoke checks, package/configuration provenance.
- [Independent verification](sepm/smoke-verification.json): expected/observed selections for 72 rows, native-smoke summary, input/output byte hashes and condition counts. Expected selection was computed by direct equality over shared public binding dictionaries, independently of SEPM condition tokens and ranking.

The one local CPU run took about **0.268 seconds** inside the script including seeding and smoke checks; the two databases occupied **327,680 bytes** before smoke retirement. Mean native `retrieve_sops` call time was approximately **0.466 ms** for whole-note mode and **0.615 ms** for components. These single-run, tiny-pool timings are descriptive only; they exclude interpreter startup, manifest generation, the adapter's preliminary active-pool counting and output reconstruction, and do not establish serving throughput or scaling. The timed native call includes its own SQLite pool read and ranking. It does not automatically update outcome statistics or retire entries.
