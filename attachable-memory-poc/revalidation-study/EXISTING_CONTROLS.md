# Existing-system receipt lifecycle controls

This post-selection integration check uses **actual SEPM and LangGraph package APIs** to retain the same validation receipts as `.nmem`. It is a mechanical storage/applicability comparison, not another quality experiment, a model-training result, or a reproduction of either full system's published method.

The frozen selector produced 60 scoped receipts: **22 permit reuse and 38 retain an abstention decision**. Each receipt was reconstructed from exactly its selected paid probe observations and old reference outputs. Its complete canonical hash had to match both the `.nmem` and JSON hashes in `evidence/selection.json`. No new library task, probe or language model was executed.

For every receipt, nine lifecycle scenarios were checked against an actual reopened `ProcedureMemory` file: exact scope after reopening, unrelated package write, changed input scope, changed validator, changed environment, environment changed and restored, environment deletion, deletion and reinsertion, and edited procedure. Each scenario starts from an independent copy of a closed baseline database. Exact repeats and unrelated writes retain the receipt; the other seven scenarios miss. Restored values do not resurrect old receipts because the bindings include mutation epochs. Expiry here means binding/scope invalidation, not wall-clock TTL expiry.

**SEPM matched 540/540 comparisons. LangGraph matched 540/540 comparisons.** Matching requires both the entire returned receipt hash and the `reuse` decision, including negative receipts. A negative cache hit means a previous abstention decision is reusable without executing more probes; it is not a successful procedure execution. These are repeated mechanical checks over 60 existing receipts, not 1,080 independent quality examples.

## Actual package configuration

SEPM **0.1.0** comes from author commit [`c26a545cf135d219a97340fbb7a139e0dba70a2e`](https://github.com/cookieApril/SEPM/tree/c26a545cf135d219a97340fbb7a139e0dba70a2e). The script verifies installed direct-URL provenance. It creates a native `SOPVersion` for each externally supplied receipt, writes it through [`SQLiteStore.commit_sop`](https://github.com/cookieApril/SEPM/blob/c26a545cf135d219a97340fbb7a139e0dba70a2e/src/sepm/storage.py), closes/reopens the service, and retrieves through `SEPMService.retrieve_sops`. The [native retriever](https://github.com/cookieApril/SEPM/blob/c26a545cf135d219a97340fbb7a139e0dba70a2e/src/sepm/retrieval.py) requires every `context_conditions` token to occur in current `context_facts`, then runs its BM25/HashingEmbedder ranking. All eligible results are requested. Stored payload chunks are decoded from actual returned SOP steps.

This direct storage path **does not exercise candidate publication, causal evidence, safety or promotion gates**. No fabricated reproduction-success trials are supplied, and no claim is made that SEPM learned or validated these procedures. This differs from the earlier [seeded publication control](../transfer-study/SEPM_BASELINE.md), which invoked the publication API with an explicitly disabled causal gate.

LangGraph uses the installed **langgraph-checkpoint-sqlite 3.2.0**, **langgraph-checkpoint 4.4.2** and **langchain-core 1.9.7** packages. It calls actual `SqliteStore.setup`, `put` and `get`, with the store reopened before reading. There is no semantic index, embedding model or LLM. After exact-key loading, the adapter applies the same condition-subset filter. **That filter is application logic, not an attributed built-in LangGraph validation policy.** See the prior [package setup and source references](../transfer-study/BASELINES.md).

Both controls receive identical externally supplied current dependency stamps, exact input scope and validator identity. The stamp tokens are derived from the host's selected-record snapshots, including record revisions. The experiment does not show that either existing system automatically discovers dependencies or independently maintains those epochs. It shows that their real storage/retrieval APIs can represent and enforce this externally supplied applicability contract. SEPM's filtering is native; LangGraph's filtering is explicitly supplied by the application. Tiny exact-key/scope retrieval does not evaluate search quality.

The shared result supports receipt policy and lifecycle design. It gives no evidence that `.nmem` alone improves selection quality. The storage timings in receipts are descriptive implementation measurements and must not be used as a balanced latency benchmark: SEPM ranks candidates while LangGraph performs an exact-key read, and preparation costs differ.

## Reproduce and inspect

Use Python **3.12.14** and the existing isolated environments documented in [the lab setup](LIBRARY_LAB.md), [SEPM setup](../transfer-study/SEPM_BASELINE.md) and [LangGraph setup](../transfer-study/BASELINES.md). A fresh checkout needs the pinned package environments but **does not need any embedding/model downloads** for this control. From the PoC root, the package-only setup is:

```sh
uv venv --python 3.12.14 transfer-study/sepm/.venv
uv pip install --python transfer-study/sepm/.venv/bin/python -r transfer-study/sepm/requirements.lock.txt
uv venv --python 3.12.14 transfer-study/.venv
uv pip install --python transfer-study/.venv/bin/python -r transfer-study/requirements.txt
```

Reuse existing environments rather than replacing them. With the committed selection and raw grid receipts available, run from `revalidation-study` into a new output directory:

```sh
envs/numpy-old/.venv/bin/python existing_controls.py --output evidence/my-existing-controls
envs/numpy-old/.venv/bin/python -m unittest -v test_existing_controls
```

`existing_controls.py` refuses to overwrite its output and writes `protocol.json` before preparation or package execution. Workers run in their separate existing environments. Their SQLite databases are temporary and removed after evidence collection; no binary database enters the repository. Python socket connects are blocked during package operations, and receipts record zero network attempts, model calls and MLX imports. As elsewhere, this is a guard for trusted local packages, not an adversarial security sandbox.

The retained evidence is [protocol](evidence/existing-controls/protocol.json), [SEPM API receipts](evidence/existing-controls/sepm.json), [LangGraph API receipts](evidence/existing-controls/langgraph.json) and [native comparison summary](evidence/existing-controls/summary.json). Source hashes identify the adapter and installed package modules. Offline tests inspect recorded coverage, source/selection hashes and exact lifecycle parity without importing either external package or rerunning models/probes. They verify evidence consistency, not independent execution attestation.
