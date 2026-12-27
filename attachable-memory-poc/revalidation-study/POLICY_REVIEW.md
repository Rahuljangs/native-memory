# Independent selector review

Reviewed **2026-12-27**, read-only against the frozen `policy.py`, `POLICY_PROTOCOL.md`, `evidence/selection-freeze.json` and the receipt API in `src/attachable_memory/revalidation.py`. No target-library cases were executed by this reviewer. The fixture authorship and prior-art limits in [SOURCES.md](SOURCES.md) still apply.

## Frozen selector verdict

No blocking selector defect was found in the reviewed code. It implements nearest-first selection, fixed random-prefix selection and bank-order replay over exactly six old inputs. The distance uses only the supplied input objects: JSON types/paths, shape, signed-log numbers, string length and digit fraction. Per-dimension scaling uses the query and its old bank, without target outcomes. Administrative procedure IDs, private class labels, code, migration references and evaluator correctness are not read by selection.

Nearest-distance ties use canonical input hashes, so reordering the old bank does not change the chosen input order when distances tie. The random control deliberately uses the same fixed positional permutation for every bank; it is one frozen control, not an estimate over random seeds. Because authored banks order build inputs before probes, this distinction matters. Do not add a favorable random seed after observing results.

`validate` can access target data only through its callback. It requests at most the selected budget and stops immediately on rejection or the first normalized-result mismatch. Warning text, package versions and callable traces are retained but do not cause rejection by themselves. The reference is the stored old result, not a downstream oracle. Matching that reference still does not establish current task correctness.

The exact-query scope distinguishes inputs that collide in the deliberately lossy feature representation. It also distinguishes selector method and budget. `ProcedureMemory` separately binds procedure-document content, declared observed environment records and the validator identifier; the document must include the old input/result bank. `policy.scope` alone is not the complete durable receipt binding. Receipt lifecycle tests belong to the runtime tests, not these selector-only checks.

The budget objective implements the declared weighted sum and prefers the smaller budget on equal loss. This is a modeling preference, not a validated safety threshold. `choose_budget` checks that every budget is present but does **not** establish equal task coverage, exclude a held-out family or separate methods itself. Those are required caller responsibilities.

## Executed tests

`python3 -m unittest discover -s revalidation-study -p test_policy.py -v`

**19 tests passed**, without loading NumPy, pandas, Pydantic, MLX or any target environment. Tests use synthetic callback observations solely to exercise code contracts; they are not benchmark results.

Coverage includes a known numeric nearest neighbor; permutation invariance including equal-distance ties; random/control ordering; type/missing distinctions; feature-collision separation by exact scope; method/budget scope separation; invalid-bank/budget rejection before observation; exact requested-probe counts; immediate early stopping; ignored non-result metadata; unused evaluator fields outside the input/result contract; immutable receipt snapshots; normalized dictionary ordering; weighted loss; budget choice/ties; and rejection of missing training budgets.

## Completed runner review

The subsequent read-only review of `run_selection.py` and its historical JSON control found no blocking fold-selection or callback-leakage defect. The runner establishes the following properties; the verifier reconstructs the corresponding recorded choices and numerators:

1. Each held-out fold tunes only on the other two libraries, with 40 downstream tasks for every candidate budget and separate nearest/random objectives.
2. No private labels, downstream outcomes or unselected target-probe observations enter the selector callback. Precomputed raw target evidence remains evaluator-side; selected calls are explicitly charged as offline replay, not additional physical subprocess executions.
3. Procedure and old-bank content, exact query, selector version and declared package-version/Python/platform fingerprints are included in the installed/captured `.nmem` binding. Fresh temporary files isolate every curve trial and selected fold. The fingerprints are not complete transitive binary/configuration identities: for example, Pydantic's core package is not separately bound.
4. Unsafe reuse includes accepted wrong results and rejected downstream executions. Its accepted-wrong subset is reported separately. Unnecessary abstention means the current original procedure would satisfy the fixed oracle; abstention is not completion.
5. Raw reuse and version retirement use the same downstream evaluation set. Full replay shares the same six inputs and early-stop rule. All-budget curves distinguish planned cap from actual paid probes; random-at-nearest-budget and independently tuned random have different names.
6. Old-reference construction, held-out old-validity checks, target probe costs, downstream executions, inspection/preparation costs and repeated-query hits remain separate. The 180 old reference calls are a subset of 240 old-source validity checks, not an additional 180 calls. A cached receipt is not fresh execution evidence.
7. Persisted JSON uses the identical observations and policy. If its selected payloads/decisions equal `.nmem`, report representation parity, not separate reasoning trials or a new accuracy mechanism.

## Independent result verification

`verify_selection.py` imports neither the selector nor the runner. It executes only the frozen standard-library task oracles, independently rebuilds the feature representation/rankings, reconstructs selected probe observations and receipt hashes, and recomputes fold choices and every metric. The completed [verification receipt](evidence/selection-verification.json) reports **10,613 checks, zero errors**, covering **960 raw library operations, 480 budget-curve rows and 360 primary policy rows**. These record counts are not independent task counts; there are 30 procedures, three library clusters and 60 downstream inputs.

`test_verify_selection.py` adds **16 passing tests** using temporary copies of real completed receipts plus tiny archive-resolution unit fixtures. Corrupt summaries, selected budgets, fold membership, exact scope, paid-probe counts, JSON parity hashes, duplicate/missing rows, raw correctness flags and missing observation results were rejected. Explicit indexed archive resolution was tested against altered bytes, wrong original paths and a missing index. Together with the selector suite, **35 tests passed**. No target library was executed by these checks.

The verified selective policy uses one probe in every held-out fold: **22 correct reuses, 38 appropriate abstentions and zero observed unsafe reuses**, costing 60 validation probes. The stronger **order-matched six-probe-cap replay** (the predeclared nearest-budget-six curve) gives the same decisions at **170 probes**. Selective replay therefore uses **64.7% fewer validation probes** against that baseline. Original-bank-order full replay costs 250 probes (76% reduction); separately tuned random costs 162 with the same decisions. Random at the selective policy's one-probe cap has 22 unsafe reuses. Both full-replay variants stop at the first mismatch. Probe reductions exclude shared reference construction and downstream execution; they are not equivalent end-to-end runtime reductions or statistical safety guarantees.

The offline verifier reconstructs receipt bytes and hashes but cannot replay the deleted temporary SQLite histories. Upgrade expiry/reopening flags are runtime assertions from the exact recorded runner; the receipt SDK's separate lifecycle tests support those mechanisms.

## Supplementary stress qualification

The later, explicitly post-main-result stress set retains the original selector, budgets and reference bank. It has 169 old-valid new inputs across 25 procedures. Its recorded summary shows selective replay with 67 correct reuses, **one unsafe reuse** and six unnecessary abstentions; bank-order full replay has 62 correct reuses, zero unsafe reuse and eleven unnecessary abstentions. This is a risk/coverage tradeoff, not continued perfect safety. The unsafe reuse is `pydantic-p02` at `{"value": -40.5625}`: its nearest saved probe is the integral float `-36.0`, which validates under Pydantic 2, while the new fractional query raises a validation error. It is a rejected downstream execution, not an accepted-wrong output. Do not tune the selector after this observation and then report the same inputs as held out.

This reviewer independently recomputed all 172 raw target stress scores with the standard-library oracles and checked that concrete failure against its selected-probe receipt. The separate [stress verification](evidence/stress/verification.json) now reports 5,757 passing checks covering 344 old/target operations and 845 policy rows, including protocol, eligibility and selection checks. `verify_selection.py` and its saved 10,613-check receipt still cover the original main grid only. The original zero-unsafe-reuse result must always be scoped to its original 60 downstream inputs.

## Historical API hardening

After the completed study, a separate review found that historical receipt API v1 could treat a malformed accepted observation with no `result` field as matching an expected null. This was a real API defect, not a behavior exercised by these raw receipts: the verifier explicitly checks that all recorded observations have an accepted boolean and a present result field. The native and JSON APIs were subsequently hardened; the original bytes were archived before editing. Original selection data, freeze records and result receipts remain unchanged.

With `--check-current-sources`, the verifier accepts either matching current bytes or a uniquely indexed archive entry with the original path and an independently recomputed matching SHA-256. It does not guess an archive from its filename. The saved verification resolves two historical sources through that explicit archive. This preserves the original study without pretending it used the later fix.

The reviewed outcome remains a small directed revalidation pilot with three policy-held-out library families, authored repairs and known migration cases. It supports the measured reuse/cost tradeoff here, not a claim to invent regression-test selection or to prove semantic compatibility.
