# Real NumPy upgrade: a bounded procedure-transfer pilot

**This is a post-observation mechanistic pilot, not additional LLM results or an independent `.nmem` quality baseline.** It was added after the synthetic procedure-transfer study was designed. The library transition and cases were selected from a documented migration mechanism; this is not a discovery claim or a representative software-upgrade benchmark. The two build pairs, six different held-out pairs, repair and controls were frozen in [the protocol](evidence/protocol.json) before executing any arithmetic cases. No variants were searched after inspecting held-out results.

## What changed in the real library

NumPy 2 changed scalar type promotion through NEP 50. Combining a low-precision NumPy scalar with a Python scalar can retain the NumPy scalar's precision; integer errors or overflow can result. NumPy's migration guide recommends explicit casting where needed. Some operations remain unaffected. These are documented behaviors, not a new NumPy bug discovered by this pilot. [NumPy 2.0 migration guide](https://numpy.org/doc/2.0/numpy_2_0_migration_guide.html#changes-to-numpy-data-type-promotion), [NEP 50](https://numpy.org/neps/nep-0050-scalar-promotion.html).

The saved procedure is `np.int8(a) + b`, where `b` is a Python integer. Its task is the mathematical integer sum, checked independently with Python's arbitrary-precision integers. The predeclared repair is `np.int64(a) + np.int64(b)`. All tested operands and sums fit int64; this repair is not valid for arbitrary unbounded integer inputs.

Both environments use Python **3.12.14** on macOS arm64. The actual installed packages are **NumPy 1.26.4** and **NumPy 2.0.2**. Neither environment changes promotion settings: their recorded defaults are `legacy` and `weak`, respectively. The runner removes any `NPY_PROMOTION_STATE` environment override before starting each worker. Warnings are recorded without converting them into exceptions.

## Observed results

The build inputs `(12, 7)` and `(-20, 5)` pass **2/2 in both versions** with the saved procedure. Its output dtype changes from int64 to int8, but the small build sums remain correct. Passing these safe examples therefore does not establish boundary behavior after the upgrade.

On the six fixed held-out inputs, unchanged reuse passes **6/6 under NumPy 1.26.4** and **3/6 under NumPy 2.0.2**:

- `(31, 42)`, `(-61, 13)` and `(126, 1)` give the correct sums in both versions. Their saved-procedure dtype changes from int64 to int8 without changing the numeric answer.
- `110 + 30`: NumPy 1.26.4 returns int64 `140`; NumPy 2.0.2 returns int8 `-116` and `RuntimeWarning: overflow encountered in scalar add`.
- `-110 + -30`: NumPy 1.26.4 returns int64 `-140`; NumPy 2.0.2 returns int8 `116` with the same warning.
- `6 + 130`: NumPy 1.26.4 returns int64 `136`; NumPy 2.0.2 raises `OverflowError: Python integer 130 out of bounds for int8`.

The explicit widening repair passes **2/2 build and 6/6 held-out cases in both versions**, producing int64 results without warnings. Two unchanged-operation controls also pass every input without warnings in both versions: an explicitly int64 array sum, and an int8 identity addition using two NumPy int8 scalars. The identity control's separate objective is to return `a`, not `a + b`.

The overflowing NumPy 2 results are **warned**, not silent. These are 64 operation records over eight fixed input pairs, reused across versions and procedures; they are not 64 independent task samples. No latency or throughput comparison is claimed.

## Evidence and limits

- [NumPy 1.26.4 raw receipt](evidence/numpy-1.26.4.json) and [NumPy 2.0.2 raw receipt](evidence/numpy-2.0.2.json): exact inputs, dtypes, scalar representations, values, errors, warnings, package/runtime hashes and promotion settings.
- [Summary](evidence/summary.json): counts and hashes of both raw receipts.
- [Independent verification](evidence/verification.json): complete case coverage, disjoint build/held-out pairs, frozen source/protocol hashes and independently recomputed Python-integer scoring.

The workers made **zero network connections and zero model calls**; no MLX module was imported. Installation downloaded only the two public NumPy packages into separate ignored virtual environments. Installed NumPy extension binaries and key package/metadata files are hashed in each receipt. No model environment, frozen transfer-study source or earlier evidence was changed.

This real dependency upgrade illustrates a gap that toy version labels do not cover: the same accepted expression can change numeric meaning at a boundary. It also demonstrates why version mismatch alone is overly broad—safe inputs and explicit-width controls continue to work. A useful next experiment would evaluate an agent discovering the applicability boundary and validating a repair. **This pilot does not evaluate that discovery, an agent's repair ability, automatic memory invalidation, or a benefit from `.nmem` storage.** The safe repair was authored in advance from known documentation.

## Reproduce

From `transfer-study/real-api-pilot`, with `uv`, Git and Python 3.12.14 available:

```sh
uv venv --python 3.12.14 numpy126/.venv
uv pip install --python numpy126/.venv/bin/python -r numpy126/requirements.txt
uv venv --python 3.12.14 numpy200/.venv
uv pip install --python numpy200/.venv/bin/python -r numpy200/requirements.txt
numpy126/.venv/bin/python run.py --output /tmp/numpy-upgrade-new-run
numpy126/.venv/bin/python verify.py --directory /tmp/numpy-upgrade-new-run
```

The output directory must be new. `run.py` writes the frozen protocol first, then launches exactly one worker per pinned version. `verify.py` requires only the standard library and does not import NumPy. To verify the retained receipts, use `--directory evidence`. The version pins do not constitute a wheel-hash lock; use the recorded runtime hashes when requiring the same installed build. Virtual environments and any `.npy`/`.npz` artifacts are ignored; only source, documentation and JSON evidence are retained.
