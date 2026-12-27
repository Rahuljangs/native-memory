# Frozen real-library execution lab

The lab runs 30 locally authored saved Python procedures against actual releases of NumPy, pandas and Pydantic. Each has two build inputs, four candidate validation probes and two separate downstream inputs. The sources, prewritten repairs, inputs and independent standard-library semantic oracles are frozen in `library_manifest.json` before any target-version task execution. See [SOURCES.md](SOURCES.md) for migration references, author knowledge and limits.

This is a directed mechanistic study, not a random sample of upgrades or an autonomous repair benchmark. No language model or GPU is used by this executor. The old-version full grid passed **480/480** source-and-repair evaluations: 30 procedures × two implementations × eight inputs. That validates the starting procedures on the specified cases; it does not prove their behavior for all possible inputs.

The frozen target grid produced **128/240 correct original-source executions**, 71 visible rejections and 41 accepted wrong outputs, of which 17 carried warnings. On the separate downstream inputs, original source was correct on 22/60 cases: 6/20 NumPy, 8/20 pandas and 8/20 Pydantic. Prewritten repairs were correct on 240/240 target executions, including 60/60 downstream cases. These are executor/evaluator counts, **not selector performance or evidence that `.nmem` improves accuracy**. The repairs encode prior human migration knowledge.

## Isolated setup and reproduction

Run from this directory with Python 3.11+ and `uv` installed:

```sh
python3 setup_environments.py
envs/numpy-old/.venv/bin/python -m unittest -v test_library_lab
envs/numpy-old/.venv/bin/python verify_library_receipts.py evidence/old-grid
envs/numpy-old/.venv/bin/python verify_library_receipts.py evidence/target-grid
```

Setup downloads standalone CPython **3.12.14** and **3.11.14** into ignored `.python/` and creates six ignored `envs/*/.venv/` directories. It installs the committed full `requirements.lock.txt` for each environment and rejects extra or missing packages. It does not change another project's environment, install Python launchers or run fixture tasks. Package downloads need network access; recorded-receipt verification is offline and standard-library-only. The direct runtime pins are NumPy **1.26.4/2.0.2**, pandas **1.5.3/2.0.3** with NumPy **1.26.4** held fixed, and Pydantic **1.10.21/2.10.6**. The workers check exact direct package and Python versions before executing tasks.

To reproduce the old grid into a *new* directory:

```sh
envs/numpy-old/.venv/bin/python library_lab.py collect --environment old --output evidence/my-old-grid
envs/numpy-old/.venv/bin/python verify_library_receipts.py evidence/my-old-grid
```

The collector refuses to replace an evidence directory and writes its protocol before execution. Do not rerun `freeze` on a checkout: the manifest already exists and the command deliberately refuses replacement. Five fixture/executor file hashes bind the manifest, and every worker result carries the manifest hash. Source changes require a distinct versioned protocol and preservation of previous receipts.

Target collection uses the same command with `--environment target` and a fresh output directory, **after the selector family and information boundary have been frozen**. Full raw target receipts are evaluator-only: materializing them for replay does not authorize a selector to inspect all probes or downstream outcomes. Use the separate policy wrapper to expose only chosen, charged observations. A reproduced raw grid alone is not a revalidation-policy result.

## Execution API and observation boundary

```python
from library_lab import load_manifest, public_procedure, run_case, run_batch

procedure = load_manifest()["procedures"][0]
public = public_procedure(procedure)  # excludes oracle, labels, repair, downstream
receipt = run_case(procedure["id"], environment="target",
                   variant="source", split="probes", index=0)
observation = receipt["observation"]  # permitted after this probe is charged

# A separate, explicitly charged action; target signatures are not free metadata.
inspection = run_batch(procedure["library"], "target", [
    {"procedure_id": procedure["id"], "operation": "describe"}
])["rows"][0]["observation"]
```

Never give a policy the full `load_manifest()` object, `receipt["evaluation"]`, unselected probe outcomes or downstream outcomes. The public projection retains the saved original source, objective, broad input metadata and candidate build/probe inputs. Administrative IDs/order must not become predictive features. `run_case` is a low-level evaluator API, **not an access-control boundary**; callers can request any split, so the study's policy wrapper enforces access and costs.

The worker records accepted result or exception, warnings, actual Python/C-call profiling events, package versions and elapsed case execution time. Rejected calls differ from accepted wrong outputs; outputs with warnings are not described as silent errors. Native ufunc operations may be invisible to Python profiling. `observed_api_symbols` in the authored metadata is a static symbol inventory; only `callable_trace` is dynamically observed. `describe` resolves each declared symbol and calls `inspect.signature` where supported; unsupported builtins retain a null signature.

Old descriptions are collected once per procedure within a batch; reused descriptions have zero additional introspection calls/time. Target descriptions require the explicit action above. Case seconds include compilation, source execution and instrumented `solve`, and exclude subprocess startup and JSON transport. Introspection time can include a cold package import. Report wall-clock collection overhead separately; these durations are descriptive on one machine, not an inference latency claim.

Raw `evaluation` fields contain the oracle output and correctness for auditing only. A policy compares paid target observations with saved old observations rather than consulting this oracle. Predeclared repairs are uniformly available as an explicit charged evaluator action or separate upper bound; their text is excluded from the public projection and no repair-learning claim follows.

## Reproducibility and trust limits

Workers disable Python socket `connect`/`connect_ex` during library execution and record zero model calls and whether MLX was imported. This is a network guard for trusted authored code, not a security sandbox or a guarantee against arbitrary subprocess/native networking. All sources are trusted local frozen fixtures; the worker must never execute untrusted user-provided source. The oracle is separately authored but still shares Python and author assumptions, and test validity is limited to the fixed inputs.

The offline verifier checks source/manifest identity, exact receipt coverage, package versions, JSON results, observation/evaluator separation and recomputed standard-library oracle consistency. It does not rerun the real libraries or cryptographically attest that recorded execution occurred. Dependency locks pin versions; installed package metadata hashes and environment receipts provide supplementary provenance, not a universal bit-for-bit platform guarantee.

`evidence/library-environments.json` records interpreter-binary and installed-distribution content hashes for all six environments, plus complete dependency-lock hashes. `environment_provenance.py` computes these from installed files without importing NumPy, pandas, Pydantic or MLX. Distribution digests cover files listed in installed metadata, exclude generated `.pyc`, and are not upstream wheel-archive hashes. To record a reproduction without replacing the original, run:

```sh
envs/numpy-old/.venv/bin/python environment_provenance.py --output evidence/my-library-environments.json
```
