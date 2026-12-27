# Procedure memory across library upgrades

[Results](RESULTS.md) · [Frozen protocol](PROTOCOL.md) · [Live calls through a reopened file](LIVE.md) · [Raw evidence](evidence/) · [Earlier baseline study](../revalidation-study/)

A `.nmem` file carries the saved procedure, old successful reference calls, environment bindings, exact-query validation evidence and durable retirement records. The host decides whether to try a saved procedure and supplies the actual operation. These changes use the existing SQLite format and work without model inference.

On the three held-out families, the boundary policy preserved 167 of 230 previous results. Full replay preserved 146. The boundary policy missed one accepted currency-format change and cost 41 more charged library calls. The [report](RESULTS.md) explains why the extra completions do not demonstrate cheaper validation, and why automatic retirement should depend on the kind of failure.

## Integrating the runtime

Use [boundary_plan](../src/attachable_memory/boundaries.py) with the host's nearest-input ranking. It returns indices of probes from the same input class and a flag indicating whether an uncovered class forced full replay. The signatures describe JSON structure and values such as integral versus fractional numbers. They cannot discover every relevant condition.

Use [RetiringProcedureMemory](../src/attachable_memory/retirement.py) for every reader and writer that needs failure retirement. The original `ProcedureMemory` has a separate receipt namespace and will not enforce these markers. The host supplies trusted code and observed results. Attaching a file does not execute its contents.

Here is a minimal offline lifecycle example. After closing the file, a fresh host reloads the refusal. The callback for the second attempt never runs.

```python
from pathlib import Path
from tempfile import TemporaryDirectory
from attachable_memory import MemoryFile
from attachable_memory.retirement import RetiringProcedureMemory
from attachable_memory.revalidation import digest

def ticket(host):
    return host.capture("parse", input_scope={"sha256": digest("5:14")},
                        validator="nearest-v1")

with TemporaryDirectory() as directory:
    path = Path(directory) / "example.nmem"
    with MemoryFile(path) as file:
        host = RetiringProcedureMemory(file)
        host.set_environment("parser", {"version": "2"})
        host.install("parse", {"host_callable": "parse-time", "bank": ["05:14"]}, ["parser"])
        request = ticket(host)
        host.record(request, [{"id": "p0", "input": "05:14", "expected": 314,
                               "observation": {"accepted": True, "result": 314}}])
        host.execute(request, lambda: {"accepted": False, "error": "InvalidTime"})
    with MemoryFile(path) as file:
        host = RetiringProcedureMemory(file)
        request = ticket(host)
        assert host.lookup(request)["retired"]
        assert host.execute(request, lambda: {"accepted": True, "result": 314}) is None
```

`execute` runs a zero-argument callback only for a stored approval. It returns the observation or `None` for a blocked request. A rejection, malformed observation or ordinary Python exception causes retirement. Exceptions are re-raised. When an independent postcondition detects a bad accepted result, call `host.retire(request, "postcondition")` explicitly. The [live demonstration](live_check.py) shows this distinction with pinned Marshmallow and Babel workers.

A marker survives eviction of derived artifacts, including the earlier approval. Changing a bound dependency, procedure generation or validator creates a different scope that requires fresh validation. Temporary errors can therefore cause a lasting refusal. In-flight concurrent calls can both start, and a crash between a callback and its feedback write can lose the observation. Markers occupy ordinary record storage. This prototype has no automated recovery for transient failures.

## Checking the evidence offline

Run from `attachable-memory-poc` using Python 3.12 with assertions enabled. The analysis command checks source bindings, all release grids, budget selection, policy decisions, receipt hashes, JSON parity, retirement and the supplied existing-system snapshots. The live check reconstructs file lifecycles with retained observations. Figure verification compares the saved exports and analysis to the recorded hashes.

```sh
PYTHONPATH=src python3.12 -S -m unittest discover -s tests
python3.12 -S -m unittest discover -s boundary-study
python3.12 -S boundary-study/analyze.py --check
python3.12 -S boundary-study/live_check.py --check
python3.12 -S boundary-study/plot.py --check
```

These checks need no third-party dependencies, model weights or network. The [policy verifier](verify_policy.py) shares the frozen ranking and tuning functions but separately reconstructs cache transitions, paired decisions and payloads. It checks consistency of recorded evidence and cannot attest execution history or actual historical SQLite bytes.

The first Linux replay exposed a near tie in the single-representative baseline for the Marshmallow event-duration procedure. A one-unit change in the last place of a logarithm can reverse a rank. The offline verifier computes each input feature's logarithm at 100 decimal digits and rounds once to binary64, then requires exact agreement with the original ledgers. This reproduces the original macOS run. The collection code and results remain frozen. Run `python3.12 -S replay_math.py` here to report how the platform's own logarithms affect plans, cache activity and first outcomes at the saved caps. Fresh collection on another platform can yield different near-tie rankings.

## Reproduction with real releases

Use a separate checkout to preserve the original records. The [freeze commit](https://github.com/Rahuljangs/native-memory/commit/571a4d2b83f66b1d3e439d432bc061afbc9c5b07) precedes library execution. The [development checkpoint](https://github.com/Rahuljangs/native-memory/commit/710829ae9ff90ab1e437283bee2e2c3bc868eb92) records the chosen caps before evaluation. The study ran on macOS with Python 3.12.15. Exact top-level and supporting release pins live in [setup_lab.py](setup_lab.py). Inputs are documented in [FAMILIES_A.md](FAMILIES_A.md) and [FAMILIES_B.md](FAMILIES_B.md). Frozen timestamps and platform metadata will vary on a new run.

For a fresh run at the final commit, first follow the [SEPM and LangGraph environment setup](../revalidation-study/EXISTING_CONTROLS.md) in this separate checkout. Then from `attachable-memory-poc/boundary-study`, move the checkout's own evidence aside to an unused directory and run the following commands. Setup uses uv and creates 18 isolated environments. Grid collection runs only the reviewed functions included in the two fixture files.

```sh
mv evidence local-reference
python3.12 setup_lab.py
python3.12 -S collect.py freeze
python3.12 -S collect.py dev
python3.12 -S experiment.py tune
python3.12 -S collect.py eval
python3.12 -S verify_grid.py
python3.12 -S experiment.py run
python3.12 -S external_controls.py
python3.12 -S live_check.py
python3.12 -S analyze.py
```

The external control checks compare installed source digests and Python versions with the previous pinned package environments. The supplementary live demonstration assumes the observed policies still select the two documented cases. The plotting script optionally regenerates PNG and SVG figures with Matplotlib. The [machine-readable analysis](evidence/analysis.json) includes the full per-family results, charged and repeated calls, file sizes, random seeds, bootstrap estimates and exploratory comparison at matched probe counts. The report describes the original recorded run.
