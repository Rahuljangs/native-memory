# Reproduce the Native Memory experiments

## Check the saved results

From the repository root, Python 3.12 on macOS or Linux is enough for the offline path.

```sh
python3 examples/compile_policy.py --show-ledger
python3 tools/verify_results.py
python3 -m unittest discover
```

The verifier recomputes accuracy and warm mean latency from the [recorded choices and durations](../results/). It checks 48 manufacturing cases and 96 multidomain cases. The unit tests cover the compiler, storage, replay, scoring and experimental controls. Two tokenizer-dependent checks skip when the pinned tokenizer is absent.

## Run a real model decision

The optional inference path uses MLX on Apple Silicon. The original tests used a 48 GiB M4 Pro, Python 3.12 and the [pinned Tacit-4B checkpoint](../decision_models/). The model download is approximately 8 GB. Leave additional space for the cache and saved snapshots. Model files and generated stores stay local.

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements-mlx.txt
.venv/bin/python decision_models/download_model.py
.venv/bin/python examples/decide.py
.venv/bin/python -m unittest discover
```

The [example](../examples/decide.py) verifies model files, compiles a policy with a temporary release freeze, closes the store and opens it again. It compares each label score with a new forward pass using the same chunk boundaries. It removes the temporary snapshot when it exits. The model weights stay loaded through both calls.

On the tested configuration, the program printed

```text
Under the current policy, may Mira publish?
Compiled policy: DENY
Model choice: DENY
Restored 322 prefix tokens. Processed 41 new tokens.
Label logits match a fresh replay with the same prefill schedule.
```

This single case checks the inference path. Use the separate experiments below for performance and accuracy.

## Run fresh benchmarks

Choose empty output paths. The runners capture their input specifications, source hashes and model identity before execution. They use a shared local GPU lock. Running the complete suite takes considerably more time and storage than the example. Keep the generated results local because they include machine-specific paths and model metadata.

### Manufacturing policies

```sh
.venv/bin/python -m decision_memory_benchmark.run \
  --record decision_models/tacit4b_record.json \
  --output decision_memory_benchmark/results/new_manufacturing_run
```

The harness prepares the state, reopens it in another process, tests answer order and runs balanced timings. Consult the [manufacturing report](../research/TYPED_DECISION_RESULTS.md) for the timing boundary and the small length stress test. The optional length probe uses `decision_memory_scaling.run` with the same arguments and a separate output path.

### Six-domain challenge

Run the [two validation probes and the challenge](../decision_memory_challenge/README.md#reproduce) in order. The fast path assumes trusted immutable files. There is a separate condition that checksums the full snapshot on every request. Keep those timings separate.

The 48 development cases select a representation and option order. Evaluation then uses 96 questions across six held-out memories. Questions within a memory are correlated. For comparisons with new methods, use the published questions as regression cases and reserve a fresh evaluation set.

### Compare runs

The [CSV exporter](../tools/extract_results.py) projects model choices onto each question’s original answer order. The public CSVs omit local paths, large model tensors and full-vocabulary vectors. Run the exporter with the two output directories and a fresh destination to keep the published records intact.

```sh
.venv/bin/python tools/extract_results.py \
  --manufacturing decision_memory_benchmark/results/new_manufacturing_run \
  --challenge decision_memory_challenge/results/new_multidomain_run \
  --output local-results
```

A new hardware or software configuration can change timings and predictions. Compare the new files with [the recorded results](../results/) and document the environment alongside any new claim.
