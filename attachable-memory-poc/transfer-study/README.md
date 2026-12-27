# Procedure transfer under changed facts and tool versions

This study evaluates saved decision rules, schemas and parameters on unseen
input instances. It separates the memory-selection policy from its persistence
format. See the [results and limits](RESULTS.md). Read [PROTOCOL.md](PROTOCOL.md), [RUN_PLAN.md](RUN_PLAN.md), the
[baseline configuration](BASELINES.md), [SEPM integration](SEPM_BASELINE.md), and
[novelty audit](NOVELTY.md) before interpreting the receipts.

The study has six independent held-out input instances, three synthetic tool
families, and six paired change conditions. All policies receive the same public
dependency manifest. Authored notes are verified on separate build inputs.
No automatic memory learning, dependency discovery or new-family transfer is
claimed. Identical visible inputs share explicitly aliased model traces.

## Reproduce candidate construction

From `attachable-memory-poc`, use Python 3.12. The native/JSON comparison needs
only this repository and the standard library:

```sh
python3.12 -S -m unittest discover -s transfer-study -p test_fixtures.py -v
PYTHONPATH=src python3.12 -S transfer-study/materialize.py --output /tmp/native-json-candidates.json
```

For actual Mem0/LangGraph, create a separate environment and install
`transfer-study/requirements.txt`. Follow [BASELINES.md](BASELINES.md#installation-and-verification)
for the exact-revision embedding download, hash verification and offline setup.
Then run:

```sh
PYTHONDONTWRITEBYTECODE=1 transfer-study/.venv/bin/python \
  -m unittest discover -s transfer-study -p test_baselines.py -v
PYTHONDONTWRITEBYTECODE=1 transfer-study/.venv/bin/python \
  transfer-study/external_candidates.py --output /tmp/external-candidates.json
```

This does not install packages in the model runtime.
For actual SEPM, use its separate pinned environment described in
`SEPM_BASELINE.md`:

```sh
transfer-study/sepm/.venv/bin/python transfer-study/sepm_baseline.py \
  --input /tmp/native-json-candidates.json --output /tmp/sepm-candidates.json --smoke
```

The binary SQLite/Qdrant stores are temporary and model assets stay local.
Committed candidate files preserve exact public inputs, selected memory, source
hashes, versions, timings and lifecycle checks. Pilots and failed preparation
attempts remain explicitly labeled; the clean external receipt names them.

## Reproduce model runs

Native inference requires Apple Silicon macOS, `uv` and Git. For a fresh checkout, create a
separate model environment from the PoC directory; the Mem0/LangGraph environment
does not contain MLX. If an existing environment already matches these versions,
use its Python executable instead:

```sh
uv venv --python 3.12.14 .venv
uv pip install --python .venv/bin/python -e . \
  "contextloft[mlx] @ git+https://github.com/Rahuljangs/contextloft.git@7365c4613fa655e8f749edd8a7880d851fb90ed1" \
  "mlx==0.32.4" "mlx-lm==0.32.2" "numpy==2.5.4" \
  "safetensors==0.8.0" "tokenizers==0.23.3" "transformers==5.22.1"
cp exploration-models.example.json models.local.json
```

Edit the ignored `models.local.json` to point at existing local weights from
[Qwen3-14B revision `40c0698`](https://huggingface.co/Qwen/Qwen3-14B/tree/40c069824f4251a91eefaf281ebe4c544efd3e18)
and [Tacit-4B revision `af3fa1d`](https://huggingface.co/morriszjm/Tacit-4B/tree/af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5).
The weights are not bundled or downloaded by the runner. The example already
includes `gpu_lock`; use the same lock path for every process sharing the GPU.
The two model paths and shared lock are local configuration, not committed data.

The recorded runtime uses ContextLoft commit
`7365c4613fa655e8f749edd8a7880d851fb90ed1`. Its independent
[runtime manifest](evidence/runtime-provenance.json) records the clean checkout,
backend/runtime source hashes and exact local model-file hashes without paths.
That audit was collected separately after model startup, without loading a
model; it is not a per-episode capture of in-memory weights. The runner records
the declared `model_ref` and package versions but does not validate that a new
user-supplied path matches that declaration. Verify the local file hashes against
the manifest when claiming an exact reproduction. Package versions are pinned
above; platform-specific builds and all transitive model dependencies are not
fully wheel-hash locked.

```sh
PYTHONPATH=src .venv/bin/python \
  transfer-study/run_transfer.py --config models.local.json \
  --candidates transfer-study/evidence/native-json-candidates.json \
  --model qwen3-14b --split build --output /tmp/new-build-run
PYTHONPATH=src .venv/bin/python \
  transfer-study/run_transfer.py --config models.local.json \
  --candidates transfer-study/evidence/native-json-candidates.json \
  --model qwen3-14b --split heldout --output /tmp/new-heldout-run
```

Each output directory must be new. A run records its protocol before loading
the model and appends completed episodes immediately. Run models serially.
Change `--model` to `tacit-4b` for the replication. Both model references are
pinned in their recorded protocols. Tool oracles remain private to the harness;
only tool observations enter the conversation.

Completed results and raw evidence belong to this feature branch. The
[next experiment](NEXT_EXPERIMENT.md) proposes a harder test with real library
upgrades and less privileged dependency information.

## Verify recorded evidence without models

The standard-library verifier replays tool actions and checks candidate payloads,
source hashes, exact initial prompts, aliases, coverage and scoring. It does not
regenerate model responses. Use a new output path:

```sh
python3.12 -S transfer-study/verify_transfer.py \
  --run transfer-study/evidence/calibration-v3-qwen3-14b \
  --run transfer-study/evidence/calibration-tacit-4b \
  --run transfer-study/evidence/heldout-qwen3-14b \
  --run transfer-study/evidence/heldout-tacit-4b \
  --output /tmp/verified-transfer-analysis.json
python3.12 -S -m unittest discover -s transfer-study -p test_verify_transfer.py -v
python3.12 -S transfer-study/real-api-pilot/verify.py \
  --directory transfer-study/real-api-pilot/evidence
```

The [real NumPy upgrade pilot](real-api-pilot/README.md) is separate from the LLM
study. [PLOTS.md](PLOTS.md) describes regenerating SVG, PDF and PNG figures from
the completed verifier analysis in an isolated plotting environment.
