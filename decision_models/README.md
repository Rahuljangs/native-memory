# Pinned open decision model

This directory records the independently licensed open model used for the
typed-decision memory experiment. It does not contain TypeSafe Jev weights.

- Model: [morriszjm/Tacit-4B](https://huggingface.co/morriszjm/Tacit-4B).
- Revision: `af3fa1dc3cd98f937ab2ccedd4df8613fce5f1e5`.
- Architecture: Qwen3 causal transformer, original BF16, ordinary full-attention KV.
- License: Apache-2.0; the downloaded license is retained in `reference/LICENSE`.
- Trained interface: one forward pass, option-label logits, normalized over the
  requested labels. Adaptive chain-of-thought is disabled in this experiment.

Run from the project root:

```sh
.venv/bin/python decision_models/download_model.py
```

The downloader pins the commit, checks a 9 GB size ceiling, stores files in the
task-local `.hf-cache`, and validates file sizes and SHA-256 hashes. It uses no
authentication, remote model code, pickle checkpoints or weight quantization.
`tacit4b_record.json` is created only after download and verification finish.

`reference/tacit_decision.py` is an **unexecuted reference copy** of the published
Apache-2.0 interface. The memory runtime preserves its trained prompt and label
contract while executing the downloaded weights with the local MLX Qwen3
implementation. Backend parity tests concern this MLX execution, not bitwise
identity across PyTorch, vLLM and MLX floating-point kernels.
