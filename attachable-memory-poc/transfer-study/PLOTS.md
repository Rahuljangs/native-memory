# Scientific figure exports

`plot_results.py` exports two standalone figures in SVG, PDF and PNG from the final `verify_transfer.py` analysis. It requires **both completed, passing held-out Qwen3-14B and Tacit-4B runs**, 36 cases per policy, six independent inputs and consistent condition totals. Build/calibration runs are excluded; calibration-only, partial, failed, duplicated-model or inconsistent analysis is rejected before importing plotting packages or writing output.

From the repository directory:

```sh
python3.12 -m venv transfer-study/plotting/.venv
transfer-study/plotting/.venv/bin/python -m pip install -r transfer-study/plotting/requirements.lock.txt
transfer-study/plotting/.venv/bin/python transfer-study/plot_results.py transfer-study \
  --analysis evidence/analysis.json --output-dir figures
```

The positional `ROOT` is the transfer-study directory. Analysis and output paths may be absolute; relative paths resolve beneath `ROOT`. `--validate-only` checks final data without writing figures. No machine-specific paths are embedded in the script, output receipt or captions. Rendering uses Matplotlib's CPU `Agg` backend, not MLX or inference.

`transfer-overview.svg`, `.pdf` and `.png` show correct tasks/36 and mean calls per case for each model, with accepted-but-incorrect execution counts. `transfer-conditions.svg`, `.pdf` and `.png` show condition-level correct cases/6 and mean calls. Captions disclose paired conditions, six independent inputs, shared policy traces, backend aliases and the source date, 27 Dec 2026. There are no confidence intervals or significance claims. `figure-provenance.json` records source and script hashes, Matplotlib's version, export formats and PNG resolution.

SVG text remains editable; PDF fonts are embedded. PNG previews are rendered at 180 DPI for visual inspection and inline display. Final figures must be visually inspected after rendering from actual completed results. A passing verifier is required; the plotting script performs aggregate consistency checks and does not independently replay raw model receipts.
