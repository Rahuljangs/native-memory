#!/usr/bin/env python3
"""Export held-out transfer figures from completed, passing verifier analysis.

Usage: python plot_results.py ROOT --analysis evidence/analysis.json --output-dir figures
ROOT is the transfer-study directory; relative paths are resolved beneath ROOT.
Validation runs before importing matplotlib or creating output files.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import textwrap


POLICIES = ("none", "raw", "whole", "components")
LABELS = ("No saved\nmemory", "Raw saved\nnote", "Whole-note\nretirement", "Component\nretirement")
COLORS = ("#61788C", "#8B6FAD", "#D58B35", "#238A79")
CONDITIONS = ("stable_unseen_instance", "irrelevant_fact_edit", "relevant_fact_edit",
              "incompatible_version_change", "equivalent_version_bump", "deleted_dependency")
CONDITION_LABELS = ("Stable unseen input", "Irrelevant fact edit", "Relevant fact edit",
                    "Incompatible API change", "Equivalent version bump", "Deleted dependency")
MODEL_NAMES = ("Qwen3-14B", "Tacit-4B")
DATE = "27 Dec 2026"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def integer(value, low, high):
    return type(value) is int and low <= value <= high


def check_metrics(metrics, count, context):
    require(metrics.get("n") == count and metrics.get("cases") == count,
            context + ": unexpected case count")
    require(integer(metrics.get("correct"), 0, count), context + ": invalid correct count")
    require(integer(metrics.get("accepted_wrong"), 0, count - metrics["correct"]),
            context + ": invalid accepted-but-wrong count")
    require(integer(metrics.get("total_calls"), count, 3 * count), context + ": invalid total calls")
    require(metrics.get("calls") == metrics["total_calls"], context + ": call aliases differ")
    mean = metrics.get("mean_calls")
    require(type(mean) in (int, float) and math.isfinite(mean)
            and math.isclose(mean, metrics["total_calls"] / count, rel_tol=1e-10, abs_tol=1e-10),
            context + ": mean calls differs from measured total/count")


def validate_analysis(analysis):
    require(analysis.get("schema_version") == 1, "Expected verifier schema_version=1")
    require(analysis.get("passed") is True, "Verifier did not pass")
    audit = analysis.get("candidate_audit", {})
    require(audit.get("passed") is True and not audit.get("errors"), "Candidate verification did not pass")
    selected = {}
    for run in analysis.get("runs", []):
        if run.get("split") == "build":
            continue
        require(run.get("split") == "heldout", "Unknown run split")
        require(run.get("completed") is True, "Incomplete held-out run cannot be plotted")
        require(run.get("passed") is True and not run.get("errors"), "Held-out verification did not pass")
        name = run.get("run", "").lower()
        if "qwen3-14b" in name:
            model = "Qwen3-14B"
        elif "tacit-4b" in name:
            model = "Tacit-4B"
        else:
            raise ValueError("Unknown held-out model run: " + name)
        require(model not in selected, "Multiple held-out runs for " + model + "; select final runs explicitly")
        require(run.get("independent_instances") == 6, model + ": expected six independent inputs")
        require(run.get("policy_cases") == 144, model + ": expected 36 cases per four policies")
        require(integer(run.get("unique_episodes"), 36, 144)
                and run["unique_episodes"] == run.get("expected_unique_episodes"),
                model + ": incomplete or invalid unique episode count")
        require(integer(run.get("actual_model_calls"), run["unique_episodes"], 3 * run["unique_episodes"]),
                model + ": invalid actual model call count")
        require(set(run.get("policies", {})) == set(POLICIES), model + ": wrong policy set")
        require(set(run.get("by_condition", {})) == set(CONDITIONS), model + ": wrong condition coverage")
        for policy in POLICIES:
            check_metrics(run["policies"][policy], 36, model + "/" + policy)
            for condition in CONDITIONS:
                require(set(run["by_condition"][condition]) == set(POLICIES), "Incomplete condition policies")
                check_metrics(run["by_condition"][condition][policy], 6, model + "/" + condition + "/" + policy)
            for metric in ("correct", "total_calls", "accepted_wrong"):
                require(sum(run["by_condition"][c][policy][metric] for c in CONDITIONS)
                        == run["policies"][policy][metric], model + ": condition totals differ for " + metric)
        selected[model] = run
    require(set(selected) == set(MODEL_NAMES),
            "Need completed, verified held-out Qwen3-14B and Tacit-4B runs; calibration is not held-out evidence")
    return selected


def load_pyplot():
    try:
        import matplotlib
    except ImportError as exc:
        raise RuntimeError("Install the pinned plotting/requirements.lock.txt in an isolated environment") from exc
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "axes.titlesize": 11,
                         "axes.labelsize": 10, "svg.fonttype": "none", "pdf.fonttype": 42,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.facecolor": "white", "figure.facecolor": "white"})
    return matplotlib, plt


def caption_text(runs):
    traces = "; ".join(f"{model}: {runs[model]['unique_episodes']} unique episodes, "
                       f"{runs[model]['actual_model_calls']} actual model calls" for model in MODEL_NAMES)
    return (f"Source: verified local held-out receipts, {DATE}. Each policy has 36 paired condition cases "
            "from six independent inputs across three synthetic tool families; conditions are not independent samples. "
            "Identical policy prompts share one actual trace; backends with verified identical candidates are aliases, "
            "not additional trials. " + traces + ". No confidence intervals or significance claims.")


def save_figure(fig, path, title, caption):
    fig.text(0.055, 0.02, textwrap.fill(caption, 155), fontsize=8, color="#3F4A52", va="bottom")
    metadata = {"Title": title, "Creator": "Native Memory transfer-study/plot_results.py"}
    files = []
    for extension in ("svg", "pdf", "png"):
        target = path.with_suffix("." + extension)
        fig.savefig(target, metadata=metadata, bbox_inches="tight", pad_inches=0.15, dpi=180)
        if extension == "svg":
            # Matplotlib emits trailing spaces in path coordinates. Preserve
            # the SVG while keeping generated files clean under git diff --check.
            target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n")
        files.append(target.name)
    return files


def summary_figure(plt, runs, directory):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.0))
    fig.subplots_adjust(left=0.065, right=0.985, top=0.88, bottom=0.22, hspace=0.6, wspace=0.25)
    fig.suptitle("Saved procedures after facts and tools change", x=0.065, y=0.975, ha="left", fontsize=17)
    fig.text(0.065, 0.925, "Held-out policy cases • 36 cases per policy • three-action limit", fontsize=11, color="#46545D")
    for row, model in enumerate(MODEL_NAMES):
        metrics = [runs[model]["policies"][p] for p in POLICIES]
        left, right = axes[row]
        left.bar(range(4), [m["correct"] for m in metrics], color=COLORS, width=0.64)
        left.set(title=model + " — correct tasks", ylabel="Correct cases (out of 36)", ylim=(0, 43), yticks=(0, 12, 24, 36))
        left.axhline(36, color="#83909A", linestyle=":", linewidth=0.9)
        for i, m in enumerate(metrics):
            left.text(i, m["correct"] + 0.6, f"{m['correct']}/36\n{m['accepted_wrong']} accepted wrong",
                      ha="center", va="bottom", fontsize=8.5)
        right.bar(range(4), [m["mean_calls"] for m in metrics], color=COLORS, width=0.64)
        right.set(title=model + " — calls per case", ylabel="Mean tool calls per case", ylim=(0, 3.45), yticks=(0, 1, 2, 3))
        for i, m in enumerate(metrics):
            right.text(i, m["mean_calls"] + 0.055, f"{m['mean_calls']:.2f}", ha="center", va="bottom", fontsize=10)
        for ax in (left, right):
            ax.set_xticks(range(4), LABELS)
            ax.grid(axis="y", color="#DEE4E8", linewidth=0.6)
            ax.set_axisbelow(True)
    caption = ("Accepted wrong counts terminal tool executions that were accepted but incorrect for the task; "
               "it excludes rejected calls and is not the total failure count. " + caption_text(runs))
    files = save_figure(fig, directory / "transfer-overview", "Held-out procedural memory transfer", caption)
    plt.close(fig)
    return files


def condition_figure(plt, runs, directory):
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 6.8))
    fig.subplots_adjust(left=0.185, right=0.96, top=0.82, bottom=0.27, wspace=0.28)
    fig.suptitle("Outcomes by change condition", x=0.055, y=0.975, ha="left", fontsize=17)
    fig.text(0.055, 0.925, "Each cell: correct cases / 6, then mean tool calls per case", fontsize=11, color="#46545D")
    image = None
    for index, model in enumerate(MODEL_NAMES):
        ax = axes[index]
        values = [[runs[model]["by_condition"][c][p]["correct"] for p in POLICIES] for c in CONDITIONS]
        image = ax.imshow(values, cmap="YlGnBu", vmin=0, vmax=6, aspect="auto")
        ax.set_title(model, pad=14)
        ax.set_xticks(range(4), LABELS)
        ax.set_yticks(range(6), CONDITION_LABELS if index == 0 else [""] * 6)
        ax.tick_params(axis="both", length=0)
        for r, condition in enumerate(CONDITIONS):
            for col, policy in enumerate(POLICIES):
                m = runs[model]["by_condition"][condition][policy]
                ax.text(col, r, f"{m['correct']}/6\n{m['mean_calls']:.2f} calls", ha="center", va="center",
                        color="white" if m["correct"] >= 4 else "#18232A", fontsize=9)
    cax = fig.add_axes((0.37, 0.18, 0.4, 0.018))
    colorbar = fig.colorbar(image, cax=cax, orientation="horizontal", ticks=range(7))
    colorbar.set_label("Correct cases out of six within each condition", fontsize=9)
    files = save_figure(fig, directory / "transfer-conditions", "Held-out transfer by condition", caption_text(runs))
    plt.close(fig)
    return files


def resolve(root, path):
    return path if path.is_absolute() else root / path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="Transfer-study directory")
    parser.add_argument("--analysis", type=Path, default=Path("evidence/analysis.json"))
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--validate-only", action="store_true", help="Validate real final data; write no figures")
    args = parser.parse_args()
    try:
        source = resolve(args.root, args.analysis)
        raw = source.read_bytes()
        runs = validate_analysis(json.loads(raw))
        if args.validate_only:
            print("Validated completed held-out Qwen3-14B and Tacit-4B: 36 cases per policy, six independent inputs.")
            return 0
        matplotlib, plt = load_pyplot()
        directory = resolve(args.root, args.output_dir)
        directory.mkdir(parents=True, exist_ok=True)
        files = summary_figure(plt, runs, directory) + condition_figure(plt, runs, directory)
        receipt = {"source_date": DATE, "analysis_sha256": hashlib.sha256(raw).hexdigest(),
                   "plot_script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                   "matplotlib_version": matplotlib.__version__, "files": files,
                   "formats": ["svg", "pdf", "png"], "png_dpi": 180,
                   "units": "36 paired condition cases/policy/model; six independent inputs/model",
                   "shared_traces": True, "confidence_intervals": False,
                   "models": {model: {key: runs[model][key] for key in
                       ("run", "split", "completed", "unique_episodes", "actual_model_calls", "independent_instances")}
                       for model in MODEL_NAMES}}
        (directory / "figure-provenance.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({"files": files, "analysis_sha256": receipt["analysis_sha256"]}))
        return 0
    except (ValueError, KeyError, TypeError, OSError, RuntimeError) as exc:
        parser.exit(2, f"Cannot plot: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
