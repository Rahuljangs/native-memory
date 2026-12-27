"""Plot ONLY the completed combined analysis produced by build_results_report.py.

Run after final interface/tokenizer audits and report construction:
    transfer-study/plotting/.venv/bin/python revalidation-study/plot_interface.py

Offline CI verification of committed analysis, report, manifest and exports:
    python3.12 revalidation-study/plot_interface.py --check

The check path uses only the standard library. It freshly replays the report
builder and checks exact analysis/report equality plus figure data and hashes;
it does not re-render pixels or require Matplotlib to be installed.

This script never reads in-progress episode logs for outcomes, loads a model,
or performs inference. Missing, partial, unverified or stale analysis is refused.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import platform
import sys

HERE = Path(__file__).resolve().parent
MODELS = ("qwen3-14b", "tacit-4b")
MODEL_LABELS = {"qwen3-14b": "Qwen3-14B", "tacit-4b": "Tacit-4B"}
MODES = ("prompt_only", "constrained")
POLICIES = ("none", "raw", "whole", "components")
POLICY_LABELS = ("No memory", "Raw note", "Whole-note\nretirement", "Component\nretirement")
CONDITIONS = {"stable_unseen_instance", "irrelevant_fact_edit", "relevant_fact_edit",
              "incompatible_version_change", "equivalent_version_bump", "deleted_dependency"}
METRICS = ("correct", "cases", "calls", "parse_errors", "interface_errors",
           "tool_contract_errors", "precondition_errors", "accepted_wrong_runs",
           "accepted_wrong_abstentions", "get_contract_calls", "read_facts_calls",
           "input_tokens", "output_tokens")
ERRORS = ("parse_errors", "interface_errors", "tool_contract_errors", "precondition_errors",
          "accepted_wrong_runs", "accepted_wrong_abstentions")
COLORS = {"prompt_only": "#476F9C", "constrained": "#DC982E"}
MODE_LABELS = {"prompt_only": "JSON Schema · prompt only", "constrained": "Same schema · constrained decoding"}
TEXT = "#1C2937"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verify_input_hashes(hashes):
    require(isinstance(hashes, dict) and bool(hashes), "Combined analysis has no source bindings")
    for relative, expected in hashes.items():
        path = (HERE / relative).resolve()
        require(path.is_relative_to(HERE.resolve()), "Analysis input path escapes the study directory")
        require(path.is_file() and sha(path) == expected, "Analysis input is absent or stale: " + relative)


def load_complete_analysis(path):
    """Gate both models and complete denominators before exposing outcomes."""
    require(path.is_file(), "Final combined analysis is missing; finish both runs and final audits first")
    data = json.loads(path.read_text())
    require(data.get("schema") == "native-memory-revalidation-combined-analysis-v1",
            "Expected final build_results_report.py analysis, not raw/partial verification")
    require(data.get("passed") is True, "Combined analysis did not pass")
    models = data.get("models", {})
    require(set(models) == set(MODELS), "Both completed models are required")
    for name in MODELS:
        model = models[name]
        require(model.get("split") == "heldout" and model.get("independent_instances") == 6
                and model.get("policy_cases") == 288, "Heldout model metadata is missing or incomplete")
        require(model.get("architecture") == "mlx_lm.models.qwen3.Model",
                "Architecture changed; update the declared figure scope")
        require(type(model.get("unique_episodes")) is int and model["unique_episodes"] > 0
                and type(model.get("actual_model_calls")) is int and model["actual_model_calls"] > 0,
                "Actual execution denominators are missing")
        require(set(model.get("modes", {})) == set(MODES), "Both decoder modes are required")
        require(set(model.get("by_condition", {})) == CONDITIONS, "All six paired conditions are required")
        for mode in MODES:
            require(set(model["modes"][mode]) == set(POLICIES), "All four memory policies are required")
            for policy in POLICIES:
                require(model["modes"][mode][policy].get("cases") == 36,
                        "Each model/mode/policy needs all 36 cases")
    require(data.get("report_generator_sha256") == sha(HERE / "build_results_report.py"),
            "Combined analysis was built by a different report-generator source")
    verify_input_hashes(data.get("inputs_sha256"))
    # Only after all completion/source gates above, check displayed numerators.
    for model in models.values():
        for mode in MODES:
            for policy in POLICIES:
                metric = model["modes"][mode][policy]
                require(all(type(metric.get(k)) is int and metric[k] >= 0 for k in METRICS),
                        "Invalid or missing integer metric")
                require(metric["correct"] <= 36 and 36 <= metric["calls"] <= 108,
                        "Outcome/action count exceeds the task budget")
                require(math.isclose(metric["mean_calls"], metric["calls"] / 36, abs_tol=1e-12),
                        "Mean calls differs from recorded numerator")
                for condition in CONDITIONS:
                    require(model["by_condition"][condition][mode][policy]["cases"] == 6,
                            "Condition coverage is incomplete")
                for key in METRICS:
                    require(sum(model["by_condition"][c][mode][policy][key] for c in CONDITIONS) == metric[key],
                            "Condition counts differ from aggregate: " + key)
    return data


def verify_report(data):
    """Rebuild analysis and report from receipts without changing any files."""
    source = HERE / "build_results_report.py"
    require(data["report_generator_sha256"] == sha(source), "Report-builder source changed")
    spec = importlib.util.spec_from_file_location("interface_figure_report_check", source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    fresh = module.gather(HERE)
    require(fresh == data, "Saved analysis differs from freshly replayed evidence")
    report = HERE / "RESULTS.md"
    require(report.is_file(), "Final RESULTS.md is missing")
    require(report.read_bytes() == module.render(fresh).encode("utf-8"),
            "RESULTS.md differs from the report reproduced from evidence")
    return sha(report)


def plotted_data(data):
    """The exact displayed numeric projection, shared by rendering and checking."""
    return {
        model: {
            mode: {
                policy: {"correct": cell["correct"], "cases": cell["cases"],
                         "calls": cell["calls"], "mean_calls": cell["calls"] / cell["cases"],
                         "error_counts": {key: cell[key] for key in ERRORS}}
                for policy, cell in data["models"][model]["modes"][mode].items()
            } for mode in MODES
        } for model in MODELS
    }


def verify_manifest(manifest, output, data, analysis_hash, report_hash):
    """Verify bindings and numeric projection; this is not a pixel-content audit."""
    require(manifest.get("schema") == "native-memory-interface-figures-v1", "Unknown figure manifest")
    generator = manifest.get("generator", {})
    require(generator.get("path") == "revalidation-study/plot_interface.py"
            and generator.get("sha256") == sha(Path(__file__))
            and generator.get("backend") == "Agg", "Figure-generator source binding differs")
    require(manifest.get("analysis_sha256") == analysis_hash
            and manifest.get("analysis_schema") == data["schema"], "Figure analysis binding differs")
    require(manifest.get("report_sha256") == report_hash
            and manifest.get("report_path") == "RESULTS.md"
            and manifest.get("report_generator_sha256") == data["report_generator_sha256"],
            "Figure report binding differs")
    require(manifest.get("bound_inputs_sha256") == data["inputs_sha256"], "Figure evidence bindings differ")
    require(manifest.get("policy_order") == list(POLICIES)
            and manifest.get("mode_order") == list(MODES), "Figure arm order differs")
    require(manifest.get("data") == plotted_data(data), "Figure numeric data differs from verified analysis")
    expected = {"interface-outcomes." + suffix for suffix in ("png", "svg", "pdf")}
    outputs = manifest.get("outputs_sha256", {})
    require(set(outputs) == expected, "Exactly the three expected figure exports are required")
    for name, digest in outputs.items():
        path = output / name
        require(path.is_file() and sha(path) == digest, "Figure export is absent or stale: " + name)
    svg = (output / "interface-outcomes.svg").read_text()
    require(all(line.rstrip() == line for line in svg.splitlines()), "Figure SVG has trailing whitespace")


def style():
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.edgecolor": "#AAB6BF", "axes.linewidth": .7,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "native-memory-standard-interface-v1",
    })


def figure(data):
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    fig = plt.figure(figsize=(12.8, 9.7))
    grid = fig.add_gridspec(2, 2, left=.07, right=.975, bottom=.19, top=.805,
                           hspace=.68, wspace=.21)
    width = .34
    plotted = plotted_data(data)
    for row_index, model_name in enumerate(MODELS):
        model = data["models"][model_name]
        success_ax = fig.add_subplot(grid[row_index, 0])
        calls_ax = fig.add_subplot(grid[row_index, 1])
        for mode_index, mode in enumerate(MODES):
            centers = [index + (mode_index - .5) * width for index in range(4)]
            cells = [model["modes"][mode][policy] for policy in POLICIES]
            correct = [cell["correct"] for cell in cells]
            means = [cell["calls"] / cell["cases"] for cell in cells]
            success_ax.bar(centers, correct, width=width, color=COLORS[mode], zorder=3)
            calls_ax.bar(centers, means, width=width, color=COLORS[mode], zorder=3)
            for x, count in zip(centers, correct):
                success_ax.text(x, count + .7, str(count), ha="center", va="bottom", fontsize=9)
            for x, count in zip(centers, means):
                calls_ax.text(x, count + .055, f"{count:.2f}", ha="center", va="bottom", fontsize=9)
        success_ax.set_ylim(0, 39.5)
        success_ax.set_yticks([0, 6, 12, 18, 24, 30, 36])
        success_ax.set_ylabel("Correct tasks / 36")
        success_ax.set_title("Task completion", loc="left", fontsize=11, fontweight="bold", pad=10)
        calls_ax.set_ylim(0, 3.30)
        calls_ax.set_yticks([0, 1, 2, 3])
        calls_ax.set_ylabel("Tool calls per case")
        calls_ax.set_title("Action cost", loc="left", fontsize=11, fontweight="bold", pad=10)
        for ax in (success_ax, calls_ax):
            ax.set_xticks(range(4), POLICY_LABELS, fontsize=9)
            ax.tick_params(axis="x", length=0, pad=9)
            ax.tick_params(axis="y", labelsize=9)
            ax.set_axisbelow(True)
            ax.grid(axis="y", color="#E5EAEE", linewidth=.7)
            ax.spines[["top", "right"]].set_visible(False)
            ax.set_xlim(-.65, 3.65)
        y = .855 if row_index == 0 else .467
        fig.text(.035, y,
            f"{'A' if row_index == 0 else 'B'}  {MODEL_LABELS[model_name]}  ·  "
            f"{model['unique_episodes']} unique episodes / {model['actual_model_calls']} actual model calls",
            fontsize=11.5, fontweight="bold")
    fig.text(.035, .966, "Standard tool interface: decoding and task completion",
             fontsize=16, fontweight="bold", va="top")
    fig.legend(handles=[Patch(facecolor=COLORS[m], label=MODE_LABELS[m]) for m in MODES],
               loc="upper center", bbox_to_anchor=(.52, .925), ncol=2,
               frameon=False, fontsize=10, handlelength=1.7, columnspacing=2.0)
    fig.text(.035, .102,
        "Post-observation ablation: 36 paired conditions reuse six independent inputs per model. Both models use Qwen3.\n"
        "Aliased policies share traces; they are not independent reruns. Same public schemas and action availability in both modes.\n"
        "Constrained canonical serialization can affect choices; it does not guarantee semantic correctness.\n"
        "Call counts include rejected actions. Fewer calls do not by themselves establish better answers or lower latency.",
        fontsize=8.8, color="#465563", va="top", linespacing=1.65)
    return fig, plotted


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", type=Path, default=HERE / "evidence/analysis.json")
    parser.add_argument("--output", type=Path, default=HERE / "interface-figures")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--check", action="store_true",
                        help="Reproduce report/analysis and verify existing figures; stdlib only, no writes")
    args = parser.parse_args()
    require(not (args.check and args.overwrite), "--check cannot be combined with --overwrite")
    data = load_complete_analysis(args.analysis)
    source_hash = sha(args.analysis)
    generator_hash = sha(Path(__file__))
    report_hash = verify_report(data)
    destinations = [args.output / ("interface-outcomes." + extension) for extension in ("png", "svg", "pdf")]
    manifest_path = args.output / "manifest.json"
    if args.check:
        require(manifest_path.is_file(), "Figure manifest is missing")
        manifest_hash = sha(manifest_path)
        verify_manifest(json.loads(manifest_path.read_text()), args.output, data, source_hash, report_hash)
        verify_input_hashes(data["inputs_sha256"])
        require(sha(args.analysis) == source_hash and sha(HERE / "RESULTS.md") == report_hash
                and sha(manifest_path) == manifest_hash and sha(Path(__file__)) == generator_hash,
                "A bound artifact changed during verification")
        print(json.dumps({"passed": True, "check_only": True, "fresh_report_replay": True,
                          "exports": len(destinations), "analysis_sha256": source_hash,
                          "report_sha256": report_hash, "manifest_sha256": manifest_hash}))
        return
    require(args.overwrite or not any(p.exists() for p in destinations + [manifest_path]),
            "Output exists; use --overwrite explicitly")
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    style()
    fig, plotted = figure(data)
    args.output.mkdir(parents=True, exist_ok=True)
    for destination in destinations:
        extension = destination.suffix
        metadata = {"Date": None} if extension == ".svg" else {"CreationDate": None, "ModDate": None} if extension == ".pdf" else None
        fig.savefig(destination, dpi=190, metadata=metadata)
        if extension == ".svg":
            destination.write_text("\n".join(line.rstrip() for line in destination.read_text().splitlines()) + "\n")
    plt.close(fig)
    require(sha(args.analysis) == source_hash, "Analysis changed during plotting")
    require(sha(HERE / "RESULTS.md") == report_hash and sha(Path(__file__)) == generator_hash,
            "Report or plot-generator source changed during plotting")
    verify_input_hashes(data["inputs_sha256"])
    manifest = {
        "schema": "native-memory-interface-figures-v1",
        "generator": {"path": "revalidation-study/plot_interface.py", "sha256": generator_hash,
                      "python": platform.python_version(), "matplotlib": matplotlib.__version__, "backend": "Agg"},
        "analysis_sha256": source_hash, "analysis_schema": data["schema"],
        "report_path": "RESULTS.md", "report_sha256": report_hash,
        "report_generator_sha256": data["report_generator_sha256"],
        "bound_inputs_sha256": data["inputs_sha256"],
        "outputs_sha256": {path.name: sha(path) for path in destinations},
        "policy_order": list(POLICIES), "mode_order": list(MODES), "data": plotted,
        "error_definitions": {
            "parse_errors": "Generated text is not a complete JSON object; also counted among interface rejections.",
            "interface_errors": "Rejected by the exposed standardized schema, including missing/extra fields.",
            "tool_contract_errors": "Passed the exposed schema but rejected by the current underlying tool contract.",
            "precondition_errors": "Abstention attempted before the required fact-read confirmation.",
            "accepted_wrong_runs": "Accepted run whose result failed the private task evaluator.",
            "accepted_wrong_abstentions": "Accepted abstention whose missing-source result failed the private task evaluator.",
        },
        "limits": [
            "Final combined analysis only; no partial or build outcomes can populate the plot.",
            "Six reused independent inputs per model, paired across 36 conditions; no significance or independence claim.",
            "Both checkpoints use Qwen3; this is not replication across unrelated architectures.",
            "Aliased memory policies and equivalent backend payloads share model traces.",
            "Constrained canonical serialization can affect choice; no semantic-correctness or latency guarantee.",
        ],
    }
    verify_manifest(manifest, args.output, data, source_hash, report_hash)
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"exports": len(destinations), "manifest": str(manifest_path.relative_to(HERE.parent))}))


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError, TypeError, OSError) as exc:
        print("Figure refused: " + str(exc), file=sys.stderr)
        raise SystemExit(2)
