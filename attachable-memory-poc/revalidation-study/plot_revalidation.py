"""Scientific figures from verified CPU receipts; no inference or canvas."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch

HERE = Path(__file__).resolve().parent
EVIDENCE = HERE / "evidence"
OUTCOMES = (
    ("correct_reuse", "Correct reuse", "#00856A"),
    ("unsafe_reuse", "Unsafe reuse", "#CC4C30"),
    ("appropriate_abstention", "Appropriate abstention", "#8DA3B3"),
    ("unnecessary_abstention", "Unnecessary abstention", "#E4AC3B"),
)
METHODS = ("raw", "retire", "random_tuned", "full", "selective")
TEXT = "#1C2937"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_verified():
    files = {
        "main_results": EVIDENCE / "selection.json",
        "main_verification": EVIDENCE / "selection-verification.json",
        "stress_results": EVIDENCE / "stress/results.json",
        "stress_verification": EVIDENCE / "stress/verification.json",
    }
    values = {name: json.loads(path.read_text()) for name, path in files.items()}
    main, stress = values["main_results"], values["stress_results"]
    for prefix, expected_name in (("main", "selection_sha256"), ("stress", "results_sha256")):
        check = values[prefix + "_verification"]
        if check.get("passed") is not True or check.get("errors"):
            raise ValueError("Input verification did not pass: " + prefix)
        if check[expected_name] != sha(files[prefix + "_results"]):
            raise ValueError("Verified result hash differs: " + prefix)
        if check["summary"] != values[prefix + "_results"]["summary"]:
            raise ValueError("Verified summary differs: " + prefix)
    matched_full = main["curves_summary"]["nearest"]["6"]
    if matched_full != values["main_verification"]["curves_summary"]["nearest"]["6"]:
        raise ValueError("Main order-matched full curve is not verified")
    main_rows = {method: main["summary"][method] for method in METHODS}
    main_rows["full"] = matched_full
    stress_rows = {method: stress["summary"][method] for method in METHODS}
    for rows, total in ((main_rows, 60), (stress_rows, 169)):
        for method, row in rows.items():
            if row["tasks"] != total or sum(row[key] for key, _, _ in OUTCOMES) != total:
                raise ValueError("Outcome partition/denominator differs: " + method)
            if row["reuse"] != row["correct_reuse"] + row["unsafe_reuse"]:
                raise ValueError("Reuse denominator differs")
            if not 0 <= row["accepted_wrong"] <= row["unsafe_reuse"]:
                raise ValueError("Accepted-wrong subset differs")
    if main["independent_procedures"] != 30 or main["library_clusters"] != 3 or stress["eligible_procedures"] != 25:
        raise ValueError("Procedure/family counts differ")
    return files, main, stress, main_rows, stress_rows


def style():
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10,
        "axes.labelcolor": TEXT, "text.color": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.edgecolor": "#B8C1C9", "axes.linewidth": .7,
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "native-memory-cpu-revalidation-v1",
        "savefig.facecolor": "white", "figure.facecolor": "white",
    })


def panel(outcome_ax, cost_ax, rows, *, total, stress=False):
    labels = ["Raw reuse", "Retire after upgrade", "Random, tuned budget",
              "Full replay\n(bank order)" if stress else "Full replay\n(nearest order)", "Selective replay"]
    positions = list(range(len(METHODS)))
    left = [0] * len(METHODS)
    for key, _, color in OUTCOMES:
        values = [rows[method][key] for method in METHODS]
        outcome_ax.barh(positions, values, left=left, height=.64, color=color,
                        edgecolor="white", linewidth=.6, zorder=3)
        for index, (value, origin) in enumerate(zip(values, left)):
            if value >= 4:
                contrast = "white" if key in {"correct_reuse", "unsafe_reuse"} else "#17212B"
                outcome_ax.text(origin + value / 2, index, str(value), ha="center", va="center",
                                fontsize=10, color=contrast, fontweight="medium", zorder=4)
            elif value > 0:
                # The single stress failure must stay visible despite its narrow segment.
                outcome_ax.annotate(f"{value} unsafe", (origin + value / 2, index),
                    xytext=(origin + value / 2 + total * .075, index - .40),
                    ha="left", va="center", fontsize=9, color=color,
                    arrowprops={"arrowstyle": "-", "color": color, "lw": .8}, zorder=5)
        left = [origin + value for origin, value in zip(left, values)]
    outcome_ax.set_yticks(positions, labels)
    outcome_ax.set_xlim(0, total)
    outcome_ax.set_xticks([0, 15, 30, 45, 60] if total == 60 else [0, 40, 80, 120, 169])
    outcome_ax.set_xlabel(f"Downstream tasks (n = {total})", labelpad=7)
    outcome_ax.set_title("Outcome partition", loc="left", fontsize=11, pad=10, fontweight="bold")
    probes = [rows[method]["probe_calls"] for method in METHODS]
    cost_ax.barh(positions, probes, height=.64, color="#344E68", zorder=3)
    limit = max(probes) * 1.16
    for index, count in enumerate(probes):
        cost_ax.text(count + limit * .025, index, str(count), va="center", ha="left",
                     fontsize=10, color=TEXT, fontweight="medium")
    cost_ax.set_xlim(0, limit)
    cost_ax.set_xticks([0, 50, 100, 150] if not stress else [0, 200, 400, 600])
    cost_ax.set_xlabel("Charged validation probe calls", labelpad=7)
    cost_ax.set_title("Validation cost", loc="left", fontsize=11, pad=10, fontweight="bold")
    cost_ax.set_yticks(positions, [""] * len(positions))
    for ax in (outcome_ax, cost_ax):
        ax.set_ylim(4.65, -.65)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#E6EAED", linewidth=.7)
        ax.tick_params(axis="y", length=0, pad=9)
        ax.tick_params(axis="x", labelsize=9)
        ax.spines[["top", "right", "left"]].set_visible(False)
    return {"method_order": list(METHODS), "labels": labels, "rows": rows, "denominator": total,
            "full_replay_order": "bank" if stress else "nearest"}


def legend(fig, y):
    handles = [Patch(facecolor=color, label=label) for _, label, color in OUTCOMES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(.56, y), ncol=4,
               frameon=False, fontsize=9, handlelength=1.5, columnspacing=1.5)


def single(rows, *, stress=False):
    fig = plt.figure(figsize=(12.4, 5.9))
    grid = fig.add_gridspec(1, 2, left=.21, right=.975, bottom=.245, top=.735,
                           width_ratios=(1.75, 1), wspace=.27)
    data = panel(fig.add_subplot(grid[0]), fig.add_subplot(grid[1]), rows, total=169 if stress else 60, stress=stress)
    title = "Supplementary input perturbation stress test" if stress else "Procedure reuse after real library upgrades"
    subtitle = ("169 eligible inputs · 25 procedures · same 3 library families · no policy retuning"
                if stress else "Main replay: 60 tasks · 30 authored procedures · 3 library families")
    fig.text(.035, .956, title, fontsize=17, fontweight="bold", va="top")
    fig.text(.035, .898, subtitle, fontsize=10.5, color="#4F5E6C", va="top")
    legend(fig, .843)
    notes = (
        "Full replay uses original bank order; the main study's nearest-order full control is not a stress arm.\n"
        "Selective replay has 1 unsafe reuse (an exception); its accepted-wrong count is 0.\n"
        "Offline probe accounting, not latency. Abstention is not task completion; passing probes are not a safety proof."
        if stress else
        "Full replay uses the same nearest-input ordering as selective replay, with budget 6 (verified curve control).\n"
        "Original bank-order full replay uses 250 probes; the order-matched full control shown here uses 170.\n"
        "Offline probe accounting, not latency. Abstention is not task completion; passing probes are not a safety proof."
    )
    fig.text(.035, .135, notes, fontsize=9, color="#465563", va="top", linespacing=1.65)
    return fig, data


def overview(main_rows, stress_rows):
    fig = plt.figure(figsize=(12.4, 9.8))
    grid = fig.add_gridspec(2, 2, left=.21, right=.975, bottom=.13, top=.80,
                           width_ratios=(1.75, 1), wspace=.27, hspace=.72)
    main = panel(fig.add_subplot(grid[0, 0]), fig.add_subplot(grid[0, 1]), main_rows, total=60)
    stress = panel(fig.add_subplot(grid[1, 0]), fig.add_subplot(grid[1, 1]), stress_rows, total=169, stress=True)
    fig.text(.035, .965, "Scoped procedure revalidation: outcomes and probe cost", fontsize=16, fontweight="bold", va="top")
    legend(fig, .925)
    fig.text(.035, .855, "A  Main replay · 60 tasks / 30 procedures / 3 library families", fontsize=11.5, fontweight="bold")
    fig.text(.035, .451, "B  Input stress · 169 inputs / 25 procedures / same 3 families", fontsize=11.5, fontweight="bold")
    fig.text(.035, .073,
        "A: full replay uses nearest-input order (170 probes); original bank-order full uses 250. B: full uses bank order (693).\n"
        "Different full-replay orderings and task denominators; do not pool panels. Offline probe costs, no latency claim.\n"
        "Abstention is not task completion. Probe agreement is not a safety proof; selective stress includes one failed reuse.",
        fontsize=8.8, color="#465563", va="top", linespacing=1.6)
    return fig, {"main": main, "stress": stress}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "figures")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    files, main_result, stress_result, main_rows, stress_rows = load_verified()
    style()
    stems = ("revalidation-main", "revalidation-stress", "revalidation-overview")
    targets = [args.output / (stem + "." + extension) for stem in stems for extension in ("png", "svg", "pdf")]
    manifest_path = args.output / "manifest.json"
    if not args.overwrite and any(path.exists() for path in targets + [manifest_path]):
        raise FileExistsError("Refusing to overwrite figures; use --overwrite explicitly")
    args.output.mkdir(parents=True, exist_ok=True)
    figures = (single(main_rows), single(stress_rows, stress=True), overview(main_rows, stress_rows))
    plotted = {}
    for stem, (fig, data) in zip(stems, figures):
        plotted[stem] = data
        for extension in ("png", "svg", "pdf"):
            metadata = {"Date": None} if extension == "svg" else {"CreationDate": None, "ModDate": None} if extension == "pdf" else None
            destination = args.output / (stem + "." + extension)
            fig.savefig(destination, dpi=190, metadata=metadata)
            if extension == "svg":
                destination.write_text("\n".join(line.rstrip() for line in destination.read_text().splitlines()) + "\n")
        plt.close(fig)
    manifest = {
        "schema": "native-memory-cpu-revalidation-figures-v1",
        "generator": {"path": "revalidation-study/plot_revalidation.py", "sha256": sha(Path(__file__)),
                      "python": platform.python_version(), "matplotlib": matplotlib.__version__, "backend": "Agg"},
        "inputs": {str(path.relative_to(HERE.parent)): sha(path) for path in files.values()},
        "outputs": {path.name: sha(path) for path in targets},
        "data": plotted,
        "limits": ["Only verified CPU replay and perturbation results; no ongoing LLM runs.",
                   "Main full comparator is nearest-order budget6 from verified curves, not the bank-order primary full row.",
                   "Stress full comparator is bank order; no nearest-order full stress comparator was measured.",
                   "Tasks are clustered in procedures and three library families; no independence, significance, latency or safety-proof claim."],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"figures": len(stems), "exports": len(targets), "manifest": str(manifest_path.relative_to(HERE.parent))}))


if __name__ == "__main__":
    main()
