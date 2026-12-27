"""Scientific shared-probe-cache figure, gated on complete independent verification."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import platform

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EVIDENCE = HERE / "evidence/probe-cache"
STRATEGIES = ("nearest_1", "random_4", "full_nearest", "full_fixed")
LABELS = ("Nearest · cap 1", "Random · cap 4", "Full · nearest order", "Full · fixed order")
TEXT = "#1C2937"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def verified_data():
    paths = {name: EVIDENCE / filename for name, filename in
             (("results", "results.json"), ("verification", "verification.json"), ("freeze", "freeze.json"))}
    require(all(path.is_file() for path in paths.values()), "Completed probe-cache results and verification are required")
    verification = json.loads(paths["verification"].read_text())
    require(verification.get("passed") is True and verification.get("status") == "complete"
            and verification.get("errors") == [], "Independent probe-cache verification did not pass")
    require(verification["results_sha256"] == sha(paths["results"]), "Probe-cache verification is stale")
    require(verification["freeze_sha256"] == sha(paths["freeze"]), "Verified freeze hash differs")
    results = json.loads(paths["results"].read_text())
    freeze = json.loads(paths["freeze"].read_text())
    require(results["schema"] == "cross-query-probe-cache-results-v1" and
            results["freeze_sha256"] == sha(paths["freeze"]), "Result schema/freeze differs")
    require(results["model_calls"] == results["new_library_executions"] == 0, "Unexpected execution scope")
    require(freeze["post_result"] is True and freeze["before_first_control_evaluation"] is True,
            "Expected separately frozen post-result control")
    require(set(results["datasets"]) == set(verification["summary"]) == {"main", "stress"}, "Corpus coverage differs")
    for relative, expected in freeze["inputs_sha256"].items():
        path = (ROOT / relative).resolve()
        require(path.is_relative_to(ROOT.resolve()) and path.is_file() and sha(path) == expected,
                "Frozen control input is absent or changed: " + relative)
    data = {}
    for corpus, total in (("main", 60), ("stress", 169)):
        dataset = results["datasets"][corpus]
        require(dataset["query_order_sha256"] == freeze["query_order_sha256"][corpus], "Fixed query order differs")
        require(set(dataset["strategies"]) == set(STRATEGIES), "Strategy coverage differs")
        data[corpus] = {}
        for strategy in STRATEGIES:
            row = dataset["strategies"][strategy]["summary"]
            require(row == verification["summary"][corpus][strategy], "Verified strategy summary differs")
            require(row["tasks"] == total and
                    sum(row[k] for k in ("correct_reuse", "unsafe_reuse", "appropriate_abstention", "unnecessary_abstention")) == total,
                    "Outcome partition or task denominator differs")
            require(row["new_probe_calls"] == row["unique_cached_observations"], "Acquisition/unique observation counts differ")
            require(row["new_probe_calls"] + row["consumed_cache_hits"] == row["probe_calls"], "Consumed-evidence accounting differs")
            require(row["cache_lookup_calls"] >= row["cache_hits"] >= row["consumed_cache_hits"],
                    "Cache inspection accounting differs")
            data[corpus][strategy] = row
    return paths, verification, freeze, results, data


def make_figure(data):
    plt.rcParams.update({
        "font.family": "DejaVu Sans", "font.size": 10, "text.color": TEXT,
        "axes.labelcolor": TEXT, "xtick.color": TEXT, "ytick.color": TEXT,
        "axes.edgecolor": "#AAB6BF", "axes.linewidth": .7,
        "figure.facecolor": "white", "savefig.facecolor": "white",
        "pdf.fonttype": 42, "ps.fonttype": 42, "svg.fonttype": "none",
        "svg.hashsalt": "native-memory-shared-probe-cache-v1",
    })
    fig = plt.figure(figsize=(12.8, 9.7))
    grid = fig.add_gridspec(2, 2, left=.205, right=.975, bottom=.19, top=.805,
                           width_ratios=(1.20, 1), wspace=.14, hspace=.66)
    limit = max(row["new_probe_calls"] for corpus in data.values() for row in corpus.values()) * 1.14
    for row_index, (corpus, denominator) in enumerate((("main", 60), ("stress", 169))):
        cost = fig.add_subplot(grid[row_index, 0])
        table = fig.add_subplot(grid[row_index, 1])
        summaries = [data[corpus][strategy] for strategy in STRATEGIES]
        counts = [row["new_probe_calls"] for row in summaries]
        bars = cost.barh(range(4), counts, height=.60, color="#344E68", zorder=3)
        bars[2].set_edgecolor("#0C243A")
        bars[2].set_linewidth(1.4)
        for y, value in enumerate(counts):
            cost.text(value + limit * .025, y, str(value), ha="left", va="center", fontsize=10)
        cost.set_yticks(range(4), LABELS)
        cost.get_yticklabels()[2].set_fontweight("bold")
        cost.set_xlim(0, limit)
        cost.set_ylim(3.55, -.65)
        cost.set_xticks([0, 25, 50, 75, 100, 125])
        cost.set_xlabel("New probe acquisitions", labelpad=8)
        cost.set_title("Acquisition count", loc="left", fontsize=11, fontweight="bold", pad=10)
        cost.set_axisbelow(True)
        cost.grid(axis="x", color="#E6EAED", linewidth=.7)
        cost.tick_params(axis="y", length=0, pad=10)
        cost.tick_params(axis="x", labelsize=9)
        cost.spines[["top", "right", "left"]].set_visible(False)
        table.set_ylim(3.55, -.65)
        table.set_xlim(0, 1)
        table.axis("off")
        columns = ((.115, "Correct\nreuse", "correct_reuse"),
                   (.365, "Unsafe\nreuse", "unsafe_reuse"),
                   (.615, "Unneeded\nabstain", "unnecessary_abstention"),
                   (.875, "Cache\nlookups", "cache_lookup_calls"))
        for x, heading, key in columns:
            table.text(x, -.72, heading, ha="center", va="bottom", fontsize=9.3, fontweight="bold")
            for y, row in enumerate(summaries):
                color = "#C44628" if key == "unsafe_reuse" and row[key] else TEXT
                table.text(x, y, str(row[key]), ha="center", va="center", fontsize=10.5,
                           color=color, fontweight="bold" if color != TEXT else "normal")
        for y in (.5, 1.5, 2.5):
            table.axhline(y, color="#E6EAED", linewidth=.6)
        table.text(.50, 3.72, f"Outcome denominator: {denominator} queries", ha="center", va="top", fontsize=9)
        y = .855 if row_index == 0 else .467
        title = ("A  Main corpus · 60 queries / 30 procedures / 3 library families" if corpus == "main"
                 else "B  Stress corpus · 169 queries / 25 procedures / same 3 families")
        fig.text(.035, y, title, fontsize=11.5, fontweight="bold")
    fig.text(.035, .966, "Shared probe cache: acquisitions and reuse outcomes", fontsize=16, fontweight="bold", va="top")
    fig.text(.035, .911, "Post-result control · fixed query order · deterministic, state-free fixtures", fontsize=10.5, color="#465563")
    nearest, random = data["stress"]["nearest_1"], data["stress"]["random_4"]
    delta = nearest["new_probe_calls"] - random["new_probe_calls"]
    coverage = nearest["correct_reuse"] - random["correct_reuse"]
    fig.text(.035, .102,
        "Acquisition bars exclude cache lookups (shown at right), raw-grid materialization and storage work; no latency claim.\n"
        "Each corpus/strategy/library starts empty. Full-nearest is the relevant ordering control; full strategies pre-read all six cache entries.\n"
        f"Stress nearest uses {delta} more acquisition than random, with {nearest['unsafe_reuse']} unsafe reuse and {coverage} more correct reuses.\n"
        "Unsafe reuse includes wrong outputs or execution failures. This replay performs no new library/model calls and is not a safety proof.",
        fontsize=8.8, color="#465563", va="top", linespacing=1.65)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=HERE / "probe-cache-figures")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    paths, verification, freeze, results, data = verified_data()
    hashes = {str(path.relative_to(ROOT)): sha(path) for path in paths.values()}
    targets = [args.output / ("probe-cache-control." + suffix) for suffix in ("png", "svg", "pdf")]
    manifest_path = args.output / "manifest.json"
    require(args.overwrite or not any(p.exists() for p in targets + [manifest_path]),
            "Output exists; use --overwrite explicitly")
    fig = make_figure(data)
    args.output.mkdir(parents=True, exist_ok=True)
    for target in targets:
        metadata = {"Date": None} if target.suffix == ".svg" else {"CreationDate": None, "ModDate": None} if target.suffix == ".pdf" else None
        fig.savefig(target, dpi=190, metadata=metadata)
        if target.suffix == ".svg":
            target.write_text("\n".join(line.rstrip() for line in target.read_text().splitlines()) + "\n")
    plt.close(fig)
    require(all(sha(ROOT / relative) == expected for relative, expected in hashes.items()), "Verified inputs changed during plotting")
    manifest = {
        "schema": "native-memory-probe-cache-figures-v1",
        "generator": {"path": "revalidation-study/plot_probe_cache.py", "sha256": sha(Path(__file__)),
                      "python": platform.python_version(), "matplotlib": matplotlib.__version__, "backend": "Agg"},
        "inputs_sha256": hashes, "frozen_inputs_sha256": freeze["inputs_sha256"],
        "outputs_sha256": {path.name: sha(path) for path in targets},
        "verification_checks": verification["checks"], "strategy_order": list(STRATEGIES), "data": data,
        "query_order_sha256": freeze["query_order_sha256"], "cost_scope": results["cost_scope"],
        "limits": ["Separately labeled post-result control; fixed query order, no policy retuning.",
                   "Bars count new acquisitions only; cache lookups and consumed observations are distinct and retained in data.",
                   "Full strategies pre-read all six cache entries and may reject from a cached failed bank probe; selective cannot inspect unselected failures.",
                   "No new library or model execution, no latency measurement or unique storage-format advantage.",
                   "Deterministic, state-free fixture cache; not a generic guarantee for stateful, random or time-sensitive tools.",
                   "Correct reuse and unsafe reuse remain separate; abstention is not task completion."],
    }
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps({"exports": len(targets), "verified_checks": verification["checks"],
                      "manifest": str(manifest_path.relative_to(ROOT))}))


if __name__ == "__main__":
    main()
