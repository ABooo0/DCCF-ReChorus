"""Plot the completed, same-protocol DCCF validation curves for both datasets."""

import argparse
import csv
from io import StringIO
import json
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator


RESULTS = Path(__file__).resolve().parents[2] / "results/v2"
DATASETS = {"grocery": "Grocery", "movielens": "MovieLens 1M"}
STYLES = {
    "control": ("v1 hyperparameters", "#68717D", "--", "s"),
    "selected": ("DCCF-v2", "#006B96", "-", "o"),
}
FIGURE_SIZE = (165 / 25.4, 64 / 25.4)


def read_curves(folder, label):
    decision = json.loads((folder / f"base_candidate_{label}.json").read_text(encoding="utf-8"))
    with (folder / f"diagnose_{label}_base.csv").open(encoding="utf-8", newline="") as source:
        records = list(csv.DictReader(source))
    curves = {}
    for kind in STYLES:
        result = decision[kind]
        stem = Path(result["log"]).stem
        series = [row for row in records if row["run"] == stem]
        epochs = [int(row["epoch"]) for row in series]
        scores = [float(row["dev_NDCG@10"]) for row in series]
        checkpoint = int(result["best_epoch"])
        if epochs != list(range(1, len(epochs) + 1)) or not 1 <= checkpoint <= len(scores):
            raise ValueError(f"Incomplete validation trace for {stem}")
        if f"{scores[checkpoint - 1]:.4f}" != result["dev_sampled_NDCG@10"]:
            raise ValueError(f"Checkpoint score and validation trace disagree for {stem}")
        curves[kind] = epochs, scores, checkpoint
    if sum(len(epochs) for epochs, _, _ in curves.values()) != len(records):
        raise ValueError(f"Unexpected traces in the {label} diagnostic table")
    return curves


def plot(folder, output):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "svg.fonttype": "none",
        "svg.hashsalt": "dccf-phase1-convergence",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(1, 2, figsize=FIGURE_SIZE, sharey=True)
    fig.subplots_adjust(left=0.110, right=0.974, top=0.88, bottom=0.235, wspace=0.205)
    for axis, letter, (dataset, label) in zip(axes, "ab", DATASETS.items()):
        curves = read_curves(folder, dataset)
        for kind, (legend, color, line, marker) in STYLES.items():
            epochs, scores, picked = curves[kind]
            axis.plot(epochs, scores, color=color, linestyle=line, linewidth=1.3, label=legend)
            score = scores[picked - 1]
            axis.scatter(picked, score, marker=marker, s=22, color=color, linewidth=0.55,
                         edgecolors="white", zorder=4)
            offset, align = (-10, "top") if kind == "control" else (6, "bottom")
            axis.annotate(f"Epoch {picked}", (picked, score), xytext=(4, offset), textcoords="offset points",
                          color=color, fontsize=7, va=align)
        axis.set_title(f"{letter}   {label}", loc="left", fontweight="bold", fontsize=9, pad=7)
        axis.set_axisbelow(True)
        axis.grid(axis="y", color="#E1E5E8", linewidth=0.5)
        axis.xaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        axis.margins(x=0.04, y=0.14)
        axis.tick_params(width=0.65, length=2.8)
    axes[0].set_ylabel("Sampled validation NDCG@10", labelpad=5)
    fig.supxlabel("Training epoch", y=0.115, fontsize=8)
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.54, 0.022), handlelength=2.5)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=600)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None})
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    clean_svg = "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n"
    output.with_suffix(".svg").write_text(clean_svg, encoding="utf-8", newline="\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results-dir", type=Path, default=RESULTS)
    parser.add_argument("--output", type=Path, default=RESULTS / "figures/dccf_convergence")
    args = parser.parse_args()
    plot(args.results_dir, args.output)
