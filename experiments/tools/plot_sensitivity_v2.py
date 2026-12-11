"""Plot the two-dataset E5 sensitivity results from the audited validation table."""

import argparse
import csv
from io import StringIO
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter


RESULTS = Path(__file__).resolve().parents[2] / "results/v2"
FIGURE_SIZE = (165 / 25.4, 109 / 25.4)
DATASETS = (("Grocery_and_Gourmet_Food", "Grocery"), ("ML_1MTOPK", "MovieLens 1M"))
FACTORS = (("n_intents", "Prototypes K"), ("intent_temp", "Intent temperature"), ("time_window", "Recency window"))
PROTOCOLS = (("sampled", "Sampled validation", "#68717D", "--", "s"),
             ("full", "Full-catalogue validation", "#006B96", "-", "o"))


def series(table, dataset, factor):
    rows = sorted((row for row in table if row["dataset"] == dataset and row["factor"] == factor),
                  key=lambda row: float(row["value"]))
    values = [float(row["value"]) for row in rows]
    centers = {float(row["center"]) for row in rows}
    if len(values) < 2 or len(set(values)) != len(values) or len(centers) != 1:
        raise ValueError(f"Expected a complete, unique sensitivity trace for {dataset}/{factor}")
    center = centers.pop()
    if center not in values or any(float(rows[values.index(center)][f"{kind}_change_percent"]) != 0
                                   for kind, _, _, _, _ in PROTOCOLS):
        raise ValueError(f"Missing or inconsistent reference configuration for {dataset}/{factor}")
    return rows, values, center


def plot(source, output):
    with source.open(encoding="utf-8", newline="") as handle:
        table = list(csv.DictReader(handle))
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 7.5,
        "svg.fonttype": "none",
        "svg.hashsalt": "dccf-e5-sensitivity",
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.65,
        "legend.frameon": False,
    })
    fig, axes = plt.subplots(2, 3, figsize=FIGURE_SIZE, sharey=True)
    fig.subplots_adjust(left=0.165, right=0.969, bottom=0.155, top=0.895, wspace=0.29, hspace=0.47)
    for i, (dataset, name) in enumerate(DATASETS):
        for j, (factor, title) in enumerate(FACTORS):
            axis = axes[i, j]
            rows, values, center = series(table, dataset, factor)
            axis.axhline(0, color="#CFD6DD", linewidth=0.6)
            axis.axvline(center, color="#A9B3BB", linewidth=0.65, linestyle=":")
            for kind, label, color, linestyle, marker in PROTOCOLS:
                axis.plot(values, [float(row[f"{kind}_change_percent"]) for row in rows],
                          color=color, label=label, linestyle=linestyle, linewidth=1.1,
                          marker=marker, markersize=3, markeredgecolor="white", markeredgewidth=0.4)
            if i == 0:
                axis.set_title(title, fontsize=8.5, fontweight="bold", pad=10)
            if factor == "time_window":
                unit = "Days" if rows[0]["time_ref"] == "global" else "User recency ranks"
                axis.set_xlabel(unit, fontsize=7, labelpad=2)
            axis.set_xticks(values, [f"{value:g}" for value in values])
            axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
            axis.tick_params(width=0.65, length=2.5)
            if j == 0:
                axis.text(-0.36, 0.5, name, transform=axis.transAxes, ha="center", va="center",
                          rotation=90, fontsize=8.5, fontweight="bold")
    fig.supylabel("NDCG@10 relative to the reference", x=0.021, fontsize=8)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, ncol=2, loc="lower center", bbox_to_anchor=(0.55, 0.015))
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output.with_suffix(".png"), dpi=600)
    fig.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None})
    svg = StringIO()
    fig.savefig(svg, format="svg", metadata={"Date": None})
    svg_text = "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n"
    output.with_suffix(".svg").write_text(svg_text, encoding="utf-8", newline="\n")
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS / "sensitivity_summary.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "figures/sensitivity")
    args = parser.parse_args()
    plot(args.source, args.output)
