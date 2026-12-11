"""Plot E7 Grocery robustness of each model against its matched clean checkpoint."""

import argparse
import csv
from pathlib import Path
from statistics import mean, stdev

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter

from figure_export import configure, save


RESULTS = Path(__file__).resolve().parents[2] / "results/v2"
FIGURE_SIZE = (165 / 25.4, 86 / 25.4)
RATES = (10, 20, 30)
SERIES = {
    ("LightGCN", ""): ("LightGCN", "#616A74", "-", "o"),
    ("DCCF", ""): ("DCCF-v2", "#006B96", "-", "s"),
    ("TIDCCF", "aug"): ("TIDCCF-v2 aug", "#A65B2C", "-", "^"),
    ("TIDCCF", "both"): ("TIDCCF-v2 both", "#A65B2C", "--", "D"),
}


def measurements(source):
    rows, references = {}, {}
    with source.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            model = row["model"], row["time_mode"]
            seed, rate = int(row["seed"]), int(row["noise_percent"])
            key = model, seed, rate
            clean, noisy = float(row["clean_NDCG@10"]), float(row["noisy_NDCG@10"])
            reference = clean, row["clean_stage"]
            if (key in rows or model not in SERIES or rate not in RATES or not 0 < clean <= 1 or
                    not 0 <= noisy <= 1 or references.setdefault((model, seed), reference) != reference):
                raise ValueError(f"Duplicate run or inconsistent clean and noisy result: {key}")
            drop = 100 * (clean - noisy) / clean
            if f"{drop:.3f}" != row["relative_drop_percent"]:
                raise ValueError(f"Reported robustness drop differs from its source scores: {key}")
            rows[key] = drop
    seeds = sorted({seed for _, seed, _ in rows})
    expected = {(model, seed, rate) for model in SERIES for seed in seeds for rate in RATES}
    if len(seeds) not in (1, 3) or rows.keys() != expected:
        raise ValueError("E7 must cover every model and noise level for the same one or three seeds")
    return rows, seeds


def plot(source, output):
    rows, seeds = measurements(source)
    configure("dccf-e7-noise")
    figure, axis = plt.subplots(figsize=FIGURE_SIZE)
    figure.subplots_adjust(left=0.14, right=0.965, bottom=0.37, top=0.855)
    axis.set_title("Grocery noise robustness", loc="left", fontsize=10, fontweight="bold", pad=8)
    axis.axhline(0, color="#C9D1D7", linewidth=0.8)
    axis.grid(axis="y", color="#E1E5E8", linewidth=0.5)
    axis.set_axisbelow(True)
    for model, (label, color, linestyle, marker) in SERIES.items():
        repeats = [[rows[model, seed, rate] for seed in seeds] for rate in RATES]
        average = [0, *(mean(point) for point in repeats)]
        spread = [0, *(stdev(point) for point in repeats)] if len(seeds) > 1 else None
        axis.errorbar((0, *RATES), average, yerr=spread, label=label, color=color, linestyle=linestyle,
                      marker=marker, markersize=4, linewidth=1.3, capsize=2, elinewidth=0.8)
    axis.set_xticks((0, *RATES))
    axis.xaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    axis.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=1))
    axis.set_xlabel("Noise added to the training interactions", labelpad=4)
    axis.set_ylabel("Relative drop in test NDCG@10", labelpad=4)
    axis.tick_params(width=0.65, length=2.8)
    axis.set_xlim(-1, 31)
    handles, labels = axis.get_legend_handles_labels()
    figure.legend(handles, labels, loc="lower center", ncol=2, bbox_to_anchor=(0.555, 0.094))
    qualifier = "Points show the mean and bars show sample SD across three matched seeds"
    if len(seeds) == 1:
        qualifier = f"Seed {seeds[0]} with matched clean configuration"
    figure.text(0.555, 0.053, qualifier, ha="center", va="center", fontsize=7, color="#546474")
    save(figure, output)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS / "noise_robustness.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "figures/noise_robustness")
    args = parser.parse_args()
    plot(args.source, args.output)
