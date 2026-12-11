"""Plot the crossed E6 test-group gains under both evaluation protocols."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
import numpy as np

from figure_export import configure, save


RESULTS = Path(__file__).resolve().parents[2] / "results/v2"
FIGURE_SIZE = (165 / 25.4, 118 / 25.4)
DATASETS = (("Grocery_and_Gourmet_Food", "Grocery"), ("ML_1MTOPK", "MovieLens 1M"))
PROTOCOLS = (("sampled", "Sampled ranking"), ("full", "Full-catalogue ranking"))
ACTIVITY = (("users_1_3", "1–3"), ("users_4_9", "4–9"), ("users_10_plus", "10+"))
POPULARITY = (("items_head", "Head"), ("items_tail", "Tail"))


def load_crossed(source):
    groups = {f"{activity}_{popularity}" for activity, _ in ACTIVITY for popularity, _ in POPULARITY}
    scores, counts, seeds = {}, {}, set()
    with source.open(encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            group = row["group"]
            if group not in groups:
                continue
            key = row["dataset"], row["protocol"], group
            value, count = float(row["NDCG@10_mean_gain"]), int(row["rows_per_seed"])
            if key in scores or not -1 <= value <= 1 or count <= 0:
                raise ValueError(f"Invalid or duplicate E6 group result: {key}")
            scores[key], counts[key] = 100 * value, count
            seeds.add(row["seeds"])
    if len(seeds) != 1:
        raise ValueError("Expected one common set of matched seeds for the crossed groups")
    for dataset, _ in DATASETS:
        first = {group: n for (data, protocol, group), n in counts.items()
                 if data == dataset and protocol == "sampled"}
        second = {group: n for (data, protocol, group), n in counts.items()
                  if data == dataset and protocol == "full"}
        if not first or first != second:
            raise ValueError(f"Group sizes differ between ranking protocols for {dataset}")
    return scores, counts


def plot(source, output):
    scores, counts = load_crossed(source)
    configure("dccf-e6-group-gains")
    palette = LinearSegmentedColormap.from_list("group-gain", ("#A6492A", "#F7F8FA", "#006B96"))
    palette.set_bad("#E6E9EC")
    limit = max(0.01, max(abs(value) for value in scores.values()))
    scale = TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit)
    figure, axes = plt.subplots(2, 2, figsize=FIGURE_SIZE, sharex=True, sharey=True)
    figure.subplots_adjust(left=0.16, right=0.96, bottom=0.21, top=0.92, wspace=0.21, hspace=0.34)
    for i, (dataset, name) in enumerate(DATASETS):
        for j, (protocol, title) in enumerate(PROTOCOLS):
            axis = axes[i, j]
            keys = [[(dataset, protocol, f"{activity}_{popularity}") for popularity, _ in POPULARITY]
                    for activity, _ in ACTIVITY]
            matrix = np.array([[scores.get(key, np.nan) for key in row] for row in keys])
            image = axis.imshow(np.ma.masked_invalid(matrix), cmap=palette, norm=scale, aspect="auto")
            for y, row in enumerate(keys):
                for x, key in enumerate(row):
                    value = scores.get(key)
                    if value is None:
                        axis.text(x, y, "No rows", ha="center", va="center", color="#646B72", fontsize=7)
                    else:
                        ink = "white" if abs(value) > 0.58 * limit else "#17212A"
                        axis.text(x, y - 0.11, f"{value:+.2f}", ha="center", va="center", color=ink)
                        axis.text(x, y + 0.17, f"n={counts[key]:,}", ha="center", va="center", color=ink, fontsize=6.8)
            if i == 0:
                axis.set_title(title, fontsize=9, fontweight="bold", pad=6)
            axis.set_xticks(range(len(POPULARITY)), [name for _, name in POPULARITY])
            axis.set_yticks(range(len(ACTIVITY)), [name for _, name in ACTIVITY])
            axis.tick_params(length=0)
            axis.spines[["top", "bottom", "left", "right"]].set_visible(False)
            if j == 0:
                axis.set_ylabel(name, labelpad=13, fontweight="bold")
    colorbar = figure.colorbar(image, cax=figure.add_axes((0.29, 0.098, 0.50, 0.022)), orientation="horizontal")
    colorbar.set_label("Paired mean change in test NDCG@10 (percentage points)", labelpad=4)
    colorbar.outline.set_visible(False)
    colorbar.ax.tick_params(length=2)
    figure.supylabel("Training interactions per user", x=0.017, fontsize=8)
    save(figure, output)
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RESULTS / "activity_popularity_gains.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "figures/group_gains")
    args = parser.parse_args()
    plot(args.source, args.output)
