"""Show matched-seed changes in NDCG@10 by test group, including missing groups."""

from pathlib import Path
import csv
from statistics import mean

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parents[2] / "results"
    with (folder / "activity_popularity_groups.csv").open(encoding="utf-8", newline="") as src:
        scores = {(r["dataset"], r["group"], r["model"], int(r["seed"])): float(r["NDCG@10"])
                  for r in csv.DictReader(src)}
    groups = ["all", "users_1_3", "users_4_9", "users_10_plus", "items_head", "items_tail"]
    labels = ["All", "User degree 1–3", "User degree 4–9", "User degree 10+", "Head items", "Tail items"]
    fig, axes = plt.subplots(1, 2, figsize=(8.5, 4.0), sharex=True, sharey=True)
    for axis, dataset, title in zip(axes, ["Grocery_and_Gourmet_Food", "ML_1MTOPK"],
                                    ["Grocery", "MovieLens 1M"]):
        axis.axvline(0, color="#a3a3a3", linewidth=1)
        for y, group in enumerate(groups):
            deltas = []
            for seed in (0, 1, 2):
                key = (dataset, group, "DCCF", seed)
                if key in scores:
                    deltas.append(scores[dataset, group, "TIDCCF", seed] - scores[key])
            if deltas:
                if len(deltas) != 3:
                    raise ValueError(f"Missing seeds for {dataset}, {group}")
                axis.plot([min(deltas), max(deltas)], [y, y], color="#89b4bc", linewidth=3)
                axis.plot(deltas, [y] * 3, "|", color="#17627c", markersize=9)
                axis.plot(mean(deltas), y, "o", color="#17495d", markersize=5)
            else:
                axis.text(0, y, "  no test rows", color="#646464", va="center", fontsize=9)
        axis.set_title(title, loc="left")
        axis.set_xticks([-0.012, -0.008, -0.004, 0, 0.004])
        axis.set_yticks(range(len(groups)), labels)
        axis.spines[["top", "right", "left"]].set_visible(False)
        axis.tick_params(axis="y", length=0)
        axis.grid(axis="x", alpha=0.15)
    axes[0].invert_yaxis()
    fig.suptitle("Test NDCG@10 by activity and popularity · TIDCCF minus DCCF")
    fig.supxlabel("Difference in sampled NDCG@10 (point = mean, ticks = three paired seeds)", fontsize=10)
    fig.tight_layout()
    fig.savefig(folder / "group_differences.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
