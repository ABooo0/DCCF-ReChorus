"""Plot the fixed-budget Grocery validation sweeps for intent count and time window."""

import argparse
import csv
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("intents", type=Path)
    parser.add_argument("windows", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.6), sharey=True)
    for axis, source, key, label, title, color in [
        (axes[0], args.intents, "n_intents", "Number of intent prototypes", "DCCF", "#17627c"),
        (axes[1], args.windows, "time_window", "Time-decay window (rank)", "TIDCCF", "#bf5637")
    ]:
        with source.open(encoding="utf-8", newline="") as src:
            rows = sorted(csv.DictReader(src), key=lambda r: float(r[key]))
        values = [float(r[key]) for r in rows]
        if len(values) != len(set(values)):
            raise ValueError(f"Expected one run per {key}")
        positions = range(len(rows))
        axis.plot(positions, [float(r["dev_NDCG@10"]) for r in rows], color=color, marker="o")
        axis.set_xticks(positions, ["∞" if x == float("inf") else f"{x:g}" for x in values])
        axis.set_xlabel(label)
        axis.set_title(title, loc="left")
        axis.grid(axis="y", alpha=.2)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylabel("Best validation NDCG@10")
    fig.suptitle("Grocery · sensitivity at a fixed eight-epoch budget (seed 0)")
    fig.tight_layout()
    fig.savefig(args.output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
