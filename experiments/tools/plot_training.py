"""Plot validation NDCG@10 trajectories for completed runs on the same dataset."""

import argparse
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def plot(logs, output):
    fig, ax = plt.subplots(figsize=(8.3, 4.8), layout="constrained")
    palettes = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00", "#332288"]
    protocols = set()
    for index, log in enumerate(logs):
        text = log.read_text(encoding="utf-8", errors="replace")
        if not text.strip() or " END: " not in text.rstrip().splitlines()[-1]:
            raise ValueError(f"Incomplete run: {log}")
        name = re.search(r"model_name='([^']+)'", text)[1]
        corpus = re.search(r"(?:Load|Save) corpus (?:from|to) [^\r\n]*[/\\]([^/\\\r\n]+)[/\\]BaseReader", text)[1]
        seed = re.search(r"^ random_seed\s*\|\s*(\d+)", text, re.MULTILINE)[1]
        protocols.add((corpus, seed))
        points = re.findall(r"Epoch\s+(\d+)\s+loss=.*?dev=\([^)]*NDCG@10:([\d.]+)", text)
        epochs = [int(number) for number, _ in points]
        scores = [float(value) for _, value in points]
        best = int(re.search(r"Best Iter\(dev\)=\s*(\d+)", text)[1])
        color = palettes[index % len(palettes)]
        ax.plot(epochs, scores, label=name, color=color, linewidth=1.9)
        ax.scatter(best, scores[epochs.index(best)], s=43, color=color, edgecolors="white", zorder=4)
    if len(protocols) != 1:
        raise ValueError("Choose runs on one dataset with the same seed")
    dataset, seed = protocols.pop()
    dataset = {"Grocery_and_Gourmet_Food": "Grocery", "ML_1MTOPK": "MovieLens 1M"}.get(dataset, dataset)
    ax.set_title(f"{dataset} validation ranking performance", loc="left", fontweight="bold", fontsize=15, pad=13)
    ax.set_xlabel(f"Training epoch  ·  seed {seed}  ·  dots mark selected checkpoints")
    ax.set_ylabel("Validation NDCG@10")
    ax.set_ylim(bottom=0)
    ax.legend(frameon=False, ncol=2)
    ax.grid(axis="y", color="#D7DCE1", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plot(args.logs, args.output)
