"""Plot the off-diagonal cosine distributions of the saved user and item prototypes."""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.nn import functional as F

from full_rank import load_run


@torch.no_grad()
def plot(logs, output):
    fig, axes = plt.subplots(2, 2, figsize=(8.8, 5.6), sharex=True, sharey=True)
    bins = np.linspace(-1, 1, 61)
    for log in logs:
        model, name, corpus = load_run(log, torch.device("cpu"))
        row = 0 if corpus.dataset == "Grocery_and_Gourmet_Food" else 1
        dataset = ("Grocery", "MovieLens 1M")[row]
        for col, centers in enumerate((model.user_intent, model.item_intent)):
            unit = F.normalize(centers.detach().double().T, dim=1)
            pairs = torch.triu_indices(len(unit), len(unit), offset=1)
            values = (unit @ unit.T)[pairs[0], pairs[1]].numpy()
            weights = np.full(len(values), 100 / len(values))
            axis = axes[row, col]
            axis.hist(values, bins=bins, weights=weights, histtype="step", linewidth=1.8,
                      label=name, color={"DCCF": "#17627c", "TIDCCF": "#c65b35"}[name])
            axis.set_title(f"{dataset} · {('user', 'item')[col]} prototypes", loc="left")
            axis.grid(axis="y", alpha=0.18)
            axis.spines[["top", "right"]].set_visible(False)
    for axis in axes[:, 0]:
        axis.set_ylabel("Prototype pairs (%)")
    for axis in axes[-1]:
        axis.set_xlabel("Cosine similarity")
    axes[0, 0].legend(frameon=False)
    fig.suptitle("Prototype similarity at the validation-selected checkpoint (seed 0)")
    fig.tight_layout()
    fig.savefig(output, dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs=4)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    plot(args.logs, args.output)
