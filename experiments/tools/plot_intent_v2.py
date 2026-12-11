"""Draw MovieLens item-prototype geometry and named-genre enrichment for E9."""

import argparse
from collections import defaultdict
import csv
from math import isclose, isfinite
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.ticker import PercentFormatter
import numpy as np
import torch
from torch.nn import functional as F

from figure_export import configure, save
from full_rank import ROOT, load_run


RESULTS = ROOT / "results/v2"
DATASET = "ML_1MTOPK"
FIGURE_SIZE = (165 / 25.4, 105 / 25.4)
MODEL_STYLES = {"DCCF": ("DCCF-v2", "#68717D", "--"), "TIDCCF": ("TIDCCF-v2", "#006B96", "-")}
M1_STYLE = ("M1 only (E4)", "#A6492A", ":")


@torch.no_grad()
def prototype_pairs(log, expected_model):
    if not log.stem.endswith(f"-{DATASET}-s0"):
        raise ValueError(f"Expected the formal MovieLens seed 0 log: {log}")
    model, name, corpus = load_run(log, torch.device("cpu"), dev_only=True)
    if name != expected_model or corpus.dataset != DATASET:
        raise ValueError(f"Unexpected dataset or model in {log}")
    proto = F.normalize(model.item_intent.T.double(), dim=1)
    pairs = torch.triu_indices(len(proto), len(proto), offset=1)
    if pairs.numel() == 0:
        raise ValueError(f"No distinct item prototypes in {log}")
    values = (proto @ proto.T)[pairs[0], pairs[1]].numpy()
    return [{"stage": log.parent.name, "run": log.stem, "model": name,
             "prototype_1": int(a), "prototype_2": int(b), "cosine": float(value)}
            for a, b, value in zip(*pairs.tolist(), values, strict=True)]


def genre_matrix(rows, stage, run):
    values, masses, prevalence = {}, {}, {}
    for row in rows:
        if (row["dataset"], row["stage"], row["run"], row["model"]) != (DATASET, stage, run, "TIDCCF"):
            continue
        intent, category = int(row["intent"]), row["category"]
        n, share = int(row["items_in_intent"]), float(row["global_prevalence"])
        hits, enrichment = int(row["items_with_category"]), float(row["enrichment"])
        if ((intent, category) in values or not 0 <= hits <= n or not n or not 0 < share <= 1 or
                masses.setdefault(intent, n) != n or prevalence.setdefault(category, share) != share or
                not isclose(enrichment, hits / n / share, rel_tol=1e-7)):
            raise ValueError(f"Inconsistent MovieLens genre reference for intent {intent} and {category}")
        values[intent, category] = enrichment
    if not values or len(values) != len(masses) * len(prevalence):
        raise ValueError(f"Expected a complete genre enrichment table for {stage}/{run}")
    intents = sorted(masses, key=lambda key: (-masses[key], key))[:8]
    genres = sorted(prevalence, key=lambda key: (-prevalence[key], key))[:7]
    matrix = np.array([[values[intent, genre] for genre in genres] for intent in intents])
    return matrix, genres, [f"{intent}  (n={masses[intent]})" for intent in intents], sum(masses[i] for i in intents), sum(masses.values())


def plot(geometry, enrichment, output):
    values = defaultdict(dict)
    sources = defaultdict(set)
    styles = {**MODEL_STYLES, "M1": M1_STYLE}
    for row in geometry:
        model = row["model"]
        key = int(row["prototype_1"]), int(row["prototype_2"])
        value = float(row["cosine"])
        if model not in styles or key in values[model] or key[0] >= key[1] or not isfinite(value) or abs(value) > 1.0000001:
            raise ValueError(f"Invalid item-prototype cosine pair for {model}: {key}")
        values[model][key] = value
        sources[model].add((row["stage"], row["run"]))
    if not MODEL_STYLES.keys() <= values.keys() or any(len(entries) != 1 for entries in sources.values()):
        raise ValueError("Expected one MovieLens checkpoint per model for the geometry panel")
    (stage, run), = sources["TIDCCF"]
    matrix, genres, intents, plotted, total = genre_matrix(enrichment, stage, run)

    configure("dccf-e9-intent-semantics")
    figure, (left, right) = plt.subplots(1, 2, figsize=FIGURE_SIZE, width_ratios=(0.94, 1.35))
    figure.subplots_adjust(left=0.13, right=0.966, bottom=0.32, top=0.89, wspace=0.58)
    for model, distribution_rows in values.items():
        name, color, style = styles[model]
        distribution = np.sort(list(distribution_rows.values()))
        percent = 100 * np.arange(1, len(distribution) + 1) / len(distribution)
        left.step(np.r_[-1, distribution, 1], np.r_[0, percent, 100], where="post", color=color,
                  linestyle=style, linewidth=1.4, label=name, zorder=3 if model == "DCCF" else 2)
    left.set_title("a   Item-prototype geometry", loc="left", fontsize=9, fontweight="bold", pad=8)
    left.set(xlabel="Pairwise cosine", ylabel="Cumulative prototype pairs", xlim=(-1, 1.03), ylim=(0, 104))
    left.set_xticks((-1, -0.5, 0, 0.5, 1))
    left.yaxis.set_major_formatter(PercentFormatter(xmax=100, decimals=0))
    left.tick_params(width=0.65, length=2.8)
    left.legend(loc="lower right", fontsize=7.3)
    left.grid(axis="y", color="#E1E5E8", linewidth=0.5)
    if all(min(values[model].values()) >= 0.999 for model in MODEL_STYLES):
        left.text(0.95, 0.91, "Final models overlap at 1.0", transform=left.transAxes,
                  ha="right", fontsize=7.2, color="#546474")

    palette = LinearSegmentedColormap.from_list("genre-enrichment", ("#A6492A", "#F7F8FA", "#006B96"))
    ceiling = max(2, float(matrix.max()))
    heat = right.imshow(matrix, aspect="auto", cmap=palette, norm=TwoSlopeNorm(vmin=0, vcenter=1, vmax=ceiling))
    for y, row in enumerate(matrix):
        for x, value in enumerate(row):
            dark = value < 0.42 or value > 1 + 0.58 * (ceiling - 1)
            right.text(x, y, f"{value:.1f}", ha="center", va="center", fontsize=6.2,
                       color="white" if dark else "#17212A")
    right.set_title("b   TIDCCF-v2 genre enrichment", loc="left", fontsize=9, fontweight="bold", pad=8)
    right.set_xticks(range(len(genres)), genres, rotation=40, ha="right", rotation_mode="anchor")
    right.set_yticks(range(len(intents)), intents)
    right.tick_params(length=0, labelsize=6.7)
    right.spines[:].set_visible(False)
    right.set_ylabel("Item intent (annotated movies)", labelpad=5)
    colorbar = figure.colorbar(heat, cax=figure.add_axes((0.635, 0.090, 0.32, 0.022)), orientation="horizontal")
    colorbar.set_label("Enrichment relative to annotated training movies", fontsize=7, labelpad=3)
    colorbar.ax.tick_params(labelsize=6.7, length=2)
    colorbar.outline.set_visible(False)
    figure.text(0.13, 0.11, f"MovieLens seed 0\n{plotted:,} of {total:,} annotated movies\nin the displayed intents",
                color="#546474", fontsize=7.2, va="center")
    save(figure, output)
    plt.close(figure)


def read_rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--logs", nargs=2, type=Path, metavar=("DCCF_LOG", "TIDCCF_LOG"))
    parser.add_argument("--m1-log", type=Path, help="Formal seed 0 intent-only ablation")
    parser.add_argument("--geometry", type=Path, default=RESULTS / "intent_prototype_pairs.csv")
    parser.add_argument("--enrichment", type=Path, default=RESULTS / "intent_category_enrichment.csv")
    parser.add_argument("--output", type=Path, default=RESULTS / "figures/intent_diagnostics")
    args = parser.parse_args()
    if args.m1_log and (not args.logs or not args.m1_log.parent.name.startswith("E4v2-intent-only-")):
        parser.error("Provide an E4-v2 intent-only log alongside the two main logs")
    if args.logs:
        torch.set_num_threads(2)
        geometry = [row for log, model in zip(args.logs, MODEL_STYLES, strict=True) for row in prototype_pairs(log, model)]
        if args.m1_log:
            geometry.extend({**row, "model": "M1"} for row in prototype_pairs(args.m1_log, "TIDCCF"))
        args.geometry.parent.mkdir(parents=True, exist_ok=True)
        with args.geometry.open("w", encoding="utf-8", newline="") as handle:
            table = csv.DictWriter(handle, fieldnames=geometry[0])
            table.writeheader()
            table.writerows(geometry)
    else:
        geometry = read_rows(args.geometry)
    plot(geometry, read_rows(args.enrichment), args.output)
