"""Draw the seed-0 test change after injecting false interactions into Grocery."""

from pathlib import Path
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    folder = Path(__file__).resolve().parents[2] / "results"
    with (folder / "noise_robustness.csv").open(encoding="utf-8", newline="") as source:
        rows = list(csv.DictReader(source))
    fig, axis = plt.subplots(figsize=(7, 4.1))
    for model, color, marker in (("LightGCN", "#545871", "o"), ("DCCF", "#17627c", "s"),
                                 ("TIDCCF", "#bf5637", "^")):
        points = {int(r["noise_percent"]): float(r["relative_drop_percent"])
                  for r in rows if r["model"] == model and r["seed"] == "0"}
        if set(points) != {10, 20, 30}:
            raise ValueError(f"Expected 10%, 20%, 30% completed for {model}")
        axis.plot([0, 10, 20, 30], [0, points[10], points[20], points[30]],
                  marker=marker, linewidth=1.8, label=model, color=color)
    axis.axhline(0, linewidth=0.8, color="#777777")
    axis.set(xticks=[0, 10, 20, 30], xlabel="Added false interactions (% of clean training rows)",
             ylabel="Relative decrease in test NDCG@10 (%)", title="Grocery · noise robustness (seed 0)")
    axis.grid(axis="y", alpha=0.2)
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    fig.savefig(folder / "noise_robustness.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
