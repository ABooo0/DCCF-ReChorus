"""Draw the DCCF layer and the two candidate TIDCCF-v2 changes."""

import argparse
from io import StringIO
from pathlib import Path

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.path import Path as PlotPath


RESULTS = Path(__file__).resolve().parents[2] / "results/v2/figures"
FIGURE_SIZE = (165 / 25.4, 99 / 25.4)
INK = "#232C35"
GRAY = "#546474"
BLUE = "#006B96"
OCHRE = "#8D5D29"


def box(axis, x, y, width, height, *, edge=GRAY, fill="white", linewidth=0.7, radius=0.75):
    axis.add_patch(FancyBboxPatch((x, y), width, height, boxstyle=f"round,pad=0,rounding_size={radius}",
                                  linewidth=linewidth, edgecolor=edge, facecolor=fill))


def arrow(axis, points):
    path = PlotPath(points, (PlotPath.MOVETO, *([PlotPath.LINETO] * (len(points) - 1))))
    axis.add_patch(FancyArrowPatch(path=path, arrowstyle="-|>", mutation_scale=7, linewidth=0.65,
                                   color=GRAY, shrinkA=0, shrinkB=0))


def label(axis, x, y, value, *, align="left", color=INK, size=8, bold=False):
    axis.text(x, y, value, ha=align, va="center", color=color, fontsize=size,
              fontweight="bold" if bold else "normal")


def propagation(axis):
    label(axis, 2.5, 78, "a   DCCF layer and objectives", size=10, bold=True)
    box(axis, 19, 41.5, 42, 32, edge="#B5C1CB", fill="#F8FAFC", linewidth=0.65)
    input_y = 57.5
    box(axis, 2.5, 52.5, 11, 10)
    label(axis, 8, 58.8, r"$E^{(\ell)}$", align="center", size=10, bold=True)
    label(axis, 8, 55.0, "Node states", align="center", size=7)

    for y, name, source, augmented, message, edge in (
        (62, "G  Graph view", "Bipartite graph", "GAA", "Weights from G", GRAY),
        (45, "I  Intent view", "Prototype mixture", "IAA", "Weights from I", BLUE),
    ):
        box(axis, 21, y, 16, 9, edge=edge)
        label(axis, 29, y + 6, name, align="center", color=edge, bold=True)
        label(axis, 29, y + 2.7, source, align="center", size=7)
        box(axis, 42, y, 16.5, 9, edge=edge)
        label(axis, 50.25, y + 6, augmented, align="center", color=edge, bold=True)
        label(axis, 50.25, y + 2.7, message, align="center", size=7)
        arrow(axis, ((13.5, input_y), (16, input_y), (16, y + 4.5), (21, y + 4.5)))
        arrow(axis, ((37, y + 4.5), (42, y + 4.5)))

    box(axis, 19, 27.5, 42, 9)
    label(axis, 40, 32, r"$E^{(\ell+1)} = E^{(\ell)} + G + I + G_{\rm aug} + I_{\rm aug}$",
          align="center", size=9)
    arrow(axis, ((40, 41.5), (40, 36.5)))
    arrow(axis, ((8, 52.5), (8, 32), (19, 32)))
    arrow(axis, ((40, 27.5), (40, 23)))
    box(axis, 19, 14, 42, 9)
    label(axis, 40, 18.5, "Sum layer states, score by dot product", align="center", size=8)

    label(axis, 2.5, 7.5, "BPR", color=BLUE, bold=True)
    label(axis, 12.4, 7.5, "Pairwise preference scores", size=7.5)
    label(axis, 2.5, 3.7, "InfoNCE", color=BLUE, bold=True)
    label(axis, 12.4, 3.7, "G anchors the intent and the two augmented views", size=7.5)


def modules(axis):
    label(axis, 66, 78, "b   Candidate modules", size=10, bold=True)
    box(axis, 65.5, 47, 32, 26.5, edge=BLUE, fill="#F0F7FB")
    label(axis, 68, 69, "M1   Intent routing", color=BLUE, size=9, bold=True)
    label(axis, 68, 62.6, "Cosine logits with temperature", size=7.6)
    label(axis, 68, 58.4, "applied to the intent view I.", size=7.6)
    label(axis, 68, 53.4, "Uniformity acts on prototypes.", size=7.6)
    label(axis, 68, 49.3, "Balance acts on batch assignments.", size=7.6)

    box(axis, 65.5, 7.2, 32, 35.2, edge=OCHRE, fill="#FBF6EE")
    label(axis, 68, 38.5, "M2   Temporal edge prior", color=OCHRE, size=9, bold=True)
    label(axis, 68, 32.4, r"$\pi=\beta+(1-\beta)\,e^{-\mathrm{age}/L}$", size=9.0)
    label(axis, 68, 27.5, "Age by user rank or global days", size=7.6)
    for y, mode, affected in ((21.5, "base", "G"), (16.8, "aug", "GAA and IAA"), (12.1, "both", "G, GAA and IAA")):
        label(axis, 68, y, mode, color=OCHRE, size=7.6, bold=True)
        label(axis, 77.7, y, affected, size=7.6)


def plot(output):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "svg.fonttype": "none",
        "svg.hashsalt": "tidccf-architecture",
        "pdf.fonttype": 42,
    })
    figure = plt.figure(figsize=FIGURE_SIZE)
    axis = figure.add_axes((0.015, 0.04, 0.97, 0.925), xlim=(0, 100), ylim=(0, 82))
    axis.set_axis_off()
    propagation(axis)
    modules(axis)
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=600)
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None})
    svg = StringIO()
    figure.savefig(svg, format="svg", metadata={"Date": None})
    svg_text = "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n"
    output.with_suffix(".svg").write_text(svg_text, encoding="utf-8", newline="\n")
    plt.close(figure)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=RESULTS / "tidccf_architecture")
    args = parser.parse_args()
    plot(args.output)
