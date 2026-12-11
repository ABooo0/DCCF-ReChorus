"""Use consistent Word-ready and vector exports for the v2 result figures."""

from io import StringIO

import matplotlib as mpl


def configure(stem):
    mpl.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
        "font.size": 8,
        "svg.fonttype": "none",
        "svg.hashsalt": stem,
        "pdf.fonttype": 42,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.linewidth": 0.7,
        "legend.frameon": False,
    })


def save(figure, output):
    output.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output.with_suffix(".png"), dpi=600)
    figure.savefig(output.with_suffix(".pdf"), metadata={"CreationDate": None})
    svg = StringIO()
    figure.savefig(svg, format="svg", metadata={"Date": None})
    text = "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n"
    output.with_suffix(".svg").write_text(text, encoding="utf-8", newline="\n")
