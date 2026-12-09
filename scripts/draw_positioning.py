"""Draw the positioning figure of the introduction, in the style of the original Fig. 1.

Usage:  python scripts/draw_positioning.py [output_dir]
Writes ethau_positioning.{pdf,svg,png}. The canvas is 700 x 515 layout units and the PDF
is one column wide (3.5 in), so 1 unit = 0.36 pt and the smallest text (20 units) is 7.2 pt.
Every statement in the figure is stated, with citations, in Sections I and II of the paper.
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import FancyBboxPatch  # noqa: E402

W, H = 700, 515
WIDTH_IN = 3.5
PT = WIDTH_IN * 72 / W

plt.rcParams.update(
    {
        "font.family": "sans-serif",
        "font.sans-serif": ["Liberation Sans", "DejaVu Sans"],
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
    }
)

BLUE = ("#DDE1FB", "#7C85E6", "#1F2E8C")
ORANGE = ("#FDE7D2", "#EDB27C", "#9C4F0F")
GAP = ("#FDEDED", "#EE8A8A")
GREEN = ("#E9FAE6", "#5CCF5C", "#1E7B1E")
GREY = "#A6A6A6"

fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def text(x, y, s, size=20, weight="normal", color="black"):
    ax.text(
        x,
        y,
        s,
        fontsize=size * PT,
        fontweight=weight,
        color=color,
        ha="center",
        va="center",
        zorder=5,
    )


def box(cx, y, w, h, colors, lines, dashed=False, lw=1.6, size=20, bold_first=True):
    fill, edge = colors[0], colors[1]
    ax.add_patch(
        FancyBboxPatch(
            (cx - w / 2, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=10",
            fc=fill,
            ec=edge,
            lw=lw,
            ls=(0, (5, 3)) if dashed else "-",
            zorder=2,
        )
    )
    step = 23
    y0 = y + h / 2 - step * (len(lines) - 1) / 2
    for i, line in enumerate(lines):
        weight = "bold" if (bold_first and i == 0 and len(lines) > 1) else "normal"
        text(cx, y0 + i * step, line, size, weight)


def arrow(x, y0, y1, color=GREY, lw=2.0, scale=12):
    ax.annotate(
        "",
        xy=(x, y1),
        xytext=(x, y0),
        arrowprops=dict(
            arrowstyle="-|>", color=color, lw=lw, mutation_scale=scale, shrinkA=0, shrinkB=0
        ),
        zorder=3,
    )


L, R, CW, GW = 175, 525, 310, 320

text(L, 20, "Ethereum account classifiers", 22, "bold", BLUE[2])
text(R, 20, "Uncertainty & risk control", 22, "bold", ORANGE[2])

box(L, 40, CW, 58, BLUE, ["Static subgraph GNNs", "Ethident, FA-GNN, PEAE"])
box(R, 40, CW, 58, ORANGE, ["Predictive uncertainty", "MC dropout, deep ensembles"])
arrow(L, 98, 116)
arrow(R, 98, 116)
box(L, 116, CW, 58, BLUE, ["Temporal and hybrid models", "SAMamba, DBG4ETH"])
box(R, 116, CW, 58, ORANGE, ["Calibration, risk control", "temperature, Dirichlet, LTT"])
arrow(L, 174, 194)
arrow(R, 174, 194)
box(
    L,
    194,
    GW,
    58,
    GAP,
    ["Per-class binary tasks on", "random, leaky splits"],
    dashed=True,
    bold_first=False,
)
box(
    R,
    194,
    GW,
    58,
    GAP,
    ["Uncertainty split contested;", "guarantees assume no leakage"],
    dashed=True,
    bold_first=False,
)
arrow(L, 252, 278)
arrow(R, 252, 278)
box(
    W / 2,
    278,
    660,
    58,
    GAP,
    [
        "No validated uncertainty and no referral rule",
        "with an error guarantee for account labelling",
    ],
    dashed=True,
    bold_first=False,
)

arrow(W / 2, 338, 367, GREEN[2], 2.6, 15)
box(
    W / 2,
    368,
    660,
    82,
    GREEN,
    [
        "ETHAU",
        "stochastic GNN + tested uncertainty decomposition",
        "+ held-out calibration + risk-controlled triage",
    ],
    lw=3.0,
)

checks = [
    ("Leakage-controlled evaluation", 60, 474),
    ("Tested uncertainty", 400, 474),
    ("Calibrated probabilities", 60, 500),
    ("Error-rate guarantee", 400, 500),
]
for label, x, y in checks:
    ax.plot(
        [x, x + 5, x + 14],
        [y, y + 6, y - 8],
        color=GREEN[2],
        lw=2.2,
        solid_capstyle="round",
        solid_joinstyle="round",
        zorder=5,
    )
    ax.text(x + 22, y, label, fontsize=20 * PT, color=GREEN[2], ha="left", va="center")

out = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figures")
out.mkdir(parents=True, exist_ok=True)
for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 500})):
    fig.savefig(out / f"ethau_positioning.{ext}", facecolor="white", **kw)
print("wrote", *(out / f"ethau_positioning.{e}" for e in ("pdf", "svg", "png")))
