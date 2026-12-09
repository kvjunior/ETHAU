"""Draw the ETHAU architecture figure (Fig. 1) in the style of the original diagram.

Usage:  python scripts/draw_architecture.py [output_dir]
Writes ethau_architecture.{pdf,svg,png}. Coordinates are in layout units on a
1450 x 1360 canvas (y grows downwards); the PDF is 7.16 in wide (IEEE two-column
text width), so 1 unit = 0.3555 pt and the smallest text (20 units) is 7.1 pt.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle  # noqa: E402

W, H = 1450, 1360
WIDTH_IN = 7.16
PT = WIDTH_IN * 72 / W  # points per layout unit

plt.rcParams.update(
    {
        "font.family": "STIXGeneral",
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "path",
    }
)

# draw.io palette, as in the original figure
GREEN = ("#D5E8D4", "#82B366")
YELLOW = ("#FFF2CC", "#D6B656")
RED = ("#F8CECC", "#B85450")
GREY = ("#F5F5F5", "#666666")
WHITE = ("#FFFFFF", "#333333")
ARROW = "#2C3E50"
ROUTE = "#C00000"
HEAD = "#808080"
MARK = "#D55E00"
ROLES = {  # Okabe-Ito, distinguishable in greyscale by label
    "train": ("#0072B2", "white"),
    "val": ("#56B4E9", "black"),
    "calib": ("#CC79A7", "white"),
    "thresh": ("#E69F00", "black"),
    "test": ("#7F7F7F", "white"),
}

fig = plt.figure(figsize=(WIDTH_IN, WIDTH_IN * H / W))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(H, 0)
ax.axis("off")


def shade(hex_color: str, f: float) -> str:
    r, g, b = (int(hex_color[i : i + 2], 16) for i in (1, 3, 5))
    return "#" + "".join(f"{int(c * f):02x}" for c in (r, g, b))


def text(x, y, s, size=21, weight="normal", color="black", ha="center", style="normal", z=10):
    ax.text(
        x,
        y,
        s,
        fontsize=size * PT,
        fontweight=weight,
        color=color,
        ha=ha,
        va="center",
        fontstyle=style,
        zorder=z,
    )


def box3d(x, y, w, h, colors, d=12, lw=1.4, z=3):
    fill, edge = colors
    ax.add_patch(
        Polygon(
            [(x, y), (x + d, y - d), (x + w + d, y - d), (x + w, y)],
            closed=True,
            fc=shade(fill, 0.97),
            ec=edge,
            lw=lw,
            zorder=z,
        )
    )
    ax.add_patch(
        Polygon(
            [(x + w, y), (x + w + d, y - d), (x + w + d, y + h - d), (x + w, y + h)],
            closed=True,
            fc=shade(fill, 0.88),
            ec=edge,
            lw=lw,
            zorder=z,
        )
    )
    ax.add_patch(Rectangle((x, y), w, h, fc=fill, ec=edge, lw=lw, zorder=z))


def tag(x, y, w, h, s, size=23, colors=GREY):
    ax.add_patch(
        FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0,rounding_size=8",
            fc=colors[0],
            ec=colors[1],
            lw=1.3,
            zorder=3,
        )
    )
    text(x + w / 2, y + h / 2, s, size)


def badge(x, y, role, size=20, w=None, label=None):
    fc, tc = ROLES[role]
    label = label or role
    w = w or (len(label) * 10.5 + 16)
    ax.add_patch(
        FancyBboxPatch(
            (x, y - 12), w, 24, boxstyle="round,pad=0,rounding_size=6", fc=fc, ec="none", zorder=12
        )
    )
    text(x + w / 2, y, label, size, "bold", tc, z=13)
    return x + w


def marker(x, y, letter, r=12, z=14):
    ax.add_patch(Circle((x, y), r, fc=MARK, ec="white", lw=1.2, zorder=z))
    text(x, y + 0.5, letter, 20, "bold", "white", z=z + 1)


def path(points, color=ARROW, lw=2.0, head=True, z=5):
    xs = [point[0] for point in points]
    ys = [point[1] for point in points]
    ax.plot(xs, ys, color=color, lw=lw, solid_capstyle="butt", zorder=z)
    if head:
        (x0, y0), (x1, y1) = points[-2], points[-1]
        ax.annotate(
            "",
            xy=(x1, y1),
            xytext=(x0 + (x1 - x0) * 0.6, y0 + (y1 - y0) * 0.6),
            arrowprops=dict(
                arrowstyle="-|>", color=color, lw=lw, mutation_scale=14, shrinkA=0, shrinkB=0
            ),
            zorder=z + 1,
        )


def heading(x, y, s):
    text(x, y, s, 31, color=HEAD)


# ---------------------------------------------------------------- A
heading(245, 30, "A. Account Subgraph & Roles")
ax.add_patch(
    FancyBboxPatch(
        (15, 55),
        460,
        645,
        boxstyle="round,pad=0,rounding_size=40",
        fc="#FAFAFA",
        ec="#BFBFBF",
        lw=1.5,
        zorder=1,
    )
)
text(245, 86, r"DBG4ETH account subgraph $G_v$", 24, "bold")

cx, cy, r1, r2 = 245, 222, 55, 108
for r in (r1, r2):
    ax.add_patch(Circle((cx, cy), r, fill=False, ec="#A6A6A6", lw=1.1, ls=(0, (4, 3)), zorder=2))
hop1 = [15, 90, 160, 232, 300]
hop1_xy = [(cx + r1 * math.cos(math.radians(a)), cy + r1 * math.sin(math.radians(a))) for a in hop1]
for i, a in enumerate(hop1):
    for da in (-17, 17):
        b = math.radians(a + da)
        q = (cx + r2 * math.cos(b), cy + r2 * math.sin(b))
        ax.plot([hop1_xy[i][0], q[0]], [hop1_xy[i][1], q[1]], color="#8C8C8C", lw=1.1, zorder=3)
        ax.add_patch(Circle(q, 8.5, fc="white", ec="#5D6D7E", lw=1.4, zorder=4))
for p in hop1_xy:
    ax.plot([cx, p[0]], [cy, p[1]], color="#4D4D4D", lw=1.5, zorder=3)
    ax.add_patch(Circle(p, 10, fc="#5D6D7E", ec="#2C3E50", lw=1.2, zorder=4))
ax.add_patch(Circle((cx, cy), 14, fc="#E74C3C", ec="#922B21", lw=1.4, zorder=5))
text(cx, cy, r"$v$", 21, color="white", z=6)

ax.add_patch(Circle((40, 352), 8, fc="#E74C3C", ec="#922B21", lw=1.2, zorder=4))
text(53, 352, r"target $v$", 20, ha="left")
ax.add_patch(Circle((148, 352), 8, fc="#5D6D7E", ec="#2C3E50", lw=1.2, zorder=4))
text(161, 352, "1-hop", 20, ha="left")
ax.add_patch(Circle((228, 352), 8, fc="white", ec="#5D6D7E", lw=1.4, zorder=4))
text(241, 352, "2-hop (zero features)", 20, ha="left")
text(245, 381, r"$\leq$20 neighbours per hop, ranked by avg. value", 20)
text(245, 410, r"$X_v\in\mathbb{R}^{n\times 15}$,    $E_v\in\mathbb{R}^{m\times 2}$", 23)

path([(245, 428), (245, 453)])
text(245, 472, "Preprocessing", 24, "bold")
text(245, 499, "symlog + standardise (train statistics)", 21)
text(245, 525, r"reverse edges + direction flag (edge dim 2 $\rightarrow$ 3)", 21)
text(245, 551, r"hop index $h_u\in\{0,1,2\}$", 21)

text(245, 590, "Disjoint account roles per fold", 21, "bold")
text(245, 613, "(grouped CV: 5 folds × 5 repetitions × 3 seeds)", 20)
x0, sw = 40, 410
segments = [("train", 0.5), ("val", 0.1), ("calib", 0.1), ("thresh", 0.1), ("test", 0.2)]
xs = x0
for role, frac in segments:
    w = sw * frac
    ax.add_patch(Rectangle((xs, 645), w, 24, fc=ROLES[role][0], ec="white", lw=1.5, zorder=3))
    ly = 634 if role in ("val", "thresh") else 683
    text(xs + w / 2, ly, role, 20, "bold", ROLES[role][0] if role != "val" else "#2E86C1")
    xs += w

# A -> B
path([(475, 470), (492, 470), (492, 98), (566, 98)], ROUTE, 2.6)

# ---------------------------------------------------------------- B
heading(963, 30, "B. Stochastic Graph Encoder")
ax.add_patch(
    FancyBboxPatch(
        (505, 54),
        918,
        648,
        boxstyle="round,pad=0,rounding_size=16",
        fill=False,
        ec="#7F7F7F",
        lw=1.5,
        ls=(0, (6, 4)),
        zorder=1,
    )
)
text(1300, 54, "× S = 30 stochastic passes", 22, "bold", MARK)
ax.texts[-1].set_bbox(dict(fc="white", ec="none", pad=1.5))

# left column: GATv2 encoder
box3d(570, 78, 360, 40, GREEN)
text(750, 98, "GATv2 Encoder", 27, "bold")
box3d(575, 142, 350, 58, WHITE)
text(750, 160, "Input embedding", 23, "bold")
text(750, 185, r"Linear 15 $\rightarrow$ 64 + hop embedding", 21)
marker(960, 171, "H")
path([(750, 200), (750, 228)])
marker(750, 214, "E")

box3d(545, 240, 410, 210, WHITE)
ax.add_patch(
    FancyBboxPatch(
        (900, 247), 46, 26, boxstyle="round,pad=0,rounding_size=5", fc=ARROW, ec="none", zorder=6
    )
)
text(923, 260, "×2", 21, "bold", "white", z=7)
text(740, 265, "GATv2 layer", 24, "bold")
text(750, 291, "4 heads × 16 (concat = 64), edge dim 3", 21)
head_w = [(3.4, 1.0, 1.8), (1.0, 3.2, 1.2), (2.0, 1.6, 0.8), (0.8, 1.3, 3.4)]
nbr = [
    ((22, 20), "#D7BDE2", "#8E44AD"),
    ((18, 68), "#ABEBC6", "#27AE60"),
    ((62, 76), "#F5B7B1", "#C0392B"),
]
for i, ws in enumerate(head_w):
    cx0, cy0 = 573 + i * 92, 307
    for off in (6, 3):
        ax.add_patch(
            FancyBboxPatch(
                (cx0 + off, cy0 - off),
                78,
                88,
                boxstyle="round,pad=0,rounding_size=7",
                fc="white",
                ec="#9E9E9E",
                lw=1.0,
                zorder=4,
            )
        )
    ax.add_patch(
        FancyBboxPatch(
            (cx0, cy0),
            78,
            88,
            boxstyle="round,pad=0,rounding_size=7",
            fc="white",
            ec="#555555",
            lw=1.1,
            zorder=5,
        )
    )
    tx, ty = cx0 + 54, cy0 + 40
    for ((dx, dy), fc, ec), wgt in zip(nbr, ws, strict=True):
        ax.plot([cx0 + dx, tx], [cy0 + dy, ty], color=ec, lw=wgt, zorder=6, solid_capstyle="round")
        ax.add_patch(Circle((cx0 + dx, cy0 + dy), 7.5, fc=fc, ec=ec, lw=1.1, zorder=7))
    ax.add_patch(Circle((tx, ty), 9, fc="#F8C471", ec="#B9770E", lw=1.1, zorder=7))
marker(985, 351, "A")
text(750, 424, "GELU, dropout, + residual, LayerNorm(64)", 21)
marker(985, 424, "H")

path([(750, 450), (750, 479)])
box3d(560, 490, 380, 58, WHITE)
text(750, 508, "Read-out", 23, "bold")
text(750, 533, r"$[h_v\,\|\,\mathrm{mean}_u\,h_u]$ (128) $\rightarrow$ 64, LN, GELU", 21)
marker(975, 519, "H")
path([(750, 548), (750, 574)])
tag(685, 575, 130, 42, r"$z_v\in\mathbb{R}^{64}$")
path([(815, 596), (1000, 596), (1000, 250), (1023, 250)])

# right column: Bayesian head
box3d(1030, 78, 360, 40, GREEN)
text(1210, 98, "Bayesian Head", 27, "bold")
ax.add_patch(Rectangle((1025, 138), 370, 222, fc="white", ec="#9E9E9E", lw=1.2, zorder=2))
ins = [165, 198, 231, 264, 322]
outs = [180, 222, 264, 306]
for yi in ins:
    for yo in outs:
        ax.plot([1095, 1300], [yi, yo], color="#333333", lw=0.8, alpha=0.75, zorder=3)
for yi in ins:
    ax.add_patch(Circle((1095, yi), 11, fc="#4472C4", ec="#2F4F8F", lw=1.0, zorder=4))
text(1095, 293, r"$\vdots$", 22)
for yo, lab in zip(outs, ["EX", "ICO", "MIN", "PH"], strict=True):
    ax.add_patch(Circle((1300, yo), 13, fc="#F4C542", ec="#B7950B", lw=1.0, zorder=4))
    text(1322, yo, lab, 20, ha="left")
text(1095, 347, r"$z_v$ (64)", 20)
text(1300, 347, "logits (4)", 20)
ax.add_patch(
    FancyBboxPatch(
        (1164, 222),
        66,
        42,
        boxstyle="round,pad=0,rounding_size=6",
        fc="white",
        ec="#7F7F7F",
        lw=1.1,
        zorder=6,
    )
)
gx = [1170 + i for i in range(55)]
ax.plot(
    gx, [258 - 28 * math.exp(-(((x - 1197) / 9.5) ** 2)) for x in gx], color=MARK, lw=1.6, zorder=7
)
ax.plot([1197, 1197], [230, 258], color="#7F7F7F", lw=0.8, ls=":", zorder=7)
marker(1395, 138, "W")
text(1210, 380, r"$w\sim\mathcal{N}(\mu,\ \mathrm{softplus}(\rho)^2)$, 64 $\rightarrow$ 4", 22)
text(1210, 409, r"prior: $\frac{1}{2}\mathcal{N}(0,1)+\frac{1}{2}\mathcal{N}(0,0.1^2)$", 21)
path([(1210, 424), (1210, 447)])
tag(1080, 448, 260, 44, r"softmax $\rightarrow p_v^{(s)}\in\Delta^3$", 22)

text(1210, 517, "Training (all sources on)", 21, "bold")
xe = badge(1030, 545, "train")
text(xe + 8, 545, r"class-weighted CE + KL / $N_{\mathrm{train}}$", 21, ha="left")
text(1030, 574, "early stopping on", 21, ha="left")
badge(1188, 574, "val")


# footer legend for randomness sources
def legend_item(x, y, letter, label):
    marker(x + 12, y, letter, r=11)
    t = ax.text(x + 30, y, label, fontsize=20 * PT, ha="left", va="center", zorder=10)
    return t


legend_item(528, 640, "H", "hidden dropout (0.2)")
legend_item(745, 640, "E", "DropEdge (0.1, one edge mask per pass)")
legend_item(1135, 640, "A", "attention dropout (0.1)")
legend_item(528, 672, "W", "Bayesian weight sampling")
text(
    790,
    672,
    "(each source can be switched on or off independently at inference)",
    20,
    ha="left",
    color="#404040",
)

# B -> C
path([(1340, 470), (1440, 470), (1440, 842), (1402, 842)], ROUTE, 2.6)

# ---------------------------------------------------------------- C
heading(1065, 760, "C. Uncertainty & Calibration")
ax.plot([690, 690], [785, 1350], color=ARROW, lw=2.2, zorder=1)

box3d(1075, 800, 310, 80, GREEN)
text(1230, 822, "Monte Carlo aggregation", 24, "bold")
text(1230, 856, r"$\bar{p}_v=\frac{1}{S}\,\Sigma_{s}\,p_v^{(s)}$", 22)

box3d(735, 800, 265, 95, GREY)
text(867, 822, "Post-hoc calibrator", 23, "bold")
text(867, 849, r"on $\log\bar{p}_v$: temperature (default)", 20)
text(867, 875, "or Dirichlet-CV, ensemble", 20)
badge(745, 789, "calib", w=100, label="fit: calib")
path([(1075, 842), (1003, 842)])
text(1039, 826, r"$\bar{p}_v$", 22)
path([(735, 852), (671, 852)], ROUTE, 2.6)
text(712, 836, r"$\tilde{p}_v$", 22)

ax.plot([1230, 1230], [880, 912], color=YELLOW[1], lw=2.2, zorder=2)
ax.plot([822, 1282], [912, 912], color=YELLOW[1], lw=2.2, zorder=2)
for xx in (822, 1052, 1282):
    path([(xx, 912), (xx, 932)], YELLOW[1], 2.2)
for x, cols, name, formula in [
    (715, GREEN, "Epistemic (MI)", r"$U_e=U_t-U_a$"),
    (945, YELLOW, "Aleatoric", r"$U_a=\frac{1}{S}\,\Sigma_s H(p_v^{(s)})$"),
    (1175, GREY, "Total", r"$U_t=H(\bar{p}_v)$"),
]:
    box3d(x, 945, 215, 65, cols)
    text(x + 107, 965, name, 22, "bold")
    text(x + 107, 992, formula, 21)

for i, s in enumerate(
    [
        r"$U_t, U_a, U_e$ use the $S$ uncalibrated passes;",
        r"the calibrator acts on $\bar{p}_v$ only and is fitted once.",
        r"Deterministic baselines: score $=1-\mathrm{max}_k\,\tilde{p}_{v,k}$.",
    ]
):
    text(1180, 1098 + 28 * i, s, 20, color="#4D4D4D", style="italic")

# ---------------------------------------------------------------- D
heading(345, 760, "D. Risk-Controlled Triage")

box3d(30, 798, 350, 145, YELLOW)
text(205, 820, "Learn-then-Test", 24, "bold")
text(205, 846, r"candidates $\Lambda$: 20 quantiles (calib)", 21)
text(205, 870, "exact binomial p-values", 21)
text(205, 894, "fixed-sequence testing", 21)
text(205, 925, r"$\mathbb{P}\,(R(\hat{\theta})\leq\alpha)\geq 1-\delta$", 23)
badge(40, 787, "thresh", w=112, label="fit: thresh")

box3d(410, 800, 246, 100, WHITE)
text(533, 821, "Bayes label", 23, "bold")
text(533, 849, r"$\hat{k}_v=\mathrm{argmin}_k$", 22)
text(533, 878, r"$\Sigma_y\,\tilde{p}_{v,y}\,C_{yk}$", 22)

c0x, c0y, cs = 500, 950, 32
letters = ["E", "I", "M", "P"]
for i in range(4):
    text(c0x + cs * i + cs / 2, c0y - 11, letters[i], 20)
    text(c0x - 8, c0y + cs * i + cs / 2, letters[i], 20, ha="right")
    for j in range(4):
        fc = "white" if i == j else ("#8FA4B8" if i == 3 else "#DCE3EA")
        ax.add_patch(
            Rectangle((c0x + cs * j, c0y + cs * i), cs, cs, fc=fc, ec="#5D6D7E", lw=1.0, zorder=3)
        )
text(452, 1014, r"$C$", 30)
path([(452, 994), (452, 902)])

# U_e from C into D
ax.plot([822, 822, 260], [1010, 1100, 1100], color=ROUTE, lw=2.6, zorder=4)
ax.add_patch(Circle((260, 1100), 5, fc=ROUTE, ec="none", zorder=6))
path([(260, 1100), (260, 946)], ROUTE, 2.6)
text(272, 1030, r"$U_e$ on thresh role", 20, ha="left")
path([(260, 1100), (260, 1129)], ROUTE, 2.6)

ax.plot([645, 645], [1094, 1106], color="white", lw=8, zorder=5)
path([(645, 900), (645, 1147)], z=6)
text(668, 1035, r"$\hat{k}_v$", 22)

ax.add_patch(
    Polygon(
        [(260, 1130), (400, 1188), (260, 1246), (120, 1188)],
        closed=True,
        fc="white",
        ec=ARROW,
        lw=1.6,
        zorder=3,
    )
)
text(260, 1188, r"$U_e(v)\leq\hat{\theta}$ ?", 23)
path([(62, 943), (62, 1188), (118, 1188)])
text(48, 1065, r"$\hat{\theta}$", 24)

path([(400, 1188), (438, 1188)])
text(419, 1168, "yes", 20)
box3d(440, 1160, 216, 56, GREEN)
text(548, 1188, r"Accept $\hat{k}_v$", 24, "bold")

path([(260, 1246), (260, 1282)])
text(250, 1263, "no", 20, ha="right")
box3d(100, 1285, 300, 62, RED)
text(250, 1305, "Defer to analyst", 23, "bold")
text(250, 1331, r"cost $r=0.2$, budget $\leq$ 30%", 20)

badge(445, 1316, "test")
text(508, 1316, "role: evaluation only", 20, ha="left")

out = Path(sys.argv[1] if len(sys.argv) > 1 else "paper/figures")
out.mkdir(parents=True, exist_ok=True)
for ext, kw in (("pdf", {}), ("svg", {}), ("png", {"dpi": 400})):
    fig.savefig(out / f"ethau_architecture.{ext}", facecolor="white", **kw)
print("wrote", *(out / f"ethau_architecture.{e}" for e in ("pdf", "svg", "png")))
