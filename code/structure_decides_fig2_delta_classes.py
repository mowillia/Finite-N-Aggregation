"""Figure 2 of the PRL Letter: assembly probability across delta classes .

(a) Schematic delta axis with vector drawings of the structures in each class, the finite-N
    threshold delta = 1, and the thermodynamic-limit (condensation) threshold delta = 2.
(b) Pure power law Q_k = alpha' k^{-delta}, alpha' = 0.3, delta in {1/2, 1, 3/2, 5/2}, from the exact
    recursion; dashed: the large-N limits exp(-alpha' zeta(delta)) for delta = 3/2 and 5/2.
(c) Ladders, wheels, prisms, and unrooted trees in d = 3 (one alpha each, nu = alpha), from the exact
    recursion, for N >= 10; thin dark dashes are the large-N predictions of Appendix D of the long paper.

Usage (from supplementary_code/): .venv/bin/python code/structure_decides_fig2_delta_classes.py  -> output/structure_decides_copy_number/fig2_delta_classes.pdf
"""
import numpy as np
from matplotlib.transforms import blended_transform_factory
from scipy.special import zeta

from common import (COLUMN_WIDTH, EXACT_KW, NEUTRAL, THEORY_KW, asym_ladders, asym_prisms,
                    asym_unrooted_trees, asym_wheels, color_for, decade_ticks, panel_label, plt,
                    probN_recursion, qt_ladders, qt_power_law, qt_prisms, qt_unrooted_tree, qt_wheels,
                    save)

FIG_H = 3.4
ALPHA_P = 0.3
DELTAS = [0.5, 1.0, 1.5, 2.5]
N_MAX_B = 2000
N_MIN_C, N_MAX_C = 10, 10_000

# one alpha per structure (a single common alpha makes prisms and trees indistinguishable); nu = alpha
STRUCTURES = {
    "ladders": dict(alpha=0.002, delta=0.0, marker=None),
    "wheels":  dict(alpha=0.05,  delta=1.0, marker=None),
    "prisms":  dict(alpha=0.25,  delta=2.5, marker="s"),
    "trees":   dict(alpha=1.0,   delta=2.5, marker="o"),
}
DELTA_TEX = {0.5: r"$\delta=1/2$", 1.0: r"$1$", 1.5: r"$3/2$", 2.5: r"$5/2$"}


# ---------------------------------------------------------------- (a) schematic
def draw_graph(ax, nodes, edges, center, scale, color, open_nodes=()):
    """Draw a small graph in data coordinates: nodes in local units, scaled isotropically on paper."""
    cx, cy, sx, sy = center[0], center[1], scale[0], scale[1]
    xy = {n: (cx + p[0] * sx, cy + p[1] * sy) for n, p in nodes.items()}
    for u, v in edges:
        ax.plot([xy[u][0], xy[v][0]], [xy[u][1], xy[v][1]], color=NEUTRAL, lw=0.6, zorder=3,
                solid_capstyle="round")
    for n, (x, y) in xy.items():
        if n in open_nodes:
            ax.plot(x, y, "o", ms=3.4, mfc="white", mec=color, mew=0.8, zorder=4)
        else:
            ax.plot(x, y, "o", ms=2.6, color=color, mew=0, zorder=4)


def graph_library():
    """Node positions (local units, roughly unit size) and edge lists for the schematic structures."""
    g = {}
    # 6-node path (gentle zigzag)
    g["chain"] = ({i: (i * 0.2 - 0.5, 0.06 * (-1) ** i) for i in range(6)}, [(i, i + 1) for i in range(5)])
    # 2 x 4 ladder
    nodes = {}
    for j in range(4):
        nodes[(0, j)] = (j * 0.22 - 0.33, 0.12)
        nodes[(1, j)] = (j * 0.22 - 0.33, -0.12)
    edges = [((r, j), (r, j + 1)) for r in (0, 1) for j in range(3)] + [((0, j), (1, j)) for j in range(4)]
    g["ladder"] = (nodes, edges)
    # wheel W_7: hub + 6-cycle
    nodes = {"h": (0.0, 0.0)}
    nodes.update({i: (0.3 * np.cos(np.pi / 2 + 2 * np.pi * i / 6), 0.3 * np.sin(np.pi / 2 + 2 * np.pi * i / 6))
                  for i in range(6)})
    edges = [("h", i) for i in range(6)] + [(i, (i + 1) % 6) for i in range(6)]
    g["wheel"] = (nodes, edges)
    # rooted tree: root (open) on top
    nodes = {"r": (0.0, 0.3), "a": (-0.2, 0.08), "b": (0.2, 0.08), "c": (-0.32, -0.15), "d": (-0.08, -0.15),
             "e": (0.2, -0.15), "f": (0.05, -0.36)}
    edges = [("r", "a"), ("r", "b"), ("a", "c"), ("a", "d"), ("b", "e"), ("e", "f")]
    g["rooted"] = (nodes, edges)
    # prism Y_5: two concentric pentagons
    nodes = {}
    for i in range(5):
        t = np.pi / 2 + 2 * np.pi * i / 5
        nodes[("o", i)] = (0.32 * np.cos(t), 0.32 * np.sin(t))
        nodes[("i", i)] = (0.15 * np.cos(t), 0.15 * np.sin(t))
    edges = ([(("o", i), ("o", (i + 1) % 5)) for i in range(5)] + [(("i", i), ("i", (i + 1) % 5)) for i in range(5)]
             + [(("o", i), ("i", i)) for i in range(5)])
    g["prism"] = (nodes, edges)
    # unrooted tree (no special node)
    nodes = {0: (-0.3, 0.12), 1: (-0.1, 0.0), 2: (-0.3, -0.18), 3: (0.12, 0.08), 4: (0.3, 0.25), 5: (0.32, -0.08),
             6: (0.1, -0.25)}
    edges = [(0, 1), (2, 1), (1, 3), (3, 4), (3, 5), (1, 6)]
    g["tree"] = (nodes, edges)
    return g


def range_arrow(ax, x0, x1, y, text, text_dy, gap=0.035):
    """Double-headed arrow spanning [x0, x1] at height y, with a centred label offset by text_dy."""
    ax.annotate("", xy=(x0 + gap, y), xytext=(x1 - gap, y),
                arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.25", shrinkA=0, shrinkB=0,
                                mutation_scale=6))
    ax.text(0.5 * (x0 + x1), y + text_dy, text, ha="center", va="bottom" if text_dy > 0 else "top", fontsize=8)


def panel_a(fig, ax):
    xlim, ylim = (-1.16, 3.2), (-0.98, 1.84)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    # isotropic scale for the drawings: inches per data unit along x and y
    pos = ax.get_position()
    in_x = pos.width * COLUMN_WIDTH / (xlim[1] - xlim[0])
    in_y = pos.height * FIG_H / (ylim[1] - ylim[0])
    s = 0.36  # drawing size in x data units per local unit
    scale = (s, s * in_x / in_y)

    # band 1 < delta <= 2: N-independent at finite N, yet no condensation in the thermodynamic limit
    ax.axvspan(1, 2, color="0.5", alpha=0.12, lw=0, zorder=0)

    # delta axis, ticks, tick labels
    ax.plot([-0.05, 3.0], [0, 0], color="k", lw=0.6, zorder=2)
    ticks = [(0, "$0$"), (1, "$1$"), (1.5, "$3/2$"), (2, "$2$"), (2.5, "$5/2$"), (3, "$3$")]
    for t, lab in ticks:
        ax.plot([t, t], [0, -0.07], color="k", lw=0.6)
        ax.text(t, -0.11, lab, ha="center", va="top", fontsize=8)
    ax.text(3.08, 0, r"$\delta$", ha="left", va="center", fontsize=9)

    # finite N (above the axis): N-dependent for delta <= 1, N-independent for all delta > 1
    y_top = 0.34
    ax.plot([1, 1], [y_top - 0.13, y_top + 0.13], color="0.15", lw=0.8)
    range_arrow(ax, 0.0, 1.0, y_top, r"$N$-dependent", +0.07)
    range_arrow(ax, 1.0, 3.0, y_top, r"$N$-independent", +0.07)
    ax.text(-0.12, y_top, r"finite $N$", ha="right", va="center", fontsize=8)
    # thermodynamic limit (below the axis): condensation only for delta > 2
    y_bot = -0.52
    ax.plot([2, 2], [y_bot - 0.13, y_bot + 0.13], color="0.15", lw=0.8, ls=(0, (2, 1.5)))
    range_arrow(ax, 0.0, 2.0, y_bot, r"no condensation", -0.07)
    range_arrow(ax, 2.0, 3.0, y_bot, r"condensation", -0.07)
    ax.text(-0.12, y_bot, "thermodynamic\nlimit", ha="right", va="center", fontsize=8, linespacing=0.95)

    # structure drawings centred on their delta, labels beneath
    lib = graph_library()
    y_draw, y_lab = 1.42, 0.92
    items = [
        ("chain", -0.22, 0.0, "chain", ()),
        ("ladder", 0.24, 0.0, "ladder", ()),
        ("wheel", 1.0, 1.0, "wheel", ()),
        ("rooted", 1.5, 1.5, "rooted\ntree", ("r",)),
        ("prism", 2.3, 2.5, "prism", ()),
        ("tree", 2.75, 2.5, "tree", ()),
    ]
    for key, x, delta, label, open_nodes in items:
        nodes, edges = lib[key]
        draw_graph(ax, nodes, edges, (x, y_draw), scale, color_for(delta), open_nodes)
        ax.text(x, y_lab, label, ha="center", va="center", fontsize=7.5, color=color_for(delta),
                linespacing=0.95)
    panel_label(fig, ax, "a")


# ---------------------------------------------------------------- (b) power law
def panel_b(fig, ax):
    N = np.arange(2, N_MAX_B + 1)
    label_pos = {0.5: (300, 0.065), 1.0: (60, 0.185), 1.5: (60, 0.405), 2.5: (600, 0.75)}
    for delta in DELTAS:
        P = probN_recursion(qt_power_law(ALPHA_P, delta, N_MAX_B))
        c = color_for(delta)
        ax.plot(N, P[N], color=c, **EXACT_KW)
        if delta > 1:
            ax.axhline(np.exp(-ALPHA_P * zeta(delta)), **THEORY_KW)
        x, y = label_pos[delta]
        ax.text(x, y, DELTA_TEX[delta], color=c, ha="center", va="center", fontsize=8)
    ax.text(0.03, 0.98, rf"$\alpha'={ALPHA_P:g}$", transform=ax.transAxes, ha="left", va="top")
    ax.set_xscale("log")
    ax.set_xlim(2, N_MAX_B)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    decade_ticks(ax, "x", [1, 2, 3])
    ax.set_xlabel(r"$N$", labelpad=1)
    ax.set_ylabel(r"$P_N(n_N{=}1)$")
    panel_label(fig, ax, "b")


# ---------------------------------------------------------------- (c) d = 3 structures
def structure_curves():
    """Exact P_N and large-N prediction for each structure (N >= N_MIN_C)."""
    out = {}
    N_all = np.arange(N_MAX_C + 1)
    for name, p in STRUCTURES.items():
        a = p["alpha"]
        if name == "ladders":
            Nv = N_all[N_MIN_C::2]
            P = probN_recursion(qt_ladders(a, N_MAX_C))[Nv]
            asym = asym_ladders(a, Nv)
        elif name == "wheels":
            Nv = N_all[N_MIN_C:]
            P = probN_recursion(qt_wheels(a, N_MAX_C))[Nv]
            asym = asym_wheels(a, Nv)
        elif name == "prisms":
            Nv = N_all[N_MIN_C::2]
            P = probN_recursion(qt_prisms(a, N_MAX_C))[Nv]
            asym = np.full(Nv.shape, asym_prisms(a))
        else:
            Nv = N_all[N_MIN_C:]
            P = probN_recursion(qt_unrooted_tree(a, N_MAX_C))[Nv]
            asym = np.full(Nv.shape, asym_unrooted_trees(a))
        out[name] = (Nv, P, asym)
    return out


def panel_c(fig, ax):
    curves = structure_curves()
    trans = blended_transform_factory(ax.transAxes, ax.transData)
    # right-end labels: y positions (data) chosen from the end values, nudged apart
    label_y = {"ladders": 0.06, "wheels": 0.36, "trees": 0.585, "prisms": 0.83}
    for name, (Nv, P, asym) in curves.items():
        p = STRUCTURES[name]
        c = color_for(p["delta"])
        ax.plot(Nv, P, color=c, **EXACT_KW)
        ax.plot(Nv, asym, **THEORY_KW)
        if p["marker"]:
            Nm = np.unique(np.round(np.logspace(1.15, 3.85, 6)).astype(int))
            Nm = Nm + (Nm % 2 if name == "prisms" else 0)
            Pm = np.interp(Nm, Nv, P)
            ax.plot(Nm, Pm, p["marker"], ms=3.2, mfc="white", mec=c, mew=0.8, zorder=6)
        ax.text(1.03, label_y[name], rf"{name}" "\n" rf"$\alpha={p['alpha']:g}$", transform=trans,
                ha="left", va="center", fontsize=7.5, color=c, linespacing=1.0)
    ax.text(0.03, 0.03, r"$d=3$", transform=ax.transAxes, ha="left", va="bottom")
    ax.set_xscale("log")
    ax.set_xlim(N_MIN_C, N_MAX_C)
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    decade_ticks(ax, "x", [1, 2, 3, 4])
    ax.tick_params(axis="y", labelleft=False)   # same y scale as (b)
    ax.set_xlabel(r"$N$", labelpad=1)
    panel_label(fig, ax, "c", x_fig=0.485)


def main():
    fig = plt.figure(figsize=(COLUMN_WIDTH, FIG_H))
    ax_a = fig.add_axes([0.0, 0.665, 1.0, 0.32])
    ax_b = fig.add_axes([0.15, 0.085, 0.31, 0.50])
    ax_c = fig.add_axes([0.565, 0.085, 0.28, 0.50])
    panel_a(fig, ax_a)
    panel_b(fig, ax_b)
    panel_c(fig, ax_c)
    print("wrote", save(fig, "fig2_delta_classes.pdf"))


if __name__ == "__main__":
    main()
