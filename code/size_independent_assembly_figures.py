"""Figures for "Size-independent assembly in finite-N systems", beyond the exact cases:

- structure_graph_invariants.pdf (Fig. 1; also written to structure_determines_distribution/ as Fig. 1 of the companion paper): aggregate structure, its graph,
  and the graph invariants E(G), tau(G), |Aut(G)| that enter Q_k. The tree is a seeded 2D branched polymer.
- exact_summary.pdf (Fig. 5): the three exact cases side by side, P_N versus N and the largest alpha with
  yield >= 1 - f.
- structures_3d.pdf (Fig. 6): P_N(n_N = 1) versus N for ladders, wheels, prisms, and unrooted trees in d = 3,
  three alphas each (light to dark shades of the class colour, nu = alpha), with the Appendix D large-N predictions
  as thin dark dashes.
- delta_schematic.pdf (Fig. 7): the delta axis with structure drawings, the finite-N threshold delta = 1, and
  the thermodynamic-limit threshold delta = 2.

Usage (from supplementary_code/): .venv/bin/python code/size_independent_assembly_figures.py"""
import numpy as np
from matplotlib.transforms import blended_transform_factory
from scipy.optimize import brentq

from paper_common import PAGE_WIDTH, n_shades, plt, prl, save
from structure_decides_fig2_delta_classes import draw_graph, graph_library   # Letter schematic drawings

N_MAX = 10_000
STRUCTS = {
    "ladders": dict(delta=0.0, alphas=[0.0005, 0.002, 0.01], title=r"ladders, $\delta=0$"),
    "wheels":  dict(delta=1.0, alphas=[0.02, 0.05, 0.10], title=r"wheels, $\delta=1$"),
    "prisms":  dict(delta=2.5, alphas=[0.05, 0.25, 0.45], title=r"prisms, $\delta=5/2$"),
    "trees":   dict(delta=2.5, alphas=[0.25, 0.5, 1.0], title=r"unrooted trees, $\delta=5/2$"),
}


# ------------------------------------------------------------------ 3d structures
def curve(name, a):
    N_all = np.arange(N_MAX + 1)
    if name == "ladders":
        Nv = N_all[2::2]
        P = prl.probN_recursion(prl.qt_ladders(a, N_MAX))[Nv]
        Na = Nv[Nv >= 10]
        return Nv, P, Na, prl.asym_ladders(a, Na)
    if name == "wheels":
        Nv = N_all[4:]
        P = prl.probN_recursion(prl.qt_wheels(a, N_MAX))[Nv]
        Na = Nv[Nv >= 10]
        return Nv, P, Na, prl.asym_wheels(a, Na)
    if name == "prisms":
        Nv = N_all[6::2]
        P = prl.probN_recursion(prl.qt_prisms(a, N_MAX))[Nv]
        return Nv, P, Nv, np.full(Nv.shape, prl.asym_prisms(a))
    Nv = N_all[1:]
    P = prl.probN_recursion(prl.qt_unrooted_tree(a, N_MAX))[Nv]
    return Nv, P, Nv, np.full(Nv.shape, prl.asym_unrooted_trees(a))


def spread(values, min_gap):
    """Nudge label positions apart so that neighbours are at least min_gap apart (keeps order)."""
    order = np.argsort(values)
    y = np.array(values, dtype=float)[order]
    for i in range(1, len(y)):
        y[i] = max(y[i], y[i - 1] + min_gap)
    out = np.empty_like(y)
    out[order] = y
    return out


def structures_3d():
    fig, axes = plt.subplots(2, 2, figsize=(PAGE_WIDTH, 3.7))
    fig.subplots_adjust(left=0.085, right=0.87, bottom=0.11, top=0.95, wspace=0.62, hspace=0.42)
    for ax, (name, s), lab in zip(axes.ravel(), STRUCTS.items(), "abcd"):
        shades = n_shades(s["delta"])
        ends = []
        for a, c in zip(s["alphas"], shades):
            Nv, P, Na, A = curve(name, a)
            ax.plot(Nv, P, color=c, lw=prl.EXACT_KW["lw"], alpha=0.85, solid_capstyle="butt")
            ax.plot(Na, A, **prl.THEORY_KW)
            ends.append(P[-1])
        trans = blended_transform_factory(ax.transAxes, ax.transData)
        for a, c, y in zip(s["alphas"], shades, spread(ends, 0.1)):
            ax.text(1.02, y, rf"$\alpha={a:g}$", transform=trans, ha="left", va="center", color=c, fontsize=8)
        ax.text(0.03, 0.04, s["title"], transform=ax.transAxes, ha="left", va="bottom")
        ax.set_xscale("log")
        ax.set_xlim(1, N_MAX)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        prl.decade_ticks(ax, "x", [0, 1, 2, 3, 4])
        ax.set_xlabel(r"$N$", labelpad=1)
        ax.set_ylabel(r"$P_N(n_N{=}1)$")
        prl.panel_label(fig, ax, lab, x_fig=0.0 if lab in "ac" else 0.505)
    save(fig, "size_independent_assembly/structures_3d.pdf")


# ------------------------------------------------------------------ delta schematic
def delta_schematic(finite_n=True, name="size_independent_assembly/delta_schematic.pdf", items=None):
    """finite_n=False drops the finite-N row and the band (for the companion paper, whose analysis is grand-canonical)."""
    W, H = PAGE_WIDTH, 1.55 if finite_n else 1.3
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0.0, 0.0, 1.0, 1.0])
    xlim, ylim = (-1.0, 3.25), ((-0.95, 1.85) if finite_n else (-0.95, 1.38))
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    in_x, in_y = W / (xlim[1] - xlim[0]), H / (ylim[1] - ylim[0])
    s = 0.24
    scale = (s, s * in_x / in_y)

    y_draw, y_lab, y_br = (1.42, 0.86, 0.64) if finite_n else (1.02, 0.52, 0.3)
    if finite_n:   # band 1 < delta <= 2, kept below the drawings so no drawing appears to lie inside it
        ax.fill_between([1, 2], ylim[0], y_br - 0.08, color="0.5", alpha=0.12, lw=0, zorder=0)
    ax.plot([-0.05, 3.0], [0, 0], color="k", lw=0.6)
    for t, lab in [(0, "$0$"), (1, "$1$"), (1.5, "$3/2$"), (2, "$2$"), (2.5, "$5/2$"), (3, "$3$")]:
        ax.plot([t, t], [0, -0.07], color="k", lw=0.6)
        ax.text(t, -0.11, lab, ha="center", va="top", fontsize=8)
    ax.text(3.08, 0, r"$\delta$", ha="left", va="center", fontsize=9)

    def range_arrow(x0, x1, y, text, dy):
        ax.annotate("", xy=(x0 + 0.03, y), xytext=(x1 - 0.03, y),
                    arrowprops=dict(arrowstyle="<->", lw=0.6, color="0.25", shrinkA=0, shrinkB=0, mutation_scale=6))
        ax.text(0.5 * (x0 + x1), y + dy, text, ha="center", va="bottom" if dy > 0 else "top", fontsize=8)

    y_top, y_bot = 0.33, -0.5
    if finite_n:
        ax.plot([1, 1], [y_top - 0.12, y_top + 0.12], color="0.15", lw=0.8)
        range_arrow(0.0, 1.0, y_top, r"$N$-dependent", 0.06)
        range_arrow(1.0, 3.0, y_top, r"$N$-independent", 0.06)
        ax.text(-0.1, y_top, r"finite $N$", ha="right", va="center", fontsize=8)
    ax.plot([2, 2], [y_bot - 0.12, y_bot + 0.12], color="0.15", lw=0.8, ls=(0, (2, 1.5)))
    range_arrow(0.0, 2.0, y_bot, r"no condensation", -0.06)
    range_arrow(2.0, 3.0, y_bot, r"condensation", -0.06)
    ax.text(-0.1, y_bot, r"thermodynamic limit", ha="right", va="center", fontsize=8)

    lib = graph_library()
    # a ring (cycle C_6) for the ring classes
    ring = ({i: (0.3 * np.cos(np.pi / 2 + 2 * np.pi * i / 6), 0.3 * np.sin(np.pi / 2 + 2 * np.pi * i / 6))
             for i in range(6)}, [(i, (i + 1) % 6) for i in range(6)])
    lib["ring"] = ring
    items = items or [
        ("chain", -0.17, 0.0, "chain", ()),
        ("ladder", 0.22, 0.0, "ladder", ()),
        ("ring", 0.82, 1.0, "ideal\nring", ()),
        ("wheel", 1.18, 1.0, "wheel", ()),
        ("rooted", 1.52, 1.5, "rooted\ntree", ("r",)),
        ("ring", 2.14, 2.5, r"ring ($d{=}3$)", ()),
        ("prism", 2.5, 2.5, "prism", ()),
        ("tree", 2.86, 2.5, "tree", ()),
    ]
    for key, x, delta, label, open_nodes in items:
        nodes, edges = lib[key]
        draw_graph(ax, nodes, edges, (x, y_draw), scale, prl.color_for(delta), open_nodes)
        ax.text(x, y_lab, label, ha="center", va="center", fontsize=7.5, color=prl.color_for(delta),
                linespacing=0.95)
    # one bracket per delta group, with a tick down to that group's exact delta
    for delta in sorted({it[2] for it in items}):
        xs = [it[1] for it in items if it[2] == delta]
        c = prl.color_for(delta)
        if len(xs) > 1:
            ax.plot([min(xs) - 0.1, max(xs) + 0.1], [y_br, y_br], color=c, lw=0.6)
        ax.plot([delta, delta], [y_br, y_br - 0.08], color=c, lw=0.6)
    save(fig, name)


# ------------------------------------------------------------------ exact summary
def exact_summary():
    alpha, f, N_max = 0.1, 0.1, 10_000
    classes = [("chains", 0.0, prl.probN_chain, r"chains, $\delta=0$"),
               ("rings", 1.0, prl.probN_ring, r"rings, $\delta=1$"),
               ("trees", 1.5, prl.probN_rooted_tree, r"rooted trees, $\delta=3/2$")]
    N_line = np.unique(np.round(np.logspace(np.log10(2), 4, 400)).astype(int))
    N_thr = np.unique(np.round(np.logspace(np.log10(2), 4, 60)).astype(int))
    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(PAGE_WIDTH, 2.3))
    fig.subplots_adjust(left=0.085, right=0.985, bottom=0.17, top=0.94, wspace=0.3)
    for _, d, probN, _ in classes:
        ax_a.plot(N_line, [probN(int(N), alpha) for N in N_line], color=prl.color_for(d), **prl.EXACT_KW)
    ax_a.axhline(np.exp(-alpha), **prl.THEORY_KW)
    ax_a.text(N_max, np.exp(-alpha) + 0.05, r"$e^{-\alpha}$", ha="right", va="bottom")
    ax_a.text(40, 0.45, classes[0][3], color=prl.color_for(0.0), ha="left", va="center")
    ax_a.text(1500, 0.58, classes[1][3], color=prl.color_for(1.0), ha="center", va="center")
    ax_a.text(150, 0.79, classes[2][3], color=prl.color_for(1.5), ha="center", va="center")
    ax_a.text(0.02, 0.03, rf"$\alpha={alpha:g}$", transform=ax_a.transAxes, ha="left", va="bottom")
    ax_a.set_xscale("log")
    ax_a.set_xlim(2, N_max)
    ax_a.set_ylim(0, 1.08)
    ax_a.set_yticks([0, 0.5, 1.0])
    prl.decade_ticks(ax_a, "x", [1, 2, 3, 4])
    ax_a.set_xlabel(r"$N$", labelpad=1)
    ax_a.set_ylabel(r"$P_N(n_N{=}1)$")
    asym = {"chains": 2 * f / (N_thr - 1), "rings": f / (np.log(N_thr) + np.euler_gamma),
            "trees": np.full(N_thr.shape, np.log(1 / (1 - f)))}
    for key, d, probN, _ in classes:
        a_star = [np.exp(brentq(lambda la: probN(int(N), np.exp(la)) - (1 - f), np.log(1e-9), np.log(50), xtol=1e-12))
                  for N in N_thr]
        ax_b.plot(N_thr, a_star, color=prl.color_for(d), **prl.EXACT_KW)
        ax_b.plot(N_thr, asym[key], **prl.THEORY_KW)
    ax_b.text(700, 4.5e-5, r"$\propto 1/N$", color=prl.color_for(0.0), ha="center", va="center")
    ax_b.text(1000, 3.6e-2, r"$\propto 1/\log N$", color=prl.color_for(1.0), ha="center", va="center")
    ax_b.text(1000, 3.6e-1, r"const", color=prl.color_for(1.5), ha="center", va="center")
    ax_b.text(0.02, 0.03, rf"$f={f:g}$", transform=ax_b.transAxes, ha="left", va="bottom")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(2, N_max)
    ax_b.set_ylim(1e-5, 1.5)
    prl.decade_ticks(ax_b, "x", [1, 2, 3, 4])
    prl.decade_ticks(ax_b, "y", [-4, -2, 0])
    ax_b.set_xlabel(r"$N$", labelpad=1)
    ax_b.set_ylabel(r"$\alpha_{\max}$")
    prl.panel_label(fig, ax_a, "a", x_fig=0.0)
    prl.panel_label(fig, ax_b, "b", x_fig=0.49)
    save(fig, "size_independent_assembly/exact_summary.pdf")


# ------------------------------------------------------------------ structure -> graph -> invariants
def branched_tree(seed, n_target=38, step=0.12, min_sep=0.085):
    """Seeded 2D branched polymer: nodes grow from random existing nodes at fixed bond length, rejecting moves
    that land too close to existing nodes. Returns positions (n, 2) and an edge list."""
    rng = np.random.default_rng(seed)
    pos, edges, heading = [np.zeros(2)], [], [rng.uniform(0, 2 * np.pi)]
    tries = 0
    while len(pos) < n_target and tries < 20000:
        tries += 1
        # extend mostly from recent tips, sometimes branch from anywhere
        i = len(pos) - 1 if rng.random() < 0.5 else int(rng.integers(len(pos)))
        ang = heading[i] + rng.normal(0, 0.45) + (rng.choice([-1, 1]) * 1.0 if rng.random() < 0.25 else 0.0)
        new = pos[i] + step * np.array([np.cos(ang), np.sin(ang)])
        if min(np.linalg.norm(new - p) for p in pos) < min_sep * 1.2:
            continue
        deg = sum(1 for e in edges if i in e)
        if deg >= 3:
            continue
        pos.append(new)
        heading.append(ang)
        edges.append((i, len(pos) - 1))
    P = np.array(pos)
    P -= P.mean(axis=0)
    P /= np.abs(P).max()
    return P, edges


def pick_seed(n_seeds=400):
    """Seed whose tree has the most branch points (degree 3) and a roughly square bounding box."""
    best, best_score = 0, -1
    for seed in range(n_seeds):
        P, edges = branched_tree(seed)
        deg = np.bincount(np.array(edges).ravel(), minlength=len(P))
        span = P.max(axis=0) - P.min(axis=0)
        aspect = span[0] / span[1]
        score = np.sum(deg == 3) - 4 * abs(np.log(aspect))
        if len(P) >= 36 and score > best_score:
            best, best_score = seed, score
    return best


def structure_schematic(seed=None):
    seed = pick_seed() if seed is None else seed
    W, H = PAGE_WIDTH, 1.9
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, W)
    ax.set_ylim(0, H)
    ax.axis("off")
    P, edges = branched_tree(seed)
    c = prl.color_for(2.5)
    r = 0.72                                   # half-size of each drawing, inches
    # molecular structure: overlapping monomer discs
    cx, cy = 0.95, 0.85
    bond = r * np.mean([np.linalg.norm(P[i] - P[j]) for i, j in edges])   # bond length in inches
    for (x, y) in P:
        ax.add_patch(plt.Circle((cx + r * x, cy + r * y), 0.56 * bond, fc=shade_of(c, 0.3), ec="white", lw=0.5, zorder=2))
    # graph representation
    gx = 3.0
    for i, j in edges:
        ax.plot([gx + r * P[i, 0], gx + r * P[j, 0]], [cy + r * P[i, 1], cy + r * P[j, 1]], color=prl.NEUTRAL,
                lw=0.6, zorder=2)
    ax.plot(gx + r * P[:, 0], cy + r * P[:, 1], "o", ms=2.4, color=c, mew=0, zorder=3)
    # invariants
    tx = 4.95                                   # symbols right-aligned here, descriptions to the right
    lines = [(r"$E(G)$", "edges"), (r"$\tau(G)$", "spanning trees"), (r"$|\mathrm{Aut}(G)|$", "automorphisms")]
    for k, (sym, txt) in enumerate(lines):
        ax.text(tx, 1.25 - 0.27 * k, sym, ha="right", va="center", fontsize=9)
        ax.text(tx + 0.08, 1.25 - 0.27 * k, txt, ha="left", va="center", fontsize=8)
    ax.text(5.1, 0.3, r"$\displaystyle Q_k \propto \sum_{G\in\mathcal{S}_k}\frac{e^{\beta|V_0|E(G)}}"
            r"{|\mathrm{Aut}(G)|\,\tau(G)^{d/2}}$", ha="center", va="center", fontsize=9)
    # headings and arrows
    for x, t in [(0.95, "structure"), (3.0, "graph"), (5.1, "graph invariants")]:
        ax.text(x, H - 0.08, t, ha="center", va="top", fontsize=9)
    for x0, x1 in [(1.8, 2.2), (3.78, 4.12)]:
        ax.annotate("", xy=(x1, cy), xytext=(x0, cy),
                    arrowprops=dict(arrowstyle="-|>", lw=0.7, color="0.35", mutation_scale=8))
    for paper in ("size_independent_assembly", "structure_determines_distribution"):
        save(fig, f"{paper}/structure_graph_invariants.pdf")
    print("  tree seed", seed)


def shade_of(color, t):
    from paper_common import shade
    return shade(color, t)


if __name__ == "__main__":
    structure_schematic()
    structures_3d()
    delta_schematic()
    exact_summary()
