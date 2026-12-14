"""Figures for "Structure determines distribution through graph-theoretic invariants":

- graph_examples.pdf (Fig. 2): path P_5, cycle C_6, ladder L_5, prism Y_6, wheel W_7, and a tree, as vector
  drawings coloured by delta class.
- universal_nk.pdf (Fig. 3): <n_k> versus k for the eight structures, coloured by delta class, with direct class
  labels (phi^k / k^delta) and a marker key for the structures. The data are computed in this script from the
  exact recursion.
- delta_schematic.pdf (Fig. 4): the delta axis with the structure drawings and the grand-canonical
  condensation threshold delta = 2.

Fig. 1 of that paper (structure_graph_invariants.pdf) is drawn by size_independent_assembly_figures.py,
which writes it to both paper folders.

Usage (from supplementary_code/): .venv/bin/python code/structure_determines_distribution_figures.py"""
import math

import numpy as np
from mpmath import mp, mpf

from paper_common import PAGE_WIDTH, plt, prl, save
from structure_decides_fig2_delta_classes import draw_graph   # Letter schematic drawing helper
from size_independent_assembly_figures import delta_schematic

mp.dps = 30


# ------------------------------------------------------------------ graph examples
def polygon(n, r, phase=np.pi / 2):
    return [(r * np.cos(phase + 2 * np.pi * i / n), r * np.sin(phase + 2 * np.pi * i / n)) for i in range(n)]


def example_graphs():
    g = {}
    g["path"] = ({i: (-0.6 + 0.3 * i, 0.08 * (-1) ** i) for i in range(5)}, [(i, i + 1) for i in range(4)])
    pts = polygon(6, 0.42)
    g["cycle"] = ({i: p for i, p in enumerate(pts)}, [(i, (i + 1) % 6) for i in range(6)])
    nodes = {}
    for j in range(5):
        nodes[(0, j)] = (-0.6 + 0.3 * j, 0.16)
        nodes[(1, j)] = (-0.6 + 0.3 * j, -0.16)
    edges = [((r, j), (r, j + 1)) for r in (0, 1) for j in range(4)] + [((0, j), (1, j)) for j in range(5)]
    g["ladder"] = (nodes, edges)
    outer, inner = polygon(6, 0.45), polygon(6, 0.22)
    nodes = {("o", i): outer[i] for i in range(6)}
    nodes.update({("i", i): inner[i] for i in range(6)})
    edges = ([(("o", i), ("o", (i + 1) % 6)) for i in range(6)] + [(("i", i), ("i", (i + 1) % 6)) for i in range(6)]
             + [(("o", i), ("i", i)) for i in range(6)])
    g["prism"] = (nodes, edges)
    rim = polygon(6, 0.42)
    nodes = {"h": (0.0, 0.0)}
    nodes.update({i: rim[i] for i in range(6)})
    g["wheel"] = (nodes, [("h", i) for i in range(6)] + [(i, (i + 1) % 6) for i in range(6)])
    nodes = {0: (-0.5, 0.15), 1: (-0.25, 0.0), 2: (-0.5, -0.25), 3: (0.05, 0.12), 4: (0.3, 0.35), 5: (0.32, -0.02),
             6: (0.0, -0.3), 7: (0.55, -0.2)}
    g["tree"] = (nodes, [(0, 1), (2, 1), (1, 3), (3, 4), (3, 5), (1, 6), (5, 7)])
    return g


def graph_examples():
    W, H = 3.9, 2.45
    fig = plt.figure(figsize=(W, H))
    ax = fig.add_axes([0, 0, 1, 1])
    xlim, ylim = (0, 3), (0, 2)
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.axis("off")
    s = 0.5
    scale = (s, s * (W / 3) / (H / 2))
    g = example_graphs()
    items = [("path", 0.5, 1.5, r"path, $P_5$", 0.0), ("cycle", 1.5, 1.5, r"cycle, $C_6$", 2.5),
             ("ladder", 2.5, 1.5, r"ladder, $L_5$", 0.0), ("prism", 0.5, 0.5, r"prism, $Y_6$", 2.5),
             ("wheel", 1.5, 0.5, r"wheel, $W_7$", 1.0), ("tree", 2.5, 0.5, r"tree", 2.5)]
    delta_tex = {0.0: "0", 1.0: "1", 2.5: "5/2"}
    for key, x, y, label, delta in items:
        nodes, edges = g[key]
        c = prl.color_for(delta)
        draw_graph(ax, nodes, edges, (x, y), scale, c)
        ax.text(x, y + 0.33, label, ha="center", va="bottom", fontsize=9)
        ax.text(x, y - 0.33, rf"$\delta={delta_tex[delta]}$", ha="center", va="top", fontsize=8, color=c)
    save(fig, "structure_determines_distribution/graph_examples.pdf")


# ------------------------------------------------------------------ universal <n_k>
def universal_data():
    """<n_k> = xi^k Q_k for the eight structures, as in 2026_07_universal_qk_alt_framing.ipynb."""
    NMAX = 350
    count_rooted = [1, 1] + [n**(n - 1) / math.factorial(n) for n in range(2, NMAX + 3)]
    count_unrooted = [1, 1] + [n**(n - 2) / math.factorial(n) for n in range(2, NMAX + 3)]
    lam_plus, lam_minus = 2 + np.sqrt(3), 2 - np.sqrt(3)
    phi_plus, phi_minus = (1 + np.sqrt(5)) / 2, (1 - np.sqrt(5)) / 2
    gd = {
        "Paths": lambda k: (1 / 2, k - 1, 1),
        "Ladders": lambda k: ((1 / 2 * (1 / 4)**(k == 2)) if k in (1, 2) else 1 / 4, 3 * k - 2,
                              mpf(lam_plus**k + lam_minus**k) / (2 * np.sqrt(3))),
        "Cycles (d=3)": lambda k: (1 / (2 * k), k, k),
        "Cycles (d=1)": lambda k: (1 / (2 * k), k, k),
        "Prisms": lambda k: (1 / 48 if k == 4 else 1 / (4 * k), 3 * k, (lam_plus**k - lam_minus**k - 2) * k / 2),
        "Rooted Trees": lambda k: (count_rooted[k], k - 1, 1),
        "Unrooted Trees": lambda k: (count_unrooted[k], k - 1, 1),
        "Wheels": lambda k: (1 / (2 * (k - 1)), 2 * (k - 1),
                             mpf(phi_plus**(2 * (k - 1))) + mpf(phi_minus**(2 * (k - 1))) - 2),
    }
    alpha0, betaV0, lam0 = 60, 1.0, 0.01
    c, alpha_tree = 1 / np.sqrt(2 * np.pi), np.exp(1)
    cases = {
        "Paths": dict(alpha=alpha0, k_start=2, chi=lam0 * np.exp(betaV0), delta=0.0),
        "Cycles (d=1)": dict(alpha=4 * alpha0, k_start=3, d=1, chi=lam0 * np.exp(betaV0), delta=1.5),
        "Cycles (d=3)": dict(alpha=2 * alpha0, k_start=3, chi=lam0 * np.exp(betaV0), delta=2.5),
        "Wheels": dict(alpha=alpha0 * np.exp(2 * betaV0), k_start=4, chi=lam0 * np.exp(2 * betaV0) / phi_plus**3, delta=1.0),
        "Ladders": dict(alpha=2 * alpha0 * np.exp(betaV0) / (2 * np.sqrt(3))**1.5, k_start=2,
                        chi=lam0 * np.exp(3 * betaV0) / lam_plus**1.5, delta=0.0),
        "Prisms": dict(alpha=np.sqrt(2) * alpha0, k_start=3, chi=lam0 * np.exp(3 * betaV0) / lam_plus**1.5, delta=2.5),
        "Unrooted Trees": dict(alpha=alpha0 * np.exp(betaV0) / c, lam=lam0 / alpha_tree, chi=lam0 * np.exp(betaV0), delta=2.5),
        "Rooted Trees": dict(alpha=2 * alpha0 * np.exp(betaV0) / c, lam=lam0 / alpha_tree, chi=lam0 * np.exp(betaV0), delta=1.5),
    }
    phi_class = {0.0: 0.97, 1.0: 0.94, 1.5: 0.91, 2.5: 0.88}
    N_mon = 200
    out = {}
    for name, p in cases.items():
        g, lam_local, d_local = gd[name], p.get("lam", 0.01), p.get("d", 3)
        xi = mpf(phi_class[p["delta"]]) / mpf(p["chi"])

        def Qk(k):
            gs, ec, tau = g(k)
            return p["alpha"] * mpf(lam_local)**k * mpf(gs) * mp.exp(betaV0 * ec) / mpf(tau)**(d_local / 2)

        ks = np.arange(p.get("k_start", 0), N_mon + 1)
        nk = np.array([float(xi**int(k) * Qk(int(k))) if k > 0 else np.nan for k in ks])
        out[name] = (ks, nk, p["delta"])
    return out


def universal_nk(figsize=(4.5, 3.0), adjust=dict(left=0.14, right=0.80, bottom=0.14, top=0.97),
                 out_name="structure_determines_distribution/universal_nk.pdf", label_fs=8, legend_fs=7.5,
                 class_labels_short=False):
    """Default arguments give the full-width figure of the paper; one_column_figures.py passes a one-column layout."""
    data = universal_data()
    fig, ax = plt.subplots(figsize=figsize)
    fig.subplots_adjust(**adjust)
    markers = {"Paths": "o", "Ladders": "s", "Wheels": "v", "Cycles (d=1)": "D", "Rooted Trees": "^",
               "Cycles (d=3)": "d", "Prisms": "P", "Unrooted Trees": "X"}
    names = {"Paths": "paths", "Ladders": "ladders", "Wheels": "wheels", "Cycles (d=1)": r"cycles ($d{=}1$)",
             "Rooted Trees": "rooted trees", "Cycles (d=3)": r"cycles ($d{=}3$)", "Prisms": "prisms",
             "Unrooted Trees": "unrooted trees"}
    handles = []
    for i, (name, (ks, nk, delta)) in enumerate(data.items()):
        c = prl.color_for(delta)
        m = ks >= 2
        ax.semilogy(ks[m], nk[m], color=c, lw=1.6, alpha=0.6, solid_capstyle="butt")
        idx = np.arange(len(ks))[m][(i * 3) % 24::24]
        h, = ax.semilogy(ks[idx], nk[idx], markers[name], ms=3.2, mfc="white", mec=c, mew=0.8, ls="none",
                         label=names[name])
        handles.append(h)
    # class labels at the right end
    class_label = {0.0: r"$\propto\phi^k$", 1.0: r"$\propto\phi^k/k$", 1.5: r"$\propto\phi^k/k^{3/2}$",
                   2.5: r"$\propto\phi^k/k^{5/2}$"}
    for delta, ref in [(0.0, "Paths"), (1.0, "Wheels"), (1.5, "Cycles (d=1)"), (2.5, "Cycles (d=3)")]:
        ks, nk, _ = data[ref]
        dtex = '5/2' if delta == 2.5 else ('3/2' if delta == 1.5 else int(delta))
        text = rf"$\delta={dtex}$" if class_labels_short else class_label[delta] + rf" ($\delta={dtex}$)"
        ax.text(205, nk[-1], text, ha="left", va="center", color=prl.color_for(delta), fontsize=label_fs)
    ax.legend(handles=handles, loc="lower left", ncol=2, fontsize=legend_fs, handletextpad=0.3, columnspacing=0.8,
              labelspacing=0.25, borderaxespad=0.3)
    ax.set_xlim(0, 200)
    ax.set_xticks([0, 100, 200])
    prl.decade_ticks(ax, "y", [-14, -10, -6, -2, 2])
    ax.set_xlabel(r"$k$", labelpad=1)
    ax.set_ylabel(r"$\langle n_k\rangle$")
    save(fig, out_name)
    return data


if __name__ == "__main__":
    graph_examples()
    universal_nk()
    delta_schematic(finite_n=False, name="structure_determines_distribution/delta_schematic.pdf", items=[
        ("chain", -0.17, 0.0, "chain", ()),
        ("ladder", 0.22, 0.0, "ladder", ()),
        ("wheel", 1.0, 1.0, "wheel", ()),
        ("rooted", 1.33, 1.5, "rooted\ntree", ("r",)),
        ("ring", 1.68, 1.5, "cycle\n($d{=}1$)", ()),
        ("ring", 2.14, 2.5, "cycle\n($d{=}3$)", ()),
        ("prism", 2.5, 2.5, "prism", ()),
        ("tree", 2.86, 2.5, "tree", ()),
    ])
