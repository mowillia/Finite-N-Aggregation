"""One-column (3.375 in) versions of the multi-panel paper figures, for the PRL versions of both papers.

The panels are the same as in the full-width paper figures; only the layout changes (side-by-side panels are
stacked, the 2 x 2 grid is narrowed with shared axes). Every file name ends in "_onecolumn":

- size_independent_assembly/exact_{chains,rings,trees}_onecolumn.pdf: (a) contour of P_N over (N, alpha) with the
  high-yield boundary, (b) P_N versus temperature for N = 25, 125, 625, stacked.
- size_independent_assembly/exact_summary_onecolumn.pdf: (a) P_N versus N at alpha = 0.1, (b) largest alpha with
  yield >= 1 - f, stacked.
- size_independent_assembly/structures_3d_onecolumn.pdf: ladders, wheels, prisms, unrooted trees in d = 3, 2 x 2 with
  shared axes, alpha values listed at the right of each panel, structure and delta in the lower-left corner.
- structure_determines_distribution/universal_nk_onecolumn.pdf: <n_k> for the eight structures, class labels
  shortened to the delta value.

Usage (from supplementary_code/): .venv/bin/python code/one_column_figures.py"""
import numpy as np
from matplotlib.transforms import blended_transform_factory

from paper_common import n_shades, plt, prl, save
import size_independent_assembly_exact_cases as ec
import size_independent_assembly_figures as sf
import structure_determines_distribution_figures as sd

W = prl.COLUMN_WIDTH
SIA = "size_independent_assembly/"


def exact_case(name):
    case = ec.CASES[name]
    fig = plt.figure(figsize=(W, 4.3))
    ax_c = fig.add_axes([0.165, 0.585, 0.625, 0.385])
    cax = fig.add_axes([0.81, 0.585, 0.028, 0.385])
    ax_t = fig.add_axes([0.165, 0.085, 0.80, 0.385])
    ec.contour_panel(fig, ax_c, cax, case)
    ec.temperature_panel(ax_t, case)
    prl.panel_label(fig, ax_c, "a", x_fig=0.0)
    prl.panel_label(fig, ax_t, "b", x_fig=0.0)
    save(fig, SIA + f"exact_{name}_onecolumn.pdf")


def exact_summary():
    """Same data and annotations as size_independent_assembly_figures.exact_summary, panels stacked."""
    alpha, f, N_max = 0.1, 0.1, 10_000
    classes = [("chains", 0.0, prl.probN_chain, r"chains, $\delta=0$"),
               ("rings", 1.0, prl.probN_ring, r"rings, $\delta=1$"),
               ("trees", 1.5, prl.probN_rooted_tree, r"rooted trees, $\delta=3/2$")]
    N_line = np.unique(np.round(np.logspace(np.log10(2), 4, 400)).astype(int))
    N_thr = np.unique(np.round(np.logspace(np.log10(2), 4, 60)).astype(int))
    fig, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(W, 4.1))
    fig.subplots_adjust(left=0.165, right=0.965, bottom=0.09, top=0.975, hspace=0.34)
    for _, d, probN, _ in classes:
        ax_a.plot(N_line, [probN(int(N), alpha) for N in N_line], color=prl.color_for(d), **prl.EXACT_KW)
    ax_a.axhline(np.exp(-alpha), **prl.THEORY_KW)
    ax_a.text(N_max, np.exp(-alpha) + 0.05, r"$e^{-\alpha}$", ha="right", va="bottom")
    ax_a.text(30, 0.42, classes[0][3], color=prl.color_for(0.0), ha="left", va="center")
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
    from scipy.optimize import brentq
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
    prl.panel_label(fig, ax_b, "b", x_fig=0.0)
    save(fig, SIA + "exact_summary_onecolumn.pdf")


def structures_3d():
    """2 x 2, shared axes; alpha values to the right of each panel under a single alpha heading."""
    titles = {"ladders": "ladders\n" r"$\delta=0$", "wheels": "wheels\n" r"$\delta=1$",
              "prisms": "prisms\n" r"$\delta=5/2$", "trees": "unrooted trees\n" r"$\delta=5/2$"}
    fig, axes = plt.subplots(2, 2, figsize=(W, 3.15), sharex=True, sharey=True)
    fig.subplots_adjust(left=0.145, right=0.86, bottom=0.115, top=0.94, wspace=0.62, hspace=0.3)
    for ax, (name, s), lab in zip(axes.ravel(), sf.STRUCTS.items(), "abcd"):
        shades = n_shades(s["delta"])
        ends = []
        for a, c in zip(s["alphas"], shades):
            Nv, P, Na, A = sf.curve(name, a)
            ax.plot(Nv, P, color=c, lw=1.6, alpha=0.85, solid_capstyle="butt")
            ax.plot(Na, A, **prl.THEORY_KW)
            ends.append(P[-1])
        trans = blended_transform_factory(ax.transAxes, ax.transData)
        ax.text(1.04, 1.07, r"$\alpha$", transform=ax.transAxes, ha="left", va="center", fontsize=7)
        for a, c, y in zip(s["alphas"], shades, sf.spread(ends, 0.13)):
            ax.text(1.04, y, rf"${a:g}$", transform=trans, ha="left", va="center", color=c, fontsize=7)
        ax.text(0.05, 0.05, titles[name], transform=ax.transAxes, ha="left", va="bottom", fontsize=7,
                linespacing=1.15)
        ax.set_xscale("log")
        ax.set_xlim(1, sf.N_MAX)
        ax.set_ylim(0, 1.05)
        ax.set_yticks([0, 0.5, 1.0])
        prl.decade_ticks(ax, "x", [0, 2, 4])
        prl.panel_label(fig, ax, lab, x_fig=0.0 if lab in "ac" else 0.5)
    for ax in axes[1]:
        ax.set_xlabel(r"$N$", labelpad=1)
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$P_N(n_N{=}1)$")
    save(fig, SIA + "structures_3d_onecolumn.pdf")


def universal_nk():
    sd.universal_nk(figsize=(W, 2.75), adjust=dict(left=0.165, right=0.845, bottom=0.14, top=0.97),
                    out_name="structure_determines_distribution/universal_nk_onecolumn.pdf",
                    label_fs=7.5, legend_fs=6.5, class_labels_short=True)


if __name__ == "__main__":
    for name in ec.CASES:
        exact_case(name)
    exact_summary()
    structures_3d()
    universal_nk()
