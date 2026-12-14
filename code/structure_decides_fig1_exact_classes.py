"""Figure 1 of the PRL Letter: exact assembly probabilities for chains, idealized rings, and rooted trees.

(a) P_N(n_N = 1) versus N at alpha = 0.1, from the closed forms
    chains P_N = alpha / L_N^{(-1)}(-alpha), rings P_N = alpha B(N, alpha),
    rooted trees P_N = (1 + alpha/N)^{-(N-1)}; dashed: the large-N limit e^{-alpha} for trees.
(b) Largest alpha with P_N >= 1 - f (f = 0.1), found by root-finding on the exact formulas (thick lines),
    with the asymptotes 2f/(N-1), f/(log N + gamma), log(1/(1-f)) (thin dark dashes).

Usage (from supplementary_code/): .venv/bin/python code/structure_decides_fig1_exact_classes.py  -> output/structure_decides_copy_number/fig1_exact_classes.pdf
"""
import numpy as np
from scipy.optimize import brentq

from common import (COLUMN_WIDTH, EXACT_KW, THEORY_KW, color_for, decade_ticks,
                    panel_label, plt, probN_chain, probN_ring, probN_rooted_tree, save)

ALPHA = 0.1
F = 0.1
N_MAX = 10_000

CLASSES = [
    ("chains", 0.0, probN_chain),
    ("rings", 1.0, probN_ring),
    ("trees", 1.5, probN_rooted_tree),
]


def alpha_max(probN, N, f=F):
    """Largest alpha with P_N(alpha) >= 1 - f (P_N decreases monotonically in alpha)."""
    g = lambda log_a: probN(N, np.exp(log_a)) - (1 - f)
    return float(np.exp(brentq(g, np.log(1e-9), np.log(50.0), xtol=1e-12)))


def main():
    N_line = np.unique(np.round(np.logspace(np.log10(2), np.log10(N_MAX), 400)).astype(int))
    N_thr = np.unique(np.round(np.logspace(np.log10(2), np.log10(N_MAX), 60)).astype(int))

    fig = plt.figure(figsize=(COLUMN_WIDTH, 2.4))
    ax_a = fig.add_axes([0.16, 0.60, 0.81, 0.37])
    ax_b = fig.add_axes([0.16, 0.13, 0.81, 0.37])

    # (a) P_N versus N
    for _, delta, probN in CLASSES:
        P = np.array([probN(int(N), ALPHA) for N in N_line])
        ax_a.plot(N_line, P, color=color_for(delta), **EXACT_KW)
    ax_a.axhline(np.exp(-ALPHA), **THEORY_KW)
    ax_a.text(N_MAX, np.exp(-ALPHA) + 0.05, r"$e^{-\alpha}$", ha="right", va="bottom")
    ax_a.text(40, 0.47, r"chains, $\delta=0$", color=color_for(0.0), ha="left", va="center")
    ax_a.text(1500, 0.57, r"rings, $\delta=1$", color=color_for(1.0), ha="center", va="center")
    ax_a.text(150, 0.78, r"rooted trees, $\delta=3/2$", color=color_for(1.5), ha="center", va="center")
    ax_a.text(0.01, 0.03, rf"$\alpha={ALPHA:g}$", transform=ax_a.transAxes, ha="left", va="bottom")
    ax_a.set_xscale("log")
    ax_a.set_xlim(2, N_MAX)
    ax_a.set_ylim(0, 1.08)
    ax_a.set_yticks([0, 0.5, 1.0])
    decade_ticks(ax_a, "x", [1, 2, 3, 4])
    ax_a.set_ylabel(r"$P_N(n_N{=}1)$")
    panel_label(fig, ax_a, "a")

    # (b) threshold alpha versus N: exact (thick) and asymptotes (thin dashes)
    gamma_E = np.euler_gamma
    asymptotes = {
        "chains": 2 * F / (N_thr - 1),
        "rings": F / (np.log(N_thr) + gamma_E),
        "trees": np.full(N_thr.shape, np.log(1 / (1 - F))),
    }
    for key, delta, probN in CLASSES:
        a_star = np.array([alpha_max(probN, int(N)) for N in N_thr])
        ax_b.plot(N_thr, a_star, color=color_for(delta), **EXACT_KW)
        ax_b.plot(N_thr, asymptotes[key], **THEORY_KW)
    ax_b.text(700, 4.5e-5, r"$\propto 1/N$", color=color_for(0.0), ha="center", va="center")
    ax_b.text(1000, 3.6e-2, r"$\propto 1/\log N$", color=color_for(1.0), ha="center", va="center")
    ax_b.text(1000, 3.6e-1, r"const", color=color_for(1.5), ha="center", va="center")
    ax_b.text(0.01, 0.03, rf"$f={F:g}$", transform=ax_b.transAxes, ha="left", va="bottom")
    ax_b.set_xscale("log")
    ax_b.set_yscale("log")
    ax_b.set_xlim(2, N_MAX)
    ax_b.set_ylim(1e-5, 1.5)
    decade_ticks(ax_b, "x", [1, 2, 3, 4])
    decade_ticks(ax_b, "y", [-4, -2, 0])
    ax_b.set_xlabel(r"$N$", labelpad=1)
    ax_b.set_ylabel(r"$\alpha_{\max}$")
    panel_label(fig, ax_b, "b")

    print("wrote", save(fig, "fig1_exact_classes.pdf"))


if __name__ == "__main__":
    main()
