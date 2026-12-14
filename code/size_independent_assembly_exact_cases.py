"""Figs. 2-4 of "Size-independent assembly in finite-N systems": the exact cases
(chains, idealized rings, rooted trees). Panel (a) is the contour of P_N(n_N = 1) over (N, alpha) with the high-yield
boundary alpha_f; panel (b) is P_N versus temperature for N = 25, 125, 625.

The vertical temperature lines solve alpha(T) = alpha_f(N) with each case's own boundary:
chains 2f/(N-1), rings f/(log N + gamma), trees -log(1-f), with f = 0.1.

Usage (from supplementary_code/): .venv/bin/python code/size_independent_assembly_exact_cases.py
Output: output/papers/size_independent_assembly/exact_{chains,rings,trees}.pdf"""
import numpy as np
from scipy.special import gammaln

from paper_common import PAGE_WIDTH, T_of_alpha, alpha_of_T, class_cmap, darken, n_shades, plt, prl, save

F = 0.1
N_SET = [25, 125, 625]
GAMMA_E = np.euler_gamma


def p_chain(N, alpha):
    return np.array([prl.probN_chain(N, a) if a > 0 else 1.0 for a in np.atleast_1d(alpha)])


def p_ring(N, alpha):
    a = np.atleast_1d(np.asarray(alpha, dtype=float))
    out = np.ones_like(a)
    m = a > 0
    out[m] = np.exp(np.log(a[m]) + gammaln(N) + gammaln(a[m]) - gammaln(N + a[m]))
    return out


def p_tree(N, alpha):
    a = np.atleast_1d(np.asarray(alpha, dtype=float))
    return np.exp(-(N - 1) * np.log1p(a / N))


CASES = {
    "chains": dict(delta=0.0, probN=p_chain, N_grid=np.arange(10, 501, 2), alpha_max=0.025,
                   boundary=lambda N: 2 * F / (N - 1), boundary_tex=r"$\alpha_f = 2f/(N-1)$",
                   label_xy=(300, 0.0042), T_max=0.3, title="linear chains"),
    "rings": dict(delta=1.0, probN=p_ring, N_grid=np.arange(10, 301, 1), alpha_max=0.1,
                  boundary=lambda N: F / (np.log(N) + GAMMA_E), boundary_tex=r"$\alpha_f = f/(\log N+\gamma)$",
                  label_xy=(190, 0.029), T_max=0.5, title="idealized rings"),
    "trees": dict(delta=1.5, probN=p_tree, N_grid=np.arange(10, 301, 1), alpha_max=3.0,
                  boundary=lambda N: np.full(np.shape(N), -np.log(1 - F)), boundary_tex=r"$\alpha_f = -\log(1-f)$",
                  label_xy=(190, 0.36), T_max=0.5, title="rooted trees"),
}


def contour_panel(fig, ax, cax, case):
    N_grid = case["N_grid"]
    a_grid = np.linspace(case["alpha_max"] * 1e-3, case["alpha_max"], 160)
    P = np.array([case["probN"](int(N), a_grid) for N in N_grid])          # shape (N, alpha)
    levels = np.linspace(0, 1, 11)
    cf = ax.contourf(N_grid, a_grid, P.T, levels=levels, cmap=class_cmap(case["delta"]))
    cs = ax.contour(N_grid, a_grid, P.T, levels=levels[1:-1], colors="white", linewidths=0.5)
    ax.clabel(cs, levels=[0.2, 0.5, 0.8], fmt="%.1f", fontsize=7, inline=True, inline_spacing=2)
    ax.plot(N_grid, case["boundary"](N_grid), **prl.THEORY_KW)
    x, y = case["label_xy"]
    ax.text(x, y, case["boundary_tex"], ha="center", va="bottom", fontsize=8,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
    ax.set_xlim(N_grid[0], N_grid[-1])
    ax.set_ylim(0, case["alpha_max"])
    ax.set_xlabel(r"$N$", labelpad=1)
    ax.set_ylabel(r"$\alpha$")
    ax.locator_params(axis="x", nbins=4)
    ax.locator_params(axis="y", nbins=4)
    cb = fig.colorbar(cf, cax=cax, ticks=[0, 0.5, 1])
    cb.outline.set_linewidth(0.6)
    cb.ax.tick_params(length=2, width=0.6)
    cb.ax.set_title(r"$P_N$", fontsize=8, pad=3)


def temperature_panel(ax, case):
    T = np.linspace(0.004, case["T_max"], 500)
    a = alpha_of_T(T)
    shades = n_shades(case["delta"])
    for N, c in zip(N_SET, shades):
        ax.plot(T, case["probN"](N, a), color=c, lw=prl.EXACT_KW["lw"], alpha=0.8, solid_capstyle="butt")
    # predicted high-yield temperatures (one line if they coincide, as for trees)
    T_f = [T_of_alpha(float(case["boundary"](np.array(N)))) for N in N_SET]
    for Tf, c in zip(T_f, shades):
        ax.axvline(Tf, color=darken(c, 0.25), lw=0.8, ls=(0, (3.5, 2.0)), zorder=5)
    ax.axhline(1 - F, color=prl.NEUTRAL, lw=0.6, zorder=1)
    ax.text(case["T_max"], 1 - F + 0.02, r"$1-f$", ha="right", va="bottom", color="#666666")
    # colour-keyed N list, lower left: every curve sits near P_N = 1 at low temperature, so this corner is empty
    ax.text(0.04, 0.46, r"$N$", transform=ax.transAxes, ha="left", va="bottom")
    for i, (N, c) in enumerate(zip(N_SET, shades)):
        ax.text(0.04, 0.38 - 0.085 * i, rf"${N}$", transform=ax.transAxes, ha="left", va="center", color=c)
    ax.set_xlim(0, case["T_max"])
    ax.set_ylim(0, 1.05)
    ax.set_yticks([0, 0.5, 1.0])
    ax.locator_params(axis="x", nbins=4)
    ax.set_xlabel(r"$(\beta|V_0|)^{-1}$", labelpad=1)
    ax.set_ylabel(r"$P_N(n_N{=}1)$")
    return T_f


def make(name):
    case = CASES[name]
    fig = plt.figure(figsize=(PAGE_WIDTH, 2.35))
    ax_c = fig.add_axes([0.085, 0.17, 0.33, 0.76])
    cax = fig.add_axes([0.425, 0.17, 0.012, 0.76])
    ax_t = fig.add_axes([0.575, 0.17, 0.405, 0.76])
    contour_panel(fig, ax_c, cax, case)
    T_f = temperature_panel(ax_t, case)
    prl.panel_label(fig, ax_c, "a", x_fig=0.0)
    prl.panel_label(fig, ax_t, "b", x_fig=0.495)
    save(fig, f"size_independent_assembly/exact_{name}.pdf")
    checks = [float(case["probN"](N, np.array([alpha_of_T(Tf)]))[0]) for N, Tf in zip(N_SET, T_f)]
    print(f"  {name}: T_f = {np.round(T_f, 4)}, P_N at T_f = {np.round(checks, 3)}")


if __name__ == "__main__":
    for name in CASES:
        make(name)
