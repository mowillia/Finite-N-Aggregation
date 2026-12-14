"""Shared numerics and plotting style for the PRL Letter figures.

Assembly probability P_N(n_N = 1) = Q_N / Z_N, with Z_N from the exact recursion
N Z_N = sum_{k=1}^N k Q_k Z_{N-k}, Z_0 = 1, and chi = 1.

Weights that grow exponentially in k (trees, ladders, wheels, prisms) are rescaled
to Q_k R^k, with R the radius of convergence of sum_k Q_k z^k. This multiplies Z_N
by R^N and leaves P_N unchanged, so the recursion stays in float64 range. The
structure weights (ladders, wheels, prisms) are the ones derived in Appendix D of
"Size-independent assembly in finite-N systems".
"""
from pathlib import Path

import shutil

import matplotlib
import numpy as np
from matplotlib.ticker import FixedLocator, LogFormatterSciNotation, NullLocator
from scipy.special import gammaln, gamma, logsumexp

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
OUT_DIR = HERE.parent / "output" / "structure_decides_copy_number"

# --- Shared style (prl.mplstyle); fall back to mathtext Computer Modern if LaTeX is missing ---
plt.style.use(HERE / "prl.mplstyle")
if shutil.which("latex") is None:
    plt.rcParams["text.usetex"] = False

COLUMN_WIDTH = 3.375  # inches, one PRL column

# --- Colour = delta class (lightness-ordered, colourblind-safe; same mapping in every figure) ---
CLASS_COLORS = {
    0.0: "#E69F00",   # chains, ladders (orange)
    0.5: "#F0C060",   # power law only (light amber)
    1.0: "#CC79A7",   # idealized rings, wheels (reddish purple)
    1.5: "#0072B2",   # rooted trees, rings d = 1 (blue)
    2.0: "#56B4E9",   # rings d = 2, schematic only (sky blue)
    2.5: "#1B2A4A",   # unrooted trees, prisms, rings d = 3 (dark navy)
}
NEUTRAL = "#888888"   # reference lines, graph edges


def color_for(delta):
    return CLASS_COLORS[delta]


# --- Encoding: exact result (recursion or closed form, evaluated numerically) = thick translucent line
#     in the class colour; large-N approximation or asymptote = thin dark dashes drawn on top ---
EXACT_KW = dict(lw=2.5, alpha=0.55, solid_capstyle="butt", zorder=2)
THEORY_KW = dict(lw=0.8, color="0.1", ls=(0, (3.5, 2.0)), zorder=5)


def panel_label(fig, ax, label, x_fig=0.005):
    """'(a)' in 9 pt, outside the axes, at a common left x (figure coords) and the top of the axes."""
    bbox = ax.get_position()
    fig.text(x_fig, bbox.y1, rf"({label})", ha="left", va="top", fontsize=9)


def decade_ticks(ax, axis, decades):
    """Major ticks only at the given powers of ten, labelled as 10^n; no minor ticks."""
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator([10.0**d for d in decades]))
    a.set_major_formatter(LogFormatterSciNotation())
    a.set_minor_locator(NullLocator())


def save(fig, name):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    path = OUT_DIR / name
    fig.savefig(path)          # bbox tight, pad 0.02, TrueType/Type 1 fonts: set in prl.mplstyle
    plt.close(fig)
    return path


# --- Exact recursion on (rescaled) weights ---
def z_recursion(qt):
    """Z_0..Z_Nmax from N Z_N = sum_k k Q_k Z_{N-k}; qt[k] = Q_k (or Q_k R^k), qt[0] unused."""
    nmax = len(qt) - 1
    Z = np.zeros(nmax + 1)
    Z[0] = 1.0
    kq = np.arange(nmax + 1) * qt
    for n in range(1, nmax + 1):
        Z[n] = np.dot(kq[1:n + 1], Z[n - 1::-1][:n]) / n
    return Z


def probN_recursion(qt):
    """P_N = Q_N / Z_N for all N <= Nmax (nan where Q_N = 0)."""
    Z = z_recursion(qt)
    with np.errstate(invalid="ignore", divide="ignore"):
        P = qt / Z
    P[qt == 0] = np.nan
    return P


# --- Exact closed forms (Fig. 1) ---
def probN_chain(N, alpha):
    """Oriented chains, Q_k = alpha: P_N = alpha / L_N^{(-1)}(-alpha), summed in log space."""
    m = np.arange(1, N + 1)
    logterms = (m * np.log(alpha) - gammaln(m + 1)
                + gammaln(N) - gammaln(m) - gammaln(N - m + 1))
    return float(np.exp(np.log(alpha) - logsumexp(logterms)))


def probN_ring(N, alpha):
    """Idealized rings, Q_k = alpha/k: P_N = alpha B(N, alpha)."""
    return float(np.exp(np.log(alpha) + gammaln(N) + gammaln(alpha) - gammaln(N + alpha)))


def probN_rooted_tree(N, alpha):
    """Rooted trees, Q_k = alpha k^{k-1}/k!: P_N = (1 + alpha/N)^{-(N-1)}."""
    return float(np.exp(-(N - 1) * np.log1p(alpha / N)))


# --- Rescaled weights for the recursion checks and Fig. 2 ---
PHI = (1 + np.sqrt(5)) / 2
LAM = 2 + np.sqrt(3)
R_WHEELS = PHI**3
R_EVEN = LAM**0.75          # ladders and prisms


def qt_chain(alpha, nmax):
    return np.r_[0.0, np.full(nmax, alpha)]


def qt_ring(alpha, nmax):
    return np.r_[0.0, alpha / np.arange(1, nmax + 1)]


def qt_rooted_tree(alpha, nmax):
    k = np.arange(1, nmax + 1)
    return np.r_[0.0, alpha * np.exp((k - 1) * np.log(k) - k - gammaln(k + 1))]   # R = 1/e


def qt_unrooted_tree(alpha, nmax):
    k = np.arange(1, nmax + 1)
    return np.r_[0.0, alpha * np.exp((k - 2) * np.log(k) - k - gammaln(k + 1))]   # R = 1/e


def qt_power_law(alpha_p, delta, nmax):
    return np.r_[0.0, alpha_p * np.arange(1, nmax + 1, dtype=float)**(-delta)]


def qt_ladders(alpha, nmax, nu=None):
    nu = alpha if nu is None else nu
    q = np.zeros(nmax + 1)
    q[1] = nu * R_EVEN
    m = np.arange(1, nmax // 2 + 1)
    aut = np.where(m == 1, 2.0, np.where(m == 2, 8.0, 4.0))
    q[2 * m] = alpha * (2 * np.sqrt(3))**1.5 / (aut * (1 - LAM**(-2.0 * m))**1.5)
    return q


def qt_wheels(alpha, nmax):
    q = np.zeros(nmax + 1)
    q[1] = alpha * R_WHEELS
    k = np.arange(4, nmax + 1)
    aut = np.where(k == 4, 24.0, 2.0 * (k - 1))
    q[4:] = alpha * PHI**3 / (aut * (1 - PHI**(-2.0 * (k - 1)))**3)
    return q


def qt_prisms(alpha, nmax, nu=None):
    nu = alpha if nu is None else nu
    q = np.zeros(nmax + 1)
    q[1] = nu * R_EVEN
    m = np.arange(3, nmax // 2 + 1)
    aut = np.where(m == 4, 48.0, 4.0 * m)
    q[2 * m] = alpha * 2**1.5 / (aut * m**1.5 * (1 - LAM**(-1.0 * m))**3)
    return q


# --- Large-N predictions (Appendix D of the long paper) ---
K_SUM = 2_000_000


def asym_ladders(alpha, N_vals, nu=None):
    """B e^{-G(1)} / [cosh(nu R) L^{(-1)}_{N/2}(-B)] with the exact Q_N R^N in place of B (even N)."""
    q = qt_ladders(alpha, 400, nu)
    B = alpha * (2 * np.sqrt(3))**1.5 / 4
    G1 = np.sum(q[2::2] - B)
    ell = z_recursion(np.r_[0.0, np.full(int(np.max(N_vals)) // 2, B)])
    qN = qt_ladders(alpha, int(np.max(N_vals)), nu)[N_vals]
    return qN / (np.cosh(q[1]) * np.exp(G1) * ell[N_vals // 2])


def asym_wheels(alpha, N_vals):
    """Gamma(1+U) N^{-U} e^{-H}, U = alpha phi^3/2, H = sum_k (Q_k R^k - U/k)."""
    U = alpha * PHI**3 / 2
    k = np.arange(1, K_SUM + 1, dtype=float)
    H = np.sum(qt_wheels(alpha, K_SUM)[1:] - U / k)
    return gamma(1 + U) * N_vals**(-U) * np.exp(-H)


def asym_prisms(alpha, nu=None):
    """e^{-F(R^2)} / cosh(nu R) (even N)."""
    q = qt_prisms(alpha, K_SUM, nu)
    return np.exp(-np.sum(q[2:])) / np.cosh(q[1])


def asym_unrooted_trees(alpha):
    return np.exp(-alpha / 2)
