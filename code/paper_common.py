"""Shared helpers for the long-paper and companion-paper figures (same style as the Letter figures).

Reuses the PRL style file, class colours, numerics, and structure drawings from common.py (same folder)
and adds helpers for the paper layouts (6.0 in text width): N-shaded curves, class-coloured contour
maps, and the temperature parametrization alpha(T) used in the paper's temperature panels.
Output goes to output/<paper>/; save() takes a path relative to output/.
"""
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from scipy.special import lambertw

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import common as prl  # noqa: E402  (loads prl.mplstyle and the class colours)
from common import plt  # noqa: E402,F401

OUT_DIR = HERE.parent / "output"
PAGE_WIDTH = 6.0   # inches: \textwidth of the two long papers (fullpage, minus 0.5 in)

# --- temperature parametrization of the paper's temperature panels ---
V02 = 0.1      # V_0''
V0 = 1.0       # |V_0|
L_BOX = 10.0   # L
D = 3


def alpha_of_T(T):
    """alpha = L^d (beta V_0''/2 pi)^{d/2} e^{-beta |V_0|} (Eq. alpha_def), with T = (beta |V_0|)^{-1}."""
    T = np.asarray(T, dtype=float)
    with np.errstate(over="ignore", divide="ignore"):
        return (L_BOX**2 * V02 / (2 * np.pi * T))**(D / 2) * np.exp(-V0 / T)


def T_of_alpha(alpha):
    """Low-temperature solution of alpha(T) = alpha (Lambert W_{-1} branch)."""
    x = -(D / 2) * lambertw(-4 * np.pi * V0 / (D * V02 * L_BOX**2) * alpha**(2 / D), k=-1).real
    return 1.0 / x


# --- colours ---
def shade(color, t):
    """Mix a colour with white: t = 0 gives the colour, t = 1 gives white."""
    c = np.array(to_rgb(color))
    return tuple(c + (1 - c) * t)


def darken(color, t):
    c = np.array(to_rgb(color))
    return tuple(c * (1 - t))


def n_shades(delta, n=3):
    """Lightest to darkest shades of a class colour (for N = 25, 125, 625, or for three alphas)."""
    base = prl.color_for(delta)
    return [shade(base, 0.55), shade(base, 0.2), darken(base, 0.25)][:n] if n == 3 else \
        [shade(base, t) for t in np.linspace(0.6, 0.0, n)]


def class_cmap(delta):
    """Sequential map from white (P = 0) through the class colour to a darker shade (P = 1)."""
    base = prl.color_for(delta)
    return LinearSegmentedColormap.from_list(f"class_{delta}", [(1, 1, 1), shade(base, 0.35), base,
                                                                darken(base, 0.45)])


def save(fig, name):
    path = OUT_DIR / name
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print("wrote", path)
    return path
