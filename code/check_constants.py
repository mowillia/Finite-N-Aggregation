"""Print every numerical constant quoted in the papers.

Covers:
  * the K_D conversion alpha = N_A K_D L^3 = (L / 1.18 nm)^3 K_D[M] and the worked numbers;
  * the large-N constants for ladders (B, G(1)), wheels (U, H), prisms (F(R^2)), unrooted trees (Q(R));

Usage (from supplementary_code/): .venv/bin/python code/check_constants.py  -> output/check_constants.txt
"""
from pathlib import Path

import numpy as np

from common import K_SUM, LAM, PHI, qt_prisms, qt_unrooted_tree, qt_wheels

OUT = Path(__file__).resolve().parent.parent / "output" / "check_constants.txt"
N_A = 6.02214076e23
lines = []


def out(s=""):
    print(s)
    lines.append(s)


# --- 1. Measurable quantities (Sec. "Conditions in Measurable Quantities") ---
out("1. alpha = N_A K_D L^3")
L_unit_nm = (1.0 / (N_A * 1e-24)) ** (1 / 3)      # N_A * 1 M * nm^3 = N_A * 1e-24 per nm^3
out(f"   length scale (L / x nm)^3 K_D[M]: x = {L_unit_nm:.3f} nm   (paper: 1.18 nm)")
f = 0.1
for L_nm, N_chain in [(100.0, 100), (1000.0, 100)]:
    c1 = 1.0 / (N_A * (L_nm * 1e-8) ** 3)          # mol/L; 1 nm = 1e-8 dm
    tree = np.log(1 / (1 - f)) * c1
    chain = 2 * f / (N_chain - 1) * c1
    out(f"   L = {L_nm:6.0f} nm: c1 = {c1:.3e} M; trees K_D < log(1/(1-f)) c1 = {tree:.2e} M "
        f"(f c1 = {f * c1:.2e} M); {N_chain}-monomer chain K_D < {chain:.2e} M")
out()

# --- 2. Large-N constants (Appendix D), quoted per unit alpha ---
out("2. Appendix D constants (alpha = 1 unless stated; all scale linearly with alpha)")
B = (2 * np.sqrt(3)) ** 1.5 / 4
m = np.arange(1, 400)
aut = np.where(m == 1, 2.0, np.where(m == 2, 8.0, 4.0))
q2m = (2 * np.sqrt(3)) ** 1.5 / (aut * (1 - LAM ** (-2.0 * m)) ** 1.5)
G1 = np.sum(q2m - B)
out(f"   ladders: B = {B:.4f} alpha (paper 1.61),  G(1) = {G1:.4f} alpha (paper 1.19)")
for a in (0.05, 1.0):
    U = a * PHI ** 3 / 2
    k = np.arange(1, K_SUM + 1, dtype=float)
    H = np.sum(qt_wheels(a, K_SUM)[1:] - U / k)
    out(f"   wheels (alpha = {a}): U = {U:.4f} = {U / a:.3f} alpha (paper 2.12 alpha), H = {H:.4f}, H/U = {H / U:.3f} (paper 0.29)")
q = qt_prisms(1.0, K_SUM, nu=0.0)
out(f"   prisms: F(R^2) = sum_(m>=3) Q_2m R^2m = {np.sum(q[2:]):.4f} alpha (paper 0.105)")
qt = qt_unrooted_tree(1.0, 20000)
out(f"   unrooted trees: Q(R) = {np.sum(qt):.4f} alpha (paper alpha/2; slow k^(-3/2) tail truncated at k = 2e4)")
out()

# Exact closed forms versus the recursion are checked in check_formulas.py.

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text("\n".join(lines) + "\n")
print(f"\nwritten to {OUT}")
