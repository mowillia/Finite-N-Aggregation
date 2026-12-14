"""Check the closed forms and asymptotes used in the PRL figures against the exact recursion.

Writes output/check_formulas.txt.

Usage (from supplementary_code/): .venv/bin/python code/check_formulas.py
"""
from pathlib import Path

import numpy as np

from common import (probN_chain, probN_recursion, probN_ring, probN_rooted_tree, qt_chain,
                    qt_ring, qt_rooted_tree)

ALPHA = 0.1
N_CHECK = [2, 5, 10, 100, 1000, 10_000]
OUT = Path(__file__).resolve().parent.parent / "output" / "check_formulas.txt"


def main():
    lines = [f"Closed forms vs exact recursion N Z_N = sum_k k Q_k Z_(N-k), alpha = {ALPHA}", ""]
    worst = 0.0
    cases = [("chains", qt_chain, probN_chain), ("idealized rings", qt_ring, probN_ring),
             ("rooted trees", qt_rooted_tree, probN_rooted_tree)]
    for name, qt, closed in cases:
        P_rec = probN_recursion(qt(ALPHA, max(N_CHECK)))
        lines.append(f"{name}:")
        for N in N_CHECK:
            a, b = closed(N, ALPHA), P_rec[N]
            rel = abs(a - b) / abs(a)
            worst = max(worst, rel)
            lines.append(f"  N = {N:6d}  closed form {a:.12e}  recursion {b:.12e}  rel. diff {rel:.1e}")
        lines.append("")
    # exact rooted-tree threshold alpha_N(f) = N[(1-f)^{-1/(N-1)} - 1] reproduces P_N = 1 - f
    f = 0.1
    for N in [2, 100, 10_000]:
        a_N = N * ((1 - f) ** (-1 / (N - 1)) - 1)
        lines.append(f"rooted-tree threshold N = {N:6d}: alpha_N(f) = {a_N:.10f}, P_N(alpha_N) = {probN_rooted_tree(N, a_N):.12f}")
    lines += ["", f"largest relative difference, closed form vs recursion: {worst:.1e}"]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
