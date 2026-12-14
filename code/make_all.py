"""Regenerate every figure and numerical check for the three papers.

Usage (from supplementary_code/):  .venv/bin/python code/make_all.py
Outputs go to supplementary_code/output/: one folder per paper, plus the check reports.
"""
import runpy
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

SCRIPTS = [
    "check_formulas.py",          # closed forms vs recursion (writes output/check_formulas.txt)
    "check_constants.py",         # every constant quoted in the papers (writes output/check_constants.txt)
    "structure_decides_fig1_exact_classes.py",      # Letter Fig. 1
    "structure_decides_fig2_delta_classes.py",      # Letter Fig. 2
    "size_independent_assembly_exact_cases.py",    # long paper Figs. 2-4: chains, rings, rooted trees
    "size_independent_assembly_figures.py",     # long paper Figs. 1, 5, 6, 7 (Fig. 1 is also companion Fig. 1)
    "structure_determines_distribution_figures.py",        # companion paper Figs. 2-4
    "one_column_figures.py",      # one-column (3.375 in) versions for the PRL versions, files *_onecolumn.pdf
]

for s in SCRIPTS:
    print(f"=== {s}")
    runpy.run_path(str(HERE / s), run_name="__main__")
print("done")
