# Supplementary code: assembly probabilities and graph-theoretic aggregation weights

This repository contains the code that reproduces every figure and every quoted numerical constant in three papers:

| Short name | Title | Script prefix and output folder |
|---|---|---|
| Letter | *Structure decides whether copy number limits self-assembly* | `structure_decides_`, `output/structure_decides_copy_number/` |
| Long paper | *Size-independent assembly in finite-N systems* | `size_independent_assembly_`, `output/size_independent_assembly/` |
| Companion paper | *Structure determines distribution through graph-theoretic invariants* | `structure_determines_distribution_`, `output/structure_determines_distribution/` |

All results come from the exact recursion for the canonical partition function,

N Z_N = Σ_{k=1}^{N} k Q_k Z_{N-k},  Z_0 = 1,

and the assembly probability P_N(n_N = 1) = Q_N / Z_N. Here Q_k is the partition-function weight of a k-monomer aggregate. Weights that grow exponentially in k are rescaled by R^k, where R is the radius of convergence of Σ Q_k z^k. This rescaling leaves P_N unchanged and keeps the recursion in float64 range.

## Setup

Requirements: Python 3.11 or later (tested with 3.12.7). A LaTeX installation is recommended: the figures use matplotlib's `text.usetex`, and without LaTeX the scripts fall back to matplotlib's built-in mathtext, so the fonts will differ slightly from the published figures.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

## Reproduce everything

```bash
.venv/bin/python code/make_all.py
```

This runs the two check scripts and then the six figure scripts, in that order. It takes under ten seconds. All output goes to `output/`:

- `output/check_formulas.txt` and `output/check_constants.txt`: the numerical checks;
- one folder per paper, named as in the table above, holding that paper's figures.

Each script can also be run on its own, for example `.venv/bin/python code/structure_decides_fig1_exact_classes.py`.

## Figures

| Paper | Figure | Content | Script | Output file |
|---|---|---|---|---|
| Letter | 1 | Exact P_N for chains, rings, rooted trees; largest α with yield ≥ 1 − f | `structure_decides_fig1_exact_classes.py` | `structure_decides_copy_number/fig1_exact_classes.pdf` |
| Letter | 2 | δ axis; pure power law Q_k ∝ k^{−δ}; ladders, wheels, prisms, unrooted trees | `structure_decides_fig2_delta_classes.py` | `structure_decides_copy_number/fig2_delta_classes.pdf` |
| Long paper | 1 | Structure → graph → graph invariants | `size_independent_assembly_figures.py` | `size_independent_assembly/structure_graph_invariants.pdf` |
| Long paper | 2 | Chains: P_N contour over (N, α) and versus temperature | `size_independent_assembly_exact_cases.py` | `size_independent_assembly/exact_chains.pdf` |
| Long paper | 3 | Idealized rings: the same two panels | `size_independent_assembly_exact_cases.py` | `size_independent_assembly/exact_rings.pdf` |
| Long paper | 4 | Rooted trees: the same two panels | `size_independent_assembly_exact_cases.py` | `size_independent_assembly/exact_trees.pdf` |
| Long paper | 5 | Summary of the three exact cases | `size_independent_assembly_figures.py` | `size_independent_assembly/exact_summary.pdf` |
| Long paper | 6 | Ladders, wheels, prisms, unrooted trees in d = 3 against the large-N predictions | `size_independent_assembly_figures.py` | `size_independent_assembly/structures_3d.pdf` |
| Long paper | 7 | δ axis: finite-N threshold δ = 1 and condensation threshold δ = 2 | `size_independent_assembly_figures.py` | `size_independent_assembly/delta_schematic.pdf` |
| Companion | 1 | Structure → graph → graph invariants (same figure as long paper Fig. 1) | `size_independent_assembly_figures.py` | `structure_determines_distribution/structure_graph_invariants.pdf` |
| Companion | 2 | Example graphs colored by δ class | `structure_determines_distribution_figures.py` | `structure_determines_distribution/graph_examples.pdf` |
| Companion | 3 | Universal ⟨n_k⟩ curves by δ class | `structure_determines_distribution_figures.py` | `structure_determines_distribution/universal_nk.pdf` |
| Companion | 4 | δ axis with the grand-canonical condensation threshold | `structure_determines_distribution_figures.py` | `structure_determines_distribution/delta_schematic.pdf` |

### One-column versions

`code/one_column_figures.py` redraws the multi-panel paper figures at one PRL column width (3.375 in) for the PRL versions of the papers. The panels and data are the same; side-by-side panels are stacked, and the 2 × 2 grid is narrowed with shared axes. Each file name ends in `_onecolumn`.

| Full-width figure | One-column file |
|---|---|
| `size_independent_assembly/exact_chains.pdf` | `size_independent_assembly/exact_chains_onecolumn.pdf` |
| `size_independent_assembly/exact_rings.pdf` | `size_independent_assembly/exact_rings_onecolumn.pdf` |
| `size_independent_assembly/exact_trees.pdf` | `size_independent_assembly/exact_trees_onecolumn.pdf` |
| `size_independent_assembly/exact_summary.pdf` | `size_independent_assembly/exact_summary_onecolumn.pdf` |
| `size_independent_assembly/structures_3d.pdf` | `size_independent_assembly/structures_3d_onecolumn.pdf` |
| `structure_determines_distribution/universal_nk.pdf` | `structure_determines_distribution/universal_nk_onecolumn.pdf` |

In every figure, thick translucent lines are exact results, from the recursion or a closed form. Thin dark dashed lines are large-N predictions or asymptotes. Color encodes the δ class: orange for 0, purple for 1, blue for 3/2, and navy for 5/2.

## Numerical checks

`code/check_formulas.py` compares the closed forms with the recursion for N up to 10^4 at α = 0.1. The closed forms are:

- chains: P_N = α / L_N^{(−1)}(−α);
- idealized rings: P_N = α B(N, α);
- rooted trees: P_N = (1 + α/N)^{−(N−1)}.

It also checks the rooted-tree high-yield threshold. The largest relative difference is 6 × 10^{−12}.

`code/check_constants.py` prints every constant quoted in the long paper:

| Quantity | Paper | Computed |
|---|---|---|
| Length scale in α = (L / x)^3 K_D[M] | x = 1.18 nm | 1.184 nm |
| Ladders: B | 1.61 α | 1.6119 α |
| Ladders: 𝒢(1) | 1.19 α | 1.1943 α |
| Wheels: U = α φ^3 / 2 | 2.12 α | 2.118 α |
| Wheels: H / U | 0.29 | 0.290 |
| Prisms: 𝓕(R²) | 0.105 α | 0.1046 α |
| Unrooted trees: 𝒬(R) | α / 2 | 0.5000 α |

It also gives the worked K_D bounds for L = 100 nm and L = 1 µm with f = 0.1.

## Code layout

| File | Role |
|---|---|
| `code/common.py` | Recursion, closed forms, structure weights Q_k, large-N predictions, plot style |
| `code/paper_common.py` | Helpers for the paper-width layouts (contours, temperature parametrization) |
| `code/prl.mplstyle` | Matplotlib style shared by all figures |
| `code/check_formulas.py` | Closed forms vs recursion |
| `code/check_constants.py` | Quoted constants |
| `code/structure_decides_fig1_exact_classes.py`, `code/structure_decides_fig2_delta_classes.py` | Letter figures |
| `code/size_independent_assembly_exact_cases.py`, `code/size_independent_assembly_figures.py` | Long-paper figures |
| `code/structure_determines_distribution_figures.py` | Companion-paper figures |
| `code/one_column_figures.py` | One-column versions of the multi-panel figures (`*_onecolumn.pdf`) |
| `code/make_all.py` | Runs everything |

## Software versions

The pinned versions are in `requirements.txt`: numpy 1.26.4, scipy 1.17.1, matplotlib 3.9.3, and mpmath 1.3.0. The figures in the submitted papers were produced with these versions. Regenerating them gives output that renders pixel-identical to the submitted figures.
