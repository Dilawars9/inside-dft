# Numerical checkpoints

[Chapters](../chapters/01-mathematical-foundations/README.md) · [Geometries](../molecules/README.md) · [Run locally](../README.md#run-locally)

Run `python tools/chapters.py --run --only M` in a clean checkout to reproduce the saved calculations with PySCF 2.15.0. The command rewrites notebook outputs, figures and Markdown. Use `--check` instead of `--run` to check the saved exports without calculations.

| Calculation | Quantity | Reference | Suggested absolute tolerance |
|---|---|---:|---:|
| M01 · H₂O, fixed lengths | Nuclear repulsion in Eh | 9.18930395 | 1e-7 |
| M02 · H₂⁺, STO-3G, level 3 grid | Integrated density | 1.00000000 | 1e-5 |
| M03 · H₂, cc-pVDZ projected onto STO-3G | Lost squared norm | 0.002664337 | 2e-6 |
| M04 · H₂O, RHF/cc-pVDZ | Dipole magnitude in D | 2.05741225 | 2e-5 |
| M05 · Benzene, RHF/STO-3G | Lowest odd orbital energy in Eh | −0.4549714 | 1e-6 |
| M05 · Six-site Hückel ring | Derivative of occupied energy with respect to closing link in hopping units | −4/3 | 1e-8 |

These are reproducibility targets for specific calculations. Experimental agreement requires a separate comparison. Inspect the units, occupation factors, grid and basis before tightening convergence. Compare degenerate spaces through their projectors. Individual vectors can change sign or rotate inside a degenerate pair.
