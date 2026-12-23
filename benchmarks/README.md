# Numerical checkpoints

[Chapters](../chapters/01-mathematical-foundations/README.md) · [Geometries](../molecules/README.md) · [Run locally](../README.md#run-locally)

Run `python tools/chapters.py --run --only M Q` in a clean checkout to reproduce the saved calculations with PySCF 2.15.0. The command rewrites notebook outputs, figures and Markdown. Use `--check` instead of `--run` to check the saved exports without calculations.

| Calculation | Quantity | Reference | Suggested absolute tolerance |
|---|---|---:|---:|
| M01 · H₂O, fixed lengths | Nuclear repulsion in Eh | 9.18930395 | 1e-7 |
| M02 · H₂⁺, STO-3G, level 3 grid | Integrated density | 1.00000000 | 1e-5 |
| M03 · H₂, cc-pVDZ projected onto STO-3G | Lost squared norm | 0.002664337 | 2e-6 |
| M04 · H₂O, RHF/cc-pVDZ | Dipole magnitude in D | 2.05741225 | 2e-5 |
| M05 · Benzene, RHF/STO-3G | Lowest odd orbital energy in Eh | −0.4549714 | 1e-6 |
| M05 · Six-site Hückel ring | Derivative of occupied energy with respect to closing link in hopping units | −4/3 | 1e-8 |
| M06 · H₂O, final H function mixed with δ = 10⁻⁷ | Lost occupancy after discarding the weakest direction | 0.36711330 | 2e-6 |
| M07 · H₂⁺ at 2 bohr, cc-pVDZ | Total energy in Eh | −0.60026467 | 1e-7 |
| M08 · H₂ at 1.4 bohr, RHF/cc-pVDZ | Density Laplacian at midpoint in bohr⁻⁵ | −1.3505688 | 2e-6 |
| M09 · H₂O, 1.10 Å and 115°, RHF/STO-3G | Full angular curvature in Eh per radian squared | 0.2254716 | 3e-6 |
| M10 · LiH, 1.60 Å, STO-3G | All-electron MP2 correlation energy in Eh | −0.01290409547 | 1e-8 |
| M10 · Same LiH, lowest orbital frozen | Frozen-core MP2 correlation energy in Eh | −0.01267587022 | 1e-8 |
| Q01 · H₂⁺, 2 bohr, cc-pVDZ | Right probability at equal mixing and zero phase | 0.92201768 | 2e-7 |
| Q02 · HeH⁺, 1.46 bohr, RHF/STO-3G | Sum of two nonexclusive squared overlaps | 1.42513203 | 2e-7 |
| Q03 · H₂⁺, 2 bohr, cc-pVDZ | Ground-state axial response in atomic units | 5.41160706 | 2e-6 |
| Q04 · Hydrogen, 60 bohr wall and 0.02 bohr step | Discrete 1s energy in Eh | −0.49995001 | 1e-7 |
| Q04 · H₂ and D₂ on one RHF/cc-pVDZ curve | First vibrational intervals in cm⁻¹ | 4377.66 and 3138.58 | 0.1 |
| Q05 · O₂, 1.20752 Å, ROHF/cc-pVDZ | Open-shell axial projections in units of ℏ | −1 and +1 | 1e-6 |
| Q06 · Helium, single product of screened 1s orbitals | Minimum energy in Eh at exponent 27/16 | −2.84765625 | 1e-9 |
| Q07 · H₂⁺, two unscaled Slater 1s functions | Minimizing separation in bohr | 2.49283041 | 1e-6 |
| Q07 · H₂⁺, cc-pVDZ at 2 bohr | Energy derivative in Eh per bohr | 0.00220297 | 1e-6 |
| Q08 · LiH⁺, ROHF/STO-3G at 1.60 Å | Integral of the same-spin exchange hole | −1 | 1e-5 |
| Q09 · LiH⁺, full CI/STO-3G at 1.60 Å | Total energy in Eh | −7.61415650 | 1e-7 |
| Q10 · LiH, full CI/STO-3G at 1.60 Å | Total energy in Eh | −7.88232438 | 1e-7 |
| Q10 · LiH, full CI/STO-3G at 5.20 Å | Second and third natural occupations in descending order | 1.036196 and 0.963689 | 1e-5 |

These are reproducibility targets for specific calculations. Experimental agreement requires a separate comparison. Inspect the units, occupation factors, grid and basis before tightening convergence. Compare degenerate spaces through their projectors. Individual vectors can change sign or rotate inside a degenerate pair.
