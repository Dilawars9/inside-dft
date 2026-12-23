# Numerical checkpoints

For a read-only replay use `python tools/replay.py --only 33`. It verifies every reaction and method against the published CSV. The [validation guide](../VALIDATION.md) covers the full collection.

[Chapters](../chapters/01-mathematical-foundations/README.md) · [Geometries](../molecules/README.md) · [Run locally](../README.md#run-locally)

Run `python tools/chapters.py --run --only M Q T 20 21 22 23 24 25 26 27 28 29 30 31 32 33` in a clean checkout to reproduce the saved calculations with PySCF 2.15.0. The command rewrites notebook outputs, figures and Markdown. Use `--check` instead of `--run` to check the saved exports without calculations.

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
| T01 · LiH at 1.60 Å, FCI/STO-3G | Signed dipole along Li to H in e bohr | −1.81741795 | 1e-6 |
| T02 · Water, RHF/6-31G orbitals, level 2 | PBE exchange slope in Eh per radian with positive x transition integral | −0.21994061 | 2e-6 |
| T03 · H₂, 1.4 bohr, cc-pVDZ, bias 0.3 | Electronic energy excluding nuclear repulsion in Eh | −1.96213436 | 1e-7 |
| T04 · H₂, 1.4 bohr, STO-3G, p = 0.2 | Minimum internal singlet energy in Eh | 2.10977209 | 1e-7 |
| T04 · Same H₂ after releasing p | Total molecular energy in Eh | −1.13727594 | 1e-7 |
| T05 · Water, 6-31G, LDA_X + LDA_C_PW_MOD, level 1 | Converged total energy in Eh at mixing fraction 0.4 | −75.81509748 | 1e-7 |
| T06 · He, FCI/cc-pVDZ | Interaction correlation in Eh | −0.0628883 | 2e-6 |
| T06 · H₂, 4 bohr, FCI/cc-pVDZ, level 3 | Integrated total hole at each of three anchors | −1 | 3e-5 |
| T07 · H₂ site model, 2.6 bohr, bias 0.12 Eh | Correlation energy at fixed site populations in Eh | −0.068491266 | 1e-8 |
| T08 · Scaled water, RHF/6-31G, level 2, γ = 2 | PBE exchange and correlation in Eh | −17.8692696 and −0.3610446 | 2e-6 |
| T09 · H₂ site model at 4 bohr | Size of the potential step in Eh | 0.62182004 | 1e-7 |
| T09 · F₂, PBE/aug-cc-pVDZ, 1.41193 Å, level 2 | Vertical ΔSCF gap and orbital gap in eV | 14.73268 and 3.53578 | 2e-3 |
| T10 · H, STO-3G, PBE, level 2 | Midpoint errors for charge and spin in eV per atom | −1.727514 and +1.498001 | 2e-5 |
| 20 · H₂ at 1.4 bohr, RHF/cc-pVDZ | LDA and Fock exchange on the same density in Eh | −0.56609005 and −0.65868577 | 2e-7 |
| 21 · O₂ at 1.20752 Å, ROHF/cc-pVDZ | VWN and original PW92 correlation in Eh | −1.11036828 and −1.10523006 | 2e-6 |
| 22 · Formaldehyde at 1.20 Å, BLYP/6-31G, level 1 | Total from Python callback in Eh | −114.43429270 | 2e-7 |
| 23 · CO at 1.13 Å, RHF/cc-pVDZ, level 2 | PW91 XC energy and contribution from H₁ in Eh | −13.84555215 and 0.000004771 | 2e-7 |
| 24 · Water dimer at 2.91 Å, RHF/6-31G*, level 2 | Counterpoise interaction on fixed orbitals in kcal/mol for PBE, revPBE, RPBE and PBEsol | −4.82854, −3.52175, −3.71989 and −5.53172 | 2e-4 |
| 25 · Distorted water, RHF/cc-pVDZ, level 2 | TPSS XC energy in Eh | −9.24714317 | 2e-7 |
| 26 · Acetylene, RHF/6-31G*, 65 shells and 590 directions | SCAN and rSCAN angular ranges in microhartree | 13.220 and 1.618 | 0.03 |
| 27 · LiF at 1.564 Å, PBE0/6-31G, level 1 | Relaxed total in Eh | −107.27993714 | 2e-7 |
| 28 · Ethylene, RHF/6-31G, level 1 | HSE06 total on RHF orbitals in Eh | −78.46705408 | 2e-6 |
| 29 · Ammonia, M06-2X/6-31G*, level 2 | Planar minus 0.38 Å height at fixed N–H in kcal/mol | 6.528316 | 2e-4 |
| 30 · (HF)₂ at 2.72 Å, fixed RHF/cc-pVDZ, own bases | ωB97X and ωB97X-V interactions in kcal/mol | −7.40935 and −7.35373 | 2e-4 |
| 31 · N₂ at 1.098 Å, B2PLYP/cc-pVDZ, two frozen cores | Reference and final total in Eh | −109.34162091 and −109.44566457 | 2e-7 |
| 32 · (HF)₂ at 2.72 Å, DSD-BLYP/2013 D3(BJ), cc-pVDZ | Own basis and counterpoise interactions in kcal/mol | −7.62448 and −4.68189 | 3e-4 |
| 33 · Eight reactions, 6-31G, level 2 | MAE in kcal/mol vs frozen-core CCSD(T), B2PLYP and SCAN | 5.3882 and 11.7608 | 5e-4 |

These are reproducibility targets for specific calculations. Experimental agreement requires a separate comparison. Inspect the units, occupation factors, grid and basis before tightening convergence. Compare degenerate spaces through their projectors. Individual vectors can change sign or rotate inside a degenerate pair.

## Reanalyze chapter 33

The [inputs](panel-33.json) contain 14 geometries, units, basis, charge, spin and eight products-minus-reactants vectors. The [CSV](reactions-33.csv) contains electronic reaction energies in kcal/mol including nuclear repulsion. Its first two numerical columns are CCSD and CCSD(T). All subsequent columns are predictions. Rounding to six decimal places can change the last digit of a recomputed score.

Run from the repository root after installing the project with `python -m pip install -e .`.

```python
import csv
import numpy as np
from insidedft.postscf import error_summary, paired_mae

with open("benchmarks/reactions-33.csv", encoding="utf-8") as f:
    header, *rows = csv.reader(f)
values = np.array([row[1:] for row in rows], dtype=float)
errors = values[:,2:] - values[:,1:2]
print(header[3:])
print(error_summary(errors))
print(np.percentile(paired_mae(errors,4,3),[2.5,50,97.5]))
```

The last line estimates the sensitivity of the B2PLYP minus SCAN MAE difference to resampling whole reaction rows. The shared species and the small 6-31G basis limit interpretation. The [full calculation](../chapters/10-benchmarking/33-functional-benchmarking.md) includes numerical controls and measures elapsed times again each run.
