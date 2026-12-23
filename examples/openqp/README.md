# Inside the OpenQP spin-flip implementation

[Learning path](../../README.md#learning-path) · [Worked problems](../../STUDY.md) · [Papers](../../REFERENCES.md)

These input files work outside Jupyter. They follow the OpenQP 1.2.1 examples and use the geometries, state counts and settings of the corresponding chapters. Each notebook also generates its inputs directly.

## Run a calculation

With the environment from [local setup](../../README.md#run-locally) active, run from the repository root. Keep scratch and log files in a separate directory.

```bash
mkdir -p runs/lih
cp examples/openqp/15-lih-bhhlyp-m1.inp runs/lih/
cd runs/lih
export OMP_NUM_THREADS=1
openqp 15-lih-bhhlyp-m1.inp
```

Open `15-lih-bhhlyp-m1.log`. The first internal reference is the triplet used to generate orbitals. The response roots in this input target singlets. Match `S0` to the first returned target, then subtract it before comparing optical spacings. Here `m1` and `m3` denote target multiplicity. Both start from a triplet.

| Calculation | Input files | What to compare |
|---|---|---|
| [12](../../chapters/12-spin-flip-tda.md) | [LiH HF](12-lih-sf.inp), [water hybrid](12-water-sf.inp) | Exchange sign, negative roots, diagonal vs full spin Fock blocks |
| [14](../../chapters/14-mixed-reference.md) | Water [SF](14-water-sf.inp), [singlet](14-water-singlets.inp), [triplet](14-water-triplets.inp) | Common internal reference, different response spaces |
| [15](../../chapters/15-openqp-mrsf.md) | LiH [HF singlet](15-lih-hf-m1.inp), [HF triplet](15-lih-hf-m3.inp), [hybrid singlet](15-lih-bhhlyp-m1.inp), [hybrid triplet](15-lih-bhhlyp-m3.inp) | Separate the spin-pair coupling from the projected SF action |
| [15](../../chapters/15-openqp-mrsf.md) | Water [singlet](15-water-m1.inp), [triplet](15-water-m3.inp) | Check the same algebra with several closed orbitals |
| [17](../../chapters/17-mrsf-gradients.md) | [Water S₀ and S₁](17-water-grad.inp) | First H x derivative in Eh per bohr |
| [18](../../chapters/18-state-tracking.md) | [Distorted ethylene](18-ethylene-start.inp), [water couplings](18-water-nac.inp) | Initial gradients for the path, then a separate numerical coupling job |
| [19](../../chapters/19-soc-xas.md) | [Water SOC](19-water-soc.inp) | Real and imaginary terms, spin composition and sublevel splitting |
| [19](../../chapters/19-soc-xas.md) | HCN [core selection](19-hcn-core.inp), [relaxed reference](19-hcn-chp.inp), [ground state](19-hcn-ground.inp) | Hole weights, internal transition energies and common shift |

## Read the source beside the equations

Use the [versioned release](https://pypi.org/project/openqp/1.2.1/#files) or download the [exact source archive](https://files.pythonhosted.org/packages/97/24/1f964853a2dcd4375b3da5fc042ce33f7a79ec6ad597f1555bc412530bf7/openqp-1.2.1.tar.gz). Its SHA-256 is `d6ebd53bd2e62cbbda05c88bc28f8335d219030b2cf7b0aa2e1b368a1b902350`. The following paths are relative to the unpacked release. The Python wheel need not include the Fortran files.

| Question | Location | Inspection |
|---|---|---|
| Which solver receives the job? | `pyoqp/oqp/pyoqp.py`, `Runner.run` and `Runner.results`, then `pyoqp/oqp/library/single_point.py` | Follow reference and target dispatch separately. Inspect the input multiplicities before looking at output labels. |
| How is a collinear flip applied? | `source/modules/tdhf_sf_energy.F90` around lines 172 and 301–346 | Count the trial dimensions. Identify the AO transition and the two spin-dependent Fock actions. |
| Which channel carries charge-like terms? | `source/tdhf_mrsf_lib.F90` around lines 280–308 | Trace the Coulomb loop over components 1–4 and the exchange loop over 1–7. Compare the explicit channel product in 15. |
| Where are the spin partners? | Same file, `mrsfcbc`, `mrsfmntoia`, `mrsfesum` | Draw the path of a single CO coefficient through the crossed component and back to the MO vector. Track the normalized diagonal slot. |
| Where is the triplet sign? | `source/modules/tdhf_mrsf_energy.F90` around lines 540–595 | In the restricted branch follow the sign on the first six components, then the three optional pairing scales. |
| How does the orbital response enter? | `source/modules/tdhf_mrsf_z_vector.F90` and `tdhf_mrsf_gradient.F90` | Distinguish the orbital solve from derivative integral contractions. |
| Which quantity does the NAC job return? | `pyoqp/oqp/library/single_point.py`, `NAC.numerical_nac` and `nacme_wrapper` | Follow the plus and minus displacements, saved overlaps and row-minus-column energy multiplier. Check every displaced job. |
| Where does SOC enter? | `source/modules/soc_mrsf.F90` | Trace magnetic sublevels and the combination of one- and two-electron pieces. The supplied input uses Cartesian AOs. |
| Does `ixcore` remove every valence state? | `SinglePoint.ixcore_shift` and `source/modules/tdhf_mrsf_energy.F90` around line 441 | Both loops stop at the closed orbitals. Check the weights of the resulting roots before assigning an edge. |

## Reproducibility limits

These are fixed-geometry examples. Compare energies only at matched geometry, basis, integration grid and functional. A negative response energy can be a physical target below the high-spin reference. The higher-index root of one method need not represent the same state in another method. The HCN swap indices are specific to these inputs.

The ethylene coordinates come from `examples/OPT/C2H4_BHHLYP-MRSFTDDFT_MECI.inp`. The water and HCN examples follow `examples/SF-TDDFT`, `examples/MRSF-TDDFT` and `examples/XAS` in the release. Chapter 16 implements an independent correction audit. None of these inputs is an nc-CV-MRSF calculation.
