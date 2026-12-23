# Molecular inputs

All XYZ coordinates use ångström. Pass charge and spin explicitly to PySCF. The files are reusable copies of the inputs constructed in the [mathematical foundations](../chapters/01-mathematical-foundations/README.md) and [quantum mechanics](../chapters/02-quantum-mechanics/README.md) notebooks.

| Geometry | Charge | PySCF spin | Interpretation |
|---|---:|---:|---|
| [Water](equilibrium/water.xyz) | 0 | 0 | Rounded [NIST equilibrium geometry](https://cccbdb.nist.gov/exp2x.asp?casno=7732185) in the M04 and M06 frame. M01 rotates the first bond onto x. |
| [H₂⁺](h2-plus.xyz) | 1 | 1 | M02, M07, Q01 and Q03 at 2 bohr |
| [H₂](h2.xyz) | 0 | 0 | M03 fixed 0.74 Å distance |
| [Benzene](benzene.xyz) | 0 | 0 | M05 regular hexagon with chosen bond lengths |
| [H₂, 1.4 bohr](h2-1p4-bohr.xyz) | 0 | 0 | M08 density derivatives at fixed geometry |
| [Distorted water](water-distorted.xyz) | 0 | 0 | M09 symmetric stretch and bend reference at 1.10 Å and 115° |
| [LiH](lih.xyz) | 0 | 0 | M10 four-electron calculation at 1.60 Å |
| [HeH⁺](heh-plus.xyz) | 1 | 0 | Q02 singlet with 1.46 bohr separation |
| [O₂](o2-triplet.xyz) | 0 | 2 | Q05 high-spin triplet with [NIST bond length](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=1000) of 1.20752 Å |

Q04 constructs an H₂ curve at 81 evenly spaced separations from 0.5 to 3.7 bohr. Its D₂ calculation uses the same electronic curve with the deuteron reduced mass.

From the repository root run the following in Python.

```python
from pyscf import gto
mol = gto.M(atom="molecules/h2-plus.xyz", unit="Angstrom",
            charge=1, spin=1, basis="sto-3g", verbose=0)
print(mol.nelectron, mol.energy_nuc())  # 1 electron, 0.5 Eh
```
