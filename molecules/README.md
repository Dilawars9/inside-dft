# Molecular inputs

All XYZ coordinates use ångström. Pass charge and spin explicitly to PySCF. The files are reusable copies of the inputs constructed in the [mathematical foundations](../chapters/01-mathematical-foundations/README.md) notebooks.

| Geometry | Charge | PySCF spin | Interpretation |
|---|---:|---:|---|
| [Water](equilibrium/water.xyz) | 0 | 0 | Rounded [NIST equilibrium geometry](https://cccbdb.nist.gov/exp2x.asp?casno=7732185) in the M04 and M06 frame. M01 rotates the first bond onto x. |
| [H₂⁺](h2-plus.xyz) | 1 | 1 | M02 and M07 reference at a 2 bohr distance |
| [H₂](h2.xyz) | 0 | 0 | M03 fixed 0.74 Å distance |
| [Benzene](benzene.xyz) | 0 | 0 | M05 regular hexagon with chosen bond lengths |
| [H₂, 1.4 bohr](h2-1p4-bohr.xyz) | 0 | 0 | M08 density derivatives at fixed geometry |
| [Distorted water](water-distorted.xyz) | 0 | 0 | M09 symmetric stretch and bend reference at 1.10 Å and 115° |
| [LiH](lih.xyz) | 0 | 0 | M10 four-electron calculation at 1.60 Å |

From the repository root run the following in Python.

```python
from pyscf import gto
mol = gto.M(atom="molecules/h2-plus.xyz", unit="Angstrom",
            charge=1, spin=1, basis="sto-3g", verbose=0)
print(mol.nelectron, mol.energy_nuc())  # 1 electron, 0.5 Eh
```
