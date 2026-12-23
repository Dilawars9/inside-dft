# Molecular inputs

All XYZ coordinates use ångström. Pass charge and spin explicitly to PySCF. The files are reusable copies of the inputs constructed in the [mathematical foundations](../chapters/01-mathematical-foundations/README.md) notebooks.

| Geometry | Charge | PySCF spin | Interpretation |
|---|---:|---:|---|
| [Water](equilibrium/water.xyz) | 0 | 0 | Rounded [NIST equilibrium geometry](https://cccbdb.nist.gov/exp2x.asp?casno=7732185) in the M04 frame. M01 rotates the first bond onto x. |
| [H₂⁺](h2-plus.xyz) | 1 | 1 | M02 fixed 2 bohr distance |
| [H₂](h2.xyz) | 0 | 0 | M03 fixed 0.74 Å distance |
| [Benzene](benzene.xyz) | 0 | 0 | M05 regular hexagon with chosen bond lengths |

From the repository root run the following in Python.

```python
from pyscf import gto
mol = gto.M(atom="molecules/h2-plus.xyz", unit="Angstrom",
            charge=1, spin=1, basis="sto-3g", verbose=0)
print(mol.nelectron, mol.energy_nuc())  # 1 electron, 0.5 Eh
```
