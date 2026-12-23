# Molecular inputs

All XYZ coordinates use ångström. Pass charge and spin explicitly to PySCF. The files are reusable copies of the inputs constructed in the [mathematical foundations](../chapters/01-mathematical-foundations/README.md) and [quantum mechanics](../chapters/02-quantum-mechanics/README.md) notebooks.

| Geometry | Charge | PySCF spin | Interpretation |
|---|---:|---:|---|
| [Water](equilibrium/water.xyz) | 0 | 0 | Rounded [NIST equilibrium geometry](https://cccbdb.nist.gov/exp2x.asp?casno=7732185) in the M04, M06, T02 and T05 frame. M01 rotates the first bond onto x. |
| [H₂⁺](h2-plus.xyz) | 1 | 1 | M02, M07, Q01, Q03, Q06 and Q07 at 2 bohr |
| [H₂](h2.xyz) | 0 | 0 | M03 fixed 0.74 Å distance |
| [Benzene](benzene.xyz) | 0 | 0 | M05 regular hexagon with chosen bond lengths |
| [H₂, 1.4 bohr](h2-1p4-bohr.xyz) | 0 | 0 | M08, T03 and the first geometry in T04 |
| [Distorted water](water-distorted.xyz) | 0 | 0 | M09 symmetric stretch and bend reference at 1.10 Å and 115° |
| [LiH](lih.xyz) | 0 | 0 | M10, Q10 and T01 four-electron calculations at 1.60 Å |
| [LiH⁺](lih.xyz) | 1 | 1 | Q08 and Q09 use the same geometry with two alpha electrons and one beta electron |
| [HeH⁺](heh-plus.xyz) | 1 | 0 | Q02 singlet with 1.46 bohr separation |
| [O₂](o2-triplet.xyz) | 0 | 2 | Q05 high-spin triplet with [NIST bond length](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=1000) of 1.20752 Å |

Q04 constructs an H₂ curve at 81 evenly spaced separations from 0.5 to 3.7 bohr. Its D₂ calculation uses the same electronic curve with the deuteron reduced mass.

Q10 varies the LiH separation from 1.2 to 5.2 Å in steps of 0.2 Å with Li at the origin. Keep the neutral charge and singlet spin setting for the full scan.

T01 uses the same neutral LiH frame at 1.6, 2.4, 3.2, 4.0 and 5.2 Å. T03 changes the electronic potential of H₂ at 1.4 bohr with the basis fixed on the original two centres. T04 uses H₂ at 1.4, 2.6, 4.0 and 6.0 bohr, always centred at the origin.

From the repository root run the following in Python.

```python
from pyscf import gto
mol = gto.M(atom="molecules/h2-plus.xyz", unit="Angstrom",
            charge=1, spin=1, basis="sto-3g", verbose=0)
print(mol.nelectron, mol.energy_nuc())  # 1 electron, 0.5 Eh
```
