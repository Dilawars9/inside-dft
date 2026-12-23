# Molecular inputs

All XYZ coordinates use ångström. Pass charge and spin explicitly to PySCF. The files are reusable copies of the inputs constructed in the [mathematical foundations](../chapters/01-mathematical-foundations/README.md), [quantum mechanics](../chapters/02-quantum-mechanics/README.md), [DFT theory](../chapters/04-dft-theory/README.md) and [local and semilocal](../chapters/08-local-and-semilocal-functionals/README.md) notebooks.

| Geometry | Charge | PySCF spin | Interpretation |
|---|---:|---:|---|
| [Water](equilibrium/water.xyz) | 0 | 0 | Rounded [NIST equilibrium geometry](https://cccbdb.nist.gov/exp2x.asp?casno=7732185) in the M04, M06, T02, T05 and T08 frame. M01 rotates the first bond onto x. |
| [H₂⁺](h2-plus.xyz) | 1 | 1 | M02, M07, Q01, Q03, Q06 and Q07 at 2 bohr |
| [H₂](h2.xyz) | 0 | 0 | M03 fixed 0.74 Å distance |
| [Benzene](benzene.xyz) | 0 | 0 | M05 regular hexagon with chosen bond lengths |
| [H₂, 1.4 bohr](h2-1p4-bohr.xyz) | 0 | 0 | M08, T03, the first geometry in T04 and the reference in 20 |
| [Distorted water](water-distorted.xyz) | 0 | 0 | M09 symmetric stretch and bend reference at 1.10 Å and 115° |
| [LiH](lih.xyz) | 0 | 0 | M10, Q10 and T01 four-electron calculations at 1.60 Å |
| [LiH⁺](lih.xyz) | 1 | 1 | Q08 and Q09 use the same geometry with two alpha electrons and one beta electron |
| [HeH⁺](heh-plus.xyz) | 1 | 0 | Q02 singlet with 1.46 bohr separation |
| [O₂](o2-triplet.xyz) | 0 | 2 | Q05 and 21 high-spin triplet with [NIST bond length](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=1000) of 1.20752 Å |
| [F₂](f2.xyz) | 0 | 0 | T09 uses the [NIST equilibrium distance](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782414&Mask=1000) of 1.41193 Å |
| [F₂⁺ and F₂⁻](f2.xyz) | +1 or −1 | 1 | T09 vertical ionization and attachment at the neutral geometry |
| [Formaldehyde](formaldehyde.xyz) | 0 | 0 | Chapter 22 at 1.20 Å. Only the O coordinate changes in the scan. |
| [Carbon monoxide](co.xyz) | 0 | 0 | Chapter 23 at 1.13 Å |
| [Water dimer](water-dimer.xyz) | 0 | 0 | Chapters 06 and 24 at 2.91 Å. The donor occupies the first three rows. |
| [Acetylene](acetylene.xyz) | 0 | 0 | 26 at zero rotation |
| [Lithium fluoride](lif.xyz) | 0 | 0 | 27 at 1.564 Å |
| [Ethylene](ethylene.xyz) | 0 | 0 | 28 in the xy plane |
| [Ammonia](ammonia-inversion.xyz) | 0 | 0 | 29 at N height 0.38 Å |
| [Hydrogen fluoride dimer](hf-dimer.xyz) | 0 | 0 | 30 and 32 at F–F 2.72 Å with two rigid monomers |
| [Nitrogen](n2.xyz) | 0 | 0 | 31 and 33 at 1.098 Å |

The [benchmark input file](../benchmarks/panel-33.json) records all 14 geometries and eight balanced reaction vectors for 33. Follow its rounded coordinates to reproduce the saved panel.

25 uses [the distorted water geometry](water-distorted.xyz) from M09.

Q04 constructs an H₂ curve at 81 evenly spaced separations from 0.5 to 3.7 bohr. Its D₂ calculation uses the same electronic curve with the deuteron reduced mass.

Q10 varies the LiH separation from 1.2 to 5.2 Å in steps of 0.2 Å with Li at the origin. Keep the neutral charge and singlet spin setting for the full scan.

T01 uses the same neutral LiH frame at 1.6, 2.4, 3.2, 4.0 and 5.2 Å. T03 changes the electronic potential of H₂ at 1.4 bohr with the basis fixed on the original two centres. T04 uses H₂ at 1.4, 2.6, 4.0 and 6.0 bohr, always centred at the origin.

T06 and the H₂ model in T09 use the T04 distances. T07 uses 2.6 bohr. T08 scales every nuclear position and all Gaussian exponents together. T10 uses symmetric H₂ and H₂⁺ at 1.4, 3, 6, 12, 24 and 48 bohr. The isolated H and He references are at the origin.

Chapter 20 centres H₂ at the origin and samples 0.8 to 5.6 bohr in 0.3 bohr steps. Chapter 22 scans 1.08 to 1.44 Å in steps of 0.04 Å. In chapter 24 translate all three acceptor atoms together along z. For a monomer calculation add the prefix `ghost-` to the element symbols of the other water. Both monomers and the dimer use 36 basis functions.

From the repository root run the following in Python.

```python
from pyscf import gto
mol = gto.M(atom="molecules/h2-plus.xyz", unit="Angstrom",
            charge=1, spin=1, basis="sto-3g", verbose=0)
print(mol.nelectron, mol.energy_nuc())  # 1 electron, 0.5 Eh
```
