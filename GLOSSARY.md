# Glossary

[Notation](NOTATION.md) · [Theory](THEORY.md) · [Learning guide](LEARNING.md)

| Term | Meaning and where to try it |
|---|---|
| AO | An atomic orbital used as a basis function. Inspect carbon labels in [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md). |
| Basis | Independent functions spanning the chosen approximation space. Compare two spaces in [M03](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md). |
| Conjugation | Reverse the imaginary part. [M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) shows why this makes squared lengths nonnegative. |
| Degeneracy | Independent states share an eigenvalue. Compare projectors in [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md). |
| Density matrix | Orbital occupations expressed in a basis, used to form expectations in [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md). |
| Functional | A rule mapping a function to a number, such as an energy from a density. See [P05](chapters/P05-foundations-of-dft.md). |
| GGA | A generalized gradient approximation uses the local density and its gradient. See [PBE](chapters/01-density-to-pbe.md). |
| Gram matrix | All pairwise inner products of a list of vectors. The AO version is the overlap matrix in [P01](chapters/P01-molecular-linear-algebra.md). |
| Hermitian | Equal to its conjugate transpose. Its eigenvalues are real. See [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md). |
| Hybrid | An approximation including a fraction of orbital-dependent exact exchange. See [B3LYP](chapters/02-b3lyp-and-libxc.md). |
| Libxc | A library of density functional approximations and derivatives. Explore the [C example](examples/libxc_b3lyp_point.c). |
| MO | Molecular orbital, expressed by one column of coefficients in [P01](chapters/P01-molecular-linear-algebra.md). |
| MRSF | Mixed-reference spin-flip response, introduced in [14](chapters/14-mixed-reference.md). |
| Projection | The closest element of a chosen subspace in a specified norm. Start with a bond in [M01](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md). |
| SCF | Self-consistent field iteration updates the orbitals and the field they generate. See [P04](chapters/P04-hartree-fock-scf.md). |
| TDA | The Tamm–Dancoff approximation retains the excitation block of the response equations. See [08](chapters/08-tddft.md). |
| Unitary | A transformation whose adjoint is its inverse. Try rotating occupied orbitals in [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md). |
| XC | Exchange and correlation, the energy contribution beyond the other Kohn–Sham terms. See [Theory](THEORY.md). |
