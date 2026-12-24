# Inside DFT

**From vectors and quantum mechanics to density functional theory and scientific implementation**

Measure the angle of water, build its density from molecular orbitals and turn a functional derivative into a matrix. Follow the equations into NumPy, PySCF and Libxc. Explore excited states and spin-flip methods with OpenQP, build double hybrids from orbital integrals and compare five functionals on eight balanced reactions.

[Start with vectors](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) · [Topic index](#learning-path) · [Choose a learning path](LEARNING.md) · [All notebooks](notebooks/README.md) · [Final four experiments](LEARNING.md#final-four-experiments) · [Run locally](#run-locally)

[Theory](THEORY.md) · [Notation](NOTATION.md) · [Glossary](GLOSSARY.md) · [Worked problems](STUDY.md) · [References](REFERENCES.md) · [BibTeX](REFERENCES.bib) · [Reproduce the calculations](VALIDATION.md)

![Benzene orbital energies, one orbital and six bond orders](chapters/01-mathematical-foundations/figures/M05-eigenvalues-and-eigenvectors-1.png)

**Try a prediction.** What happens to the two equal-energy pairs if you weaken one link in the benzene ring? [Change the coupling in M05](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.ipynb) or [read the derivation](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md).

## Learning path

Read the **full chapter** for the equations, code, results and plots in one page. Open a **notebook** to inspect the saved calculation. To experiment, choose **Open in Colab**, connect a fresh CPU runtime and select **Runtime → Run all**. PySCF is installed by the first cell when needed. Each notebook runs independently.

<!-- learning:start -->
**68 chapters available · 68 in the full learning plan**

| Part | Topic | Available |
|---|---|---|
| 01 | [Mathematical foundations](chapters/01-mathematical-foundations/README.md) | 10 of 10 |
| 02 | [Quantum mechanics](chapters/02-quantum-mechanics/README.md) | 10 of 10 |
| 03 | [Electronic structure](chapters/03-electronic-structure/README.md) | 5 of 5 |
| 04 | [DFT theory](chapters/04-dft-theory/README.md) | 10 of 10 |
| 05 | [Functional implementations](chapters/05-functional-implementations/README.md) | 6 of 6 |
| 06 | [Response and functional design](chapters/06-response-and-functional-design/README.md) | 3 of 3 |
| 07 | [Spin-flip and excited states](chapters/07-spin-flip-and-excited-states/README.md) | 10 of 10 |
| 08 | [Local and semilocal functionals](chapters/08-local-and-semilocal-functionals/README.md) | 7 of 7 |
| 09 | [Hybrid and double-hybrid functionals](chapters/09-hybrid-and-double-hybrid-functionals/README.md) | 6 of 6 |
| 10 | [Benchmarking](chapters/10-benchmarking/README.md) | 1 of 1 |

### Mathematical foundations

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [M01 · Vectors, lengths and inner products](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) | Begin here | Reconstruct water's angle and differentiate its nuclear repulsion. | [View](notebooks/01-mathematical-foundations/M01-vectors-and-inner-products.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M01-vectors-and-inner-products.ipynb) |
| [M02 · Complex numbers and phase](chapters/01-mathematical-foundations/M02-complex-numbers.md) | [M01](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) | Separate a global phase from interference in H₂⁺. | [View](notebooks/01-mathematical-foundations/M02-complex-numbers.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M02-complex-numbers.ipynb) |
| [M03 · Vector spaces, bases and projection](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) | [M01](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) [M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) | Quantify the lost norm of an H₂ orbital in a smaller basis. | [View](notebooks/01-mathematical-foundations/M03-vector-spaces-and-bases.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M03-vector-spaces-and-bases.ipynb) |
| [M04 · Matrices and operators](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) | [M03](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) | Rotate water and its occupied orbitals independently. | [View](notebooks/01-mathematical-foundations/M04-matrices-and-operators.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M04-matrices-and-operators.ipynb) |
| [M05 · Eigenvalues and eigenvectors](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) | [M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) | Derive benzene's π spectrum and compare with PySCF. | [View](notebooks/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.ipynb) |
| [M06 · Orthogonalization, QR and SVD](chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) | [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) | Implement QR and Jacobi SVD on nearly dependent water functions. | [View](notebooks/01-mathematical-foundations/M06-orthogonalization-and-svd.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M06-orthogonalization-and-svd.ipynb) |
| [M07 · Nonorthogonal eigenproblems](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) | [M06](chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) | Solve H₂⁺ in three bases and scan two potential curves. | [View](notebooks/01-mathematical-foundations/M07-nonorthogonal-spaces.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M07-nonorthogonal-spaces.ipynb) |
| [M08 · Differential and integral calculus](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) | [M01](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) [M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) | Normalize H 1s and verify the gradient and Laplacian of H₂. | [View](notebooks/01-mathematical-foundations/M08-multivariable-calculus.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M08-multivariable-calculus.ipynb) |
| [M09 · Gradients, Hessians and chain rules](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) | [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) [M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) | Transform the Hessian of water and test the missing curvature term. | [View](notebooks/01-mathematical-foundations/M09-gradients-and-hessians.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M09-gradients-and-hessians.ipynb) |
| [M10 · Tensor notation and contractions](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) | [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) | Transform LiH integrals and verify a spin-summed MP2 energy. | [View](notebooks/01-mathematical-foundations/M10-tensors-and-einsum.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M10-tensors-and-einsum.ipynb) |

### Quantum mechanics

[Ten interactive experiments](LEARNING.md#quantum-mechanics-experiments) · [Quantum mechanics index](chapters/02-quantum-mechanics/README.md)

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [Q01 · Wavefunctions and probability](chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) | [M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) [M07](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) [M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) | Derive hydrogen probabilities and follow a wave packet across H₂⁺. | [View](notebooks/02-quantum-mechanics/Q01-wavefunctions-and-probability.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q01-wavefunctions-and-probability.ipynb) |
| [Q02 · Hilbert spaces and bra–ket notation](chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) | [Q01](chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) [M03](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) | Build a dual basis and compare orbital projections in HeH⁺. | [View](notebooks/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.ipynb) |
| [Q03 · Operators and observables](chapters/02-quantum-mechanics/Q03-operators-and-observables.md) | [Q02](chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) | Measure energy, position uncertainty and axial response in H₂⁺. | [View](notebooks/02-quantum-mechanics/Q03-operators-and-observables.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q03-operators-and-observables.ipynb) |
| [Q04 · Schrödinger equation](chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) | [Q03](chapters/02-quantum-mechanics/Q03-operators-and-observables.md) [M09](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) | Recover hydrogen levels and predict the H₂ and D₂ vibrational spacings. | [View](notebooks/02-quantum-mechanics/Q04-schrodinger-equation.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q04-schrodinger-equation.ipynb) |
| [Q05 · Angular momentum and spin](chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) | [Q03](chapters/02-quantum-mechanics/Q03-operators-and-observables.md) [M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) | Resolve the p manifold, couple two spins and test triplet oxygen. | [View](notebooks/02-quantum-mechanics/Q05-angular-momentum-and-spin.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q05-angular-momentum-and-spin.ipynb) |
| [Q06 · Variational principle](chapters/02-quantum-mechanics/Q06-variational-principle.md) | [Q04](chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) | Optimize H and He trial functions and enlarge the orbital space for H₂⁺. | [View](notebooks/02-quantum-mechanics/Q06-variational-principle.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q06-variational-principle.ipynb) |
| [Q07 · Molecular Hamiltonian](chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) | [Q06](chapters/02-quantum-mechanics/Q06-variational-principle.md) | Derive two-centre H₂⁺ integrals and verify the force in a moving basis. | [View](notebooks/02-quantum-mechanics/Q07-molecular-hamiltonian.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q07-molecular-hamiltonian.ipynb) |
| [Q08 · Antisymmetry and determinants](chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) | [Q05](chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) [Q07](chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) | Build a three-electron LiH⁺ determinant and integrate its exchange hole. | [View](notebooks/02-quantum-mechanics/Q08-antisymmetry-and-determinants.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q08-antisymmetry-and-determinants.ipynb) |
| [Q09 · Slater–Condon rules](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) | [Q08](chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) | Rebuild all 8,100 LiH⁺ Hamiltonian entries and isolate exchange splitting. | [View](notebooks/02-quantum-mechanics/Q09-slater-condon-rules.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q09-slater-condon-rules.ipynb) |
| [Q10 · Reduced density matrices](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) | [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) | Recover both LiH density matrices and track natural occupations during dissociation. | [View](notebooks/02-quantum-mechanics/Q10-reduced-density-matrices.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q10-reduced-density-matrices.ipynb) |
<!-- learning:end -->

[Reusable Python](src/insidedft/README.md) · [Geometries](molecules/README.md) · [Benchmarks](benchmarks/README.md) · [Examples](examples/README.md) · [Research questions](research/README.md)

### Foundational learning

| Chapter | Read on GitHub | See all outputs | Run |
|---|---|---|---|
| **P01** · Molecular linear algebra and the AO metric | [Full chapter](chapters/P01-molecular-linear-algebra.md) | [Notebook](notebooks/P01-molecular-linear-algebra.ipynb) | [![Open P01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P01-molecular-linear-algebra.ipynb) |
| **P02** · The Hamiltonian, determinants and correlation | [Full chapter](chapters/P02-electrons-and-correlation.md) | [Notebook](notebooks/P02-electrons-and-correlation.ipynb) | [![Open P02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P02-electrons-and-correlation.ipynb) |
| **P03** · Gaussian integrals, libcint and density fitting | [Full chapter](chapters/P03-gaussian-integrals.md) | [Notebook](notebooks/P03-gaussian-integrals.ipynb) | [![Open P03 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P03-gaussian-integrals.ipynb) |
| **P04** · Hartree–Fock, DIIS and orbital stability | [Full chapter](chapters/P04-hartree-fock-scf.md) | [Notebook](notebooks/P04-hartree-fock-scf.ipynb) | [![Open P04 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P04-hartree-fock-scf.ipynb) |
| **P05** · Density functionals, self-interaction and gaps | [Full chapter](chapters/P05-foundations-of-dft.md) | [Notebook](notebooks/P05-foundations-of-dft.ipynb) | [![Open P05 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P05-foundations-of-dft.ipynb) |

<!-- theory:start -->
### DFT theory

[Ten interactive experiments](LEARNING.md#dft-theory-experiments) · [Theory index](chapters/04-dft-theory/README.md) · [Reusable code](src/insidedft/theory/__init__.py)

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [T01 · From wavefunction to density](chapters/04-dft-theory/T01-wavefunction-to-density.md) | [P02](chapters/P02-electrons-and-correlation.md) [Q10](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) | Remove electrons from the LiH CI state and recover its density and dipole. | [View](notebooks/04-dft-theory/T01-wavefunction-to-density.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T01-wavefunction-to-density.ipynb) |
| [T02 · Functional derivatives](chapters/04-dft-theory/T02-functional-derivatives.md) | [M09](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) [P05](chapters/P05-foundations-of-dft.md) | Rotate water orbitals to check PBE exchange against Libxc and finite differences. | [View](notebooks/04-dft-theory/T02-functional-derivatives.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T02-functional-derivatives.ipynb) |
| [T03 · Hohenberg–Kohn theorems](chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) | [T01](chapters/04-dft-theory/T01-wavefunction-to-density.md) | Test variational inequalities in H₂ and construct an invisible perturbation in a finite basis. | [View](notebooks/04-dft-theory/T03-hohenberg-kohn-theorems.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T03-hohenberg-kohn-theorems.ipynb) |
| [T04 · Levy–Lieb formulation](chapters/04-dft-theory/T04-levy-lieb-search.md) | [T03](chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) | Solve the singlet search for H₂ and recover a supporting potential. | [View](notebooks/04-dft-theory/T04-levy-lieb-search.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T04-levy-lieb-search.ipynb) |
| [T05 · Kohn–Sham theory](chapters/04-dft-theory/T05-kohn-sham-equations.md) | [T02](chapters/04-dft-theory/T02-functional-derivatives.md) [T04](chapters/04-dft-theory/T04-levy-lieb-search.md) | Build an LDA solver for water and diagnose unstable density mixing. | [View](notebooks/04-dft-theory/T05-kohn-sham-equations.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T05-kohn-sham-equations.ipynb) |
| [T06 · Exchange-correlation hole](chapters/04-dft-theory/T06-exchange-correlation-hole.md) | [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) | Integrate the conditional density in He and H₂ and resolve the missing electron. | [View](notebooks/04-dft-theory/T06-exchange-correlation-hole.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T06-exchange-correlation-hole.ipynb) |
| [T07 · Adiabatic connection](chapters/04-dft-theory/T07-adiabatic-connection.md) | [T06](chapters/04-dft-theory/T06-exchange-correlation-hole.md) | Invert a site potential for H₂ and integrate the interaction at fixed site populations. | [View](notebooks/04-dft-theory/T07-adiabatic-connection.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T07-adiabatic-connection.ipynb) |
| [T08 · Constraints and scaling](chapters/04-dft-theory/T08-density-scaling.md) | [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) | Scale water orbitals and grids independently and check PBE against exact scaling laws. | [View](notebooks/04-dft-theory/T08-density-scaling.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T08-density-scaling.ipynb) |
| [T09 · Derivative discontinuity](chapters/04-dft-theory/T09-derivative-discontinuity.md) | [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) | Recover a site-model step and compare three F₂ charge states with the neutral PBE gap. | [View](notebooks/04-dft-theory/T09-derivative-discontinuity.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T09-derivative-discontinuity.ipynb) |
| [T10 · Errors in DFT](chapters/04-dft-theory/T10-fractional-charge-and-spin.md) | [T08](chapters/04-dft-theory/T08-density-scaling.md) [T09](chapters/04-dft-theory/T09-derivative-discontinuity.md) | Predict H₂⁺ and H₂ dissociation limits from fractional occupations of atomic H. | [View](notebooks/04-dft-theory/T10-fractional-charge-and-spin.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T10-fractional-charge-and-spin.ipynb) |
<!-- theory:end -->

### Advanced learning

| Chapter | Read on GitHub | See all outputs | Run |
|---|---|---|---|
| **01** · From molecular orbitals to PBE and PBE0 | [Full chapter](chapters/01-density-to-pbe.md) | [Notebook](notebooks/01-density-to-pbe.ipynb) | [![Open 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-density-to-pbe.ipynb) |
| **02** · B3LYP and the Libxc interface | [Full chapter](chapters/02-b3lyp-and-libxc.md) | [Notebook](notebooks/02-b3lyp-and-libxc.ipynb) | [![Open 02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-b3lyp-and-libxc.ipynb) |
| **03** · Spin-polarized PBE and unrestricted Kohn–Sham theory | [Full chapter](chapters/03-spin-pbe.md) | [Notebook](notebooks/03-spin-pbe.ipynb) | [![Open 03 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/03-spin-pbe.ipynb) |
| **04** · Inside a meta-GGA with r²SCAN | [Full chapter](chapters/04-r2scan.md) | [Notebook](notebooks/04-r2scan.ipynb) | [![Open 04 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-r2scan.ipynb) |
| **05** · Range separation and CAM-B3LYP | [Full chapter](chapters/05-cam-b3lyp.md) | [Notebook](notebooks/05-cam-b3lyp.ipynb) | [![Open 05 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/05-cam-b3lyp.ipynb) |
| **06** · Nonlocal correlation and the VV10 pair integral | [Full chapter](chapters/06-vv10.md) | [Notebook](notebooks/06-vv10.ipynb) | [![Open 06 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/06-vv10.ipynb) |
| **07** · From the XC kernel to static polarizability | [Full chapter](chapters/07-xc-response.md) | [Notebook](notebooks/07-xc-response.ipynb) | [![Open 07 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/07-xc-response.ipynb) |
| **08** · From transition densities to molecular spectra | [Full chapter](chapters/08-tddft.md) | [Notebook](notebooks/08-tddft.ipynb) | [![Open 08 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-tddft.ipynb) |
| **09** · Design, fit and test a GGA | [Full chapter](chapters/09-functional-design.md) | [Notebook](notebooks/09-functional-design.ipynb) | [![Open 09 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-functional-design.ipynb) |

### Spin-flip learning · Chapters 10–19

**Start with [10](chapters/10-spin-algebra.md) for spin algebra, [12](chapters/12-spin-flip-tda.md) for a first SF calculation or [15](chapters/15-openqp-mrsf.md) for the OpenQP matrix.** Chapters 03, 07 and 08 provide the spin-DFT and response background. The notebooks include all molecular inputs. The [OpenQP source guide and input files](examples/openqp) are also available separately.

| Chapter | Read on GitHub | See all outputs | Run |
|---|---|---|---|
| **10** · From determinants to spin eigenfunctions | [Full chapter](chapters/10-spin-algebra.md) | [Notebook](notebooks/10-spin-algebra.ipynb) | [![Open 10 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-spin-algebra.ipynb) |
| **11** · Choosing and testing a high-spin reference | [Full chapter](chapters/11-triplet-reference.md) | [Notebook](notebooks/11-triplet-reference.ipynb) | [![Open 11 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/11-triplet-reference.ipynb) |
| **12** · Collinear spin-flip TDA from molecular integrals | [Full chapter](chapters/12-spin-flip-tda.md) | [Notebook](notebooks/12-spin-flip-tda.ipynb) | [![Open 12 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/12-spin-flip-tda.ipynb) |
| **13** · Noncollinear spin response and full SF-TDDFT | [Full chapter](chapters/13-transverse-kernel.md) | [Notebook](notebooks/13-transverse-kernel.ipynb) | [![Open 13 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/13-transverse-kernel.ipynb) |
| **14** · How two triplets build a mixed reference | [Full chapter](chapters/14-mixed-reference.md) | [Notebook](notebooks/14-mixed-reference.ipynb) | [![Open 14 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/14-mixed-reference.ipynb) |
| **15** · Rebuilding the OpenQP MRSF matrix | [Full chapter](chapters/15-openqp-mrsf.md) | [Notebook](notebooks/15-openqp-mrsf.ipynb) | [![Open 15 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/15-openqp-mrsf.ipynb) |
| **16** · Spin-complete closed–virtual response with a noncollinear kernel | [Full chapter](chapters/16-nc-cv-mrsf.md) | [Notebook](notebooks/16-nc-cv-mrsf.ipynb) | [![Open 16 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/16-nc-cv-mrsf.ipynb) |
| **17** · Relaxed MRSF gradients and the adjoint equation | [Full chapter](chapters/17-mrsf-gradients.md) | [Notebook](notebooks/17-mrsf-gradients.ipynb) | [![Open 17 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/17-mrsf-gradients.ipynb) |
| **18** · Tracking states toward a conical intersection | [Full chapter](chapters/18-state-tracking.md) | [Notebook](notebooks/18-state-tracking.ipynb) | [![Open 18 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/18-state-tracking.ipynb) |
| **19** · Spin–orbit coupling and core excitations | [Full chapter](chapters/19-soc-xas.md) | [Notebook](notebooks/19-soc-xas.ipynb) | [![Open 19 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/19-soc-xas.ipynb) |

[Advanced study guide and worked problems](STUDY.md) · [Python PBE implementation](examples/pbe.py) · [Native Libxc example](examples/libxc_b3lyp_point.c)

<!-- semilocal:start -->
### Local and semilocal functionals

[Interactive experiments](LEARNING.md#local-and-semilocal-experiments) · [Chapter index](chapters/08-local-and-semilocal-functionals/README.md) · [NumPy recipes](src/insidedft/semilocal/__init__.py)

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [20 · LDA exchange](chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) | [01](chapters/01-density-to-pbe.md) | Intersect two Fermi spheres, build the H₂ matrix and test one-electron self-interaction. | [View](notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb) |
| [21 · VWN and PW92](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) | [20](chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) | Recover both spin potentials for triplet O₂ with VWN, PW92 and modified PW92. | [View](notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb) |
| [22 · BLYP](chapters/08-local-and-semilocal-functionals/22-blyp.md) | [02](chapters/02-b3lyp-and-libxc.md) [21](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) | Install B88 and LYP as a Python callback and stretch the C–O bond in formaldehyde. | [View](notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb) |
| [23 · PW91](chapters/08-local-and-semilocal-functionals/23-pw91.md) | [21](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) | Build the PW91 matrix in CO and identify the contribution of the smaller correlation correction. | [View](notebooks/08-local-and-semilocal-functionals/23-pw91.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/23-pw91.ipynb) |
| [24 · revPBE, RPBE and PBEsol](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) | [01](chapters/01-density-to-pbe.md) [23](chapters/08-local-and-semilocal-functionals/23-pw91.md) | Compare enhancement curves and counterpoise-corrected water dimer energies. | [View](notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb) |
| [25 · TPSS](chapters/08-local-and-semilocal-functionals/25-tpss.md) | [04](chapters/04-r2scan.md) | Build the kinetic contribution to the water XC matrix and test it by orbital rotation. | [View](notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb) |
| [26 · SCAN and rSCAN](chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md) | [04](chapters/04-r2scan.md) [25](chapters/08-local-and-semilocal-functionals/25-tpss.md) | Rotate acetylene to separate angular scatter, radial bias and functional changes. | [View](notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb) |

### Hybrid and double-hybrid functionals

[Meta-GGA and hybrid experiments](LEARNING.md#meta-gga-and-hybrid-experiments) · [Chapter index](chapters/09-hybrid-and-double-hybrid-functionals/README.md) · [Reusable formulas](src/insidedft/metahybrid/__init__.py)

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [27 · PBE0](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | [01](chapters/01-density-to-pbe.md) [T07](chapters/04-dft-theory/T07-adiabatic-connection.md) | Solve the LiF hybrid equations and compare the relaxed energy with its tangent. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/27-pbe0.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/27-pbe0.ipynb) |
| [28 · HSE06](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) | [05](chapters/05-cam-b3lyp.md) [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Integrate a screened exchange hole and contract short-range exchange for ethylene. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/28-hse06.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/28-hse06.ipynb) |
| [29 · M06-2X](chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md) | [25](chapters/08-local-and-semilocal-functionals/25-tpss.md) [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Reconstruct both spin channels and the fitted exchange along ammonia inversion. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/29-m06-2x.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/29-m06-2x.ipynb) |
| [30 · ωB97X and ωB97X-V](chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) | [05](chapters/05-cam-b3lyp.md) [06](chapters/06-vv10.md) [28](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) | Separate the B97 refit from the VV10 interaction in the hydrogen fluoride dimer. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb) |
| [31 · B2PLYP](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) | [M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) [22](chapters/08-local-and-semilocal-functionals/22-blyp.md) [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Transform AO integrals, trace over spin and test doubles amplitudes along the N₂ stretch. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb) |
| [32 · DSD double hybrids](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) | [24](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) [30](chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) | Reconstruct DSD-BLYP/2013 with D3(BJ) and diagnose basis sharing and spin scaling. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb) |

### Benchmarking

[Final four experiments](LEARNING.md#final-four-experiments) · [Reaction inputs](benchmarks/panel-33.json) · [Saved energies](benchmarks/reactions-33.csv) · [Reusable calculations](src/insidedft/postscf/__init__.py)

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [33 · Functional benchmarking](chapters/10-benchmarking/33-functional-benchmarking.md) | [09](chapters/09-functional-design.md) [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) [32](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) | Build eight balanced reaction energies from 14 molecules, resample paired errors and inspect timing. | [View](notebooks/10-benchmarking/33-functional-benchmarking.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-benchmarking/33-functional-benchmarking.ipynb) |
<!-- semilocal:end -->

## Which calculation should I try first?

![Energy and wavefunction changes during H₂ dissociation](chapters/figures/P02-electrons-and-correlation-1.png)

Near dissociation, the UHF and full CI energies nearly coincide. The right panel shows the cost of breaking spin symmetry. Use [P02](chapters/P02-electrons-and-correlation.md) to reconstruct the many-electron solution and [P04](chapters/P04-hartree-fock-scf.md) to find a downhill rotation from a converged restricted determinant.

| Question | Try this calculation |
|---|---|
| How can orbitals change without changing a molecule's density? | [P01](chapters/P01-molecular-linear-algebra.md) · Rotate benzene orbitals and calculate the water dipole in two ways. |
| Does bond stretching always produce two equal occupations? | [P02](chapters/P02-electrons-and-correlation.md) · Compare the leading natural occupations of H₂ and LiH. |
| What does density fitting cost in energy and storage? | [P03](chapters/P03-gaussian-integrals.md) · Project the NH₃ density in the Coulomb metric and separate fitting and relaxation effects in benzene. |
| How do I know I have the right electronic solution? | [P04](chapters/P04-hartree-fock-scf.md) · Implement SCF, compare convergence, diagnose triplet O₂ and check stability. |
| Is the gap between orbitals an ionization energy minus an affinity? | [P05](chapters/P05-foundations-of-dft.md) · Compute three fluorine charge states and compare fixed-orbital charge sharing in H and H₂⁺. |

**Suggested background.** Start with elementary calculus, matrix multiplication and basic Python. P01 introduces the tensor notation used in the later calculations. For an implementation-first route, start with P03 and P04 and then follow the functionals below.

## 01 · How do four basis functions produce a density?

![Occupied and virtual molecular orbitals of H₂ beside the resulting density](chapters/figures/01-density-to-pbe-1.png)

At the bond midpoint, the four AO contributions add to an occupied orbital amplitude of 0.352403 in atomic units. Squaring the sum and multiplying by the occupation gives 0.248376 electrons per bohr³. The first empty orbital has a node at the midpoint. Why does the density remain finite?

In [lesson 1](chapters/01-density-to-pbe.md) you will

- Construct a contracted Gaussian and compute the density independently from orbitals and the AO density matrix.
- Derive the density gradient, kinetic energy density and LDA exchange potential.
- Implement PBE exchange and correlation with analytical derivatives, then integrate the GGA matrix.
- Build a small SCF loop from a core Hamiltonian guess, register a custom functional and extend it to PBE0.
- Test an off-diagonal matrix element with an independent finite difference.

## 02 · What does Libxc compute for a hybrid?

![Effect of changing exact exchange on water at fixed and relaxed orbitals](chapters/figures/02-b3lyp-and-libxc-1.png)

On the left, fixed and relaxed energies appear to coincide. The right panel resolves the energy difference in microhartree. The starting orbitals were optimized at 20% exact exchange. Why do the two energy curves have the same slope there?

In [lesson 2](chapters/02-b3lyp-and-libxc.md) you will

- Query the installed Libxc catalogue and compare its C interface with the PySCF wrapper.
- Implement Slater, B88, VWN and LYP formulas for unpolarized densities. Check the mixed derivative numerically.
- Reconstruct Libxc ID 402, add the nonlocal exchange matrix and compare three routes to the same SCF energy.
- Isolate the VWN parameterization, vary exact exchange, and inspect spin-resolved gradient invariants.
- Recover the derivative of the converged energy using two additional SCF calculations.

## 03–09 · From open shells to a fitted functional

![Transition energies and cumulative static response in formaldehyde](chapters/figures/08-tddft-1.png)

The lowest calculated singlet of formaldehyde is dark. In [chapter 08](chapters/08-tddft.md), test the reflection symmetry of its dominant orbital pair, compare the iterative and dense solutions and recover the static polarizability from all positive roots.

| Follow a question | Worked example and numerical check |
|---|---|
| [03 · What changes when spins differ?](chapters/03-spin-pbe.md) | Build both triplet O₂ PBE matrices. Rotate an occupied orbital and measure the error from omitting the mixed gradient. |
| [04 · How does a meta-GGA depend on orbitals?](chapters/04-r2scan.md) | Implement the r²SCAN exchange and its three derivatives. Run water and ethene with a custom exchange callback and native correlation. |
| [05 · How much exchange acts at a given distance?](chapters/05-cam-b3lyp.md) | Rebuild CAM-B3LYP on hydrogen fluoride. Test the screening derivative and compare vertical ionization estimates for ammonia. |
| [06 · Where is dispersion evaluated?](chapters/06-vv10.md) | Compute the water-dimer VV10 pair sums and their derivatives. Recover the long-range Ar₂ coefficient in a separate frozen-density experiment. |
| [07 · How does a molecule screen an electric field?](chapters/07-xc-response.md) | Derive the PBE kernel and solve CO response in two ways. Check dipole and energy differences and extend the matrix to PBE0. |
| [08 · Why can a converged solver miss a state?](chapters/08-tddft.md) | Build singlet and triplet matrices, locate a missing root and reconstruct oscillator strengths and a spectrum. |
| [09 · Does fitting help on new chemistry?](chapters/09-functional-design.md) | Compute CCSD(T) targets, fit a bounded GGA on three reactions, hold out two and check peroxide reduction in a second basis. |

**Suggested routes**

- **Study exact constraints** · Follow [T06–T10](chapters/04-dft-theory/README.md) to connect holes, coupling strength and scaling with gaps and fractional occupations.

- **Implement a functional** · Follow T02 → T05 → 01 → 20–24 for local and gradient approximations. For spin and higher derivatives, continue through 02 → 03 → 04 → 09. Use 07 before implementing the second derivatives in 09.
- **Build a hybrid meta-GGA** · Follow [25–29](LEARNING.md#meta-gga-and-hybrid-experiments) to combine kinetic terms, orbital exchange and spin-dependent fits.
- **Understand nonlocal terms** · Read P03 and 02, then compare the screened two-electron integrals of 05 with the two-grid-point kernels of 06.
- **Build a double hybrid** · Read M10 → Q09 → 22 → 27 → 31 → 32. Compare the spin sums and the basis correction before adding dispersion.
- **Test a functional** · Revisit [09](chapters/09-functional-design.md), then [benchmark the predictions](chapters/10-benchmarking/33-functional-benchmarking.md). The [CSV](benchmarks/reactions-33.csv) supports analysis without rerunning the molecular calculations.
- **Learn response theory** · Start with the density variation in 01, the spin channels in 03 and the hybrid in 02. Continue through 07 and 08.

The plotted spectra are calculated vertical transitions. The fitted functional is an exercise in validation. Chapter 09 reports where its errors grow. See [the worked problems](STUDY.md#advanced-worked-problems) for one follow-up question per new chapter.

## 10–19 · How does a spin flip change the accessible states?

![Two distorted ethylene singlet energies and the gap along gradient steps](chapters/figures/18-state-tracking-1.png)

- **10–11** · Resolve molecular FCI states by spin, quantify the space a single flip misses and test open-shell orbital gradients.
- **12–13** · Rebuild SF-TDA in AO and MO form, implement Davidson, integrate the LSDA and PBE transverse kernels and compare TDA with full response.
- **14–15** · Derive the mixed-reference combinations, then check the indexed matrix and all seven density channels against native OpenQP roots.
- **16** · Work through the ten equations of the nc-CV-MRSF preprint. A projected LiH Hamiltonian tests the block assembly. Native nc-CV-MRSF energies remain outside this comparison.
- **17–18** · Solve an adjoint system, check two gradients, approach a near-degeneracy and diagnose numerical coupling sensitivity. The path above does not establish a minimum on a crossing seam.
- **19** · Rebuild a complex spin–orbit Hamiltonian and identify HCN core excitations in ordinary and relaxed references.

## Run locally

M01 starts with arithmetic, angles and elementary Python. The later chapters use matrix multiplication, partial derivatives and molecular orbitals. Use a Python environment with PySCF wheels available. The commands below use a Unix shell.

```bash
git clone https://github.com/Dilawars9/inside-dft.git
cd inside-dft
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

For the full collection including spin-flip chapters use `python -m pip install -r requirements-spin.txt` instead of the base requirements command above. A fresh Python 3.12 environment is recommended. The notebooks install their chemistry dependencies in Colab. Chapter 13 also reads the checksum-verified PySCF-Forge 1.1.1 source archive from PyPI. See its first section for offline setup. OpenQP creates temporary job files in isolated directories. Chapter 18 runs multiple gradient and displaced-geometry jobs and takes longer than a single energy calculation.

Start with `notebooks/01-mathematical-foundations/M01-vectors-and-inner-products.ipynb` or open `notebooks/P01-molecular-linear-algebra.ipynb` and run the cells in order. For just the PBE calculation, run `python examples/pbe.py`. The optional C exercise in lesson 2 looks for a C compiler and Libxc headers and libraries inside the PySCF installation. The Python exercises work independently of that build.

For the reusable functions run `python -m pip install -e .`. The notebooks include their own function definitions so you can also run them without installing the project.

## Reference calculations

The [numerical checkpoints](benchmarks/README.md) give reference values and tolerances for M01–M10, Q01–Q10, T01–T10 and 20–33.

These are implementation checks at fixed geometries. Small basis sets and teaching grids make the examples practical on a CPU. Test basis convergence, the electronic state and the physical model before using them for a scientific prediction.

| Foundational result | Saved run |
|---|---:|
| P01 · H₂O RHF/cc-pVDZ dipole magnitude | 2.05845 D |
| P02 · LiH all-electron FCI/6-31G energy at 1.60 Å | −7.99835837 Eh |
| P03 · Benzene RHF/def2-SVP fitted minus conventional energy | +115.57 μEh |
| P04 · Triplet O₂ UHF/6-31G spin expectation | 2.03344 |
| P05 · F PBE/aug-cc-pVDZ ΔSCF gap | 14.0131 eV |

### Advanced calculations

| System | Method | Total energy / Eh |
|---|---|---:|
| H₂ at 0.74 Å | PBE | −1.161904374064 |
| H₂ at 0.74 Å | PBE0 | −1.163878465468 |
| H₂O at the geometry in lesson 2 | B3LYP, Libxc 402 | −76.384945273916 |
| Same H₂O | B3LYP with VWN5 | −76.347809486379 |

The four calculations above use 6-31G, grid level 2 and real closed-shell RKS. The foundations give their own geometries, bases and spin settings. All saved runs use PySCF 2.15.0 and Libxc 7.1.2. The original 14 used SciPy 1.13.1. Chapters 10–19 used NumPy 2.5.5 and SciPy 1.18.1 with OpenQP 1.2.1 or MCFun 0.3.0 where indicated. The foundations and 01–02 used NumPy 2.0.2. Chapters 03–09 used NumPy 1.26.4. Compare intermediate quantities with the tolerances in the notebooks. Last digits, orbital signs and iteration counts may vary.

### Additional numerical checks

Each value below is specific to the geometry, basis and numerical settings in its notebook. These checks do not establish experimental accuracy.

| Chapter | Quantity | Saved result |
|---|---|---:|
| 03 | Triplet O₂ UKS/PBE, cc-pVDZ | −150.19328100 Eh |
| 04 | Water r²SCAN, cc-pVDZ, level 2 | −76.38138781 Eh |
| 05 | Hydrogen fluoride CAM-B3LYP, cc-pVDZ | −100.40935871 Eh |
| 06 | Frozen Ar₂ model coefficient | 70.7712 Eh bohr⁶ |
| 07 | CO PBE longitudinal polarizability | 15.92276 bohr³ |
| 08 | Formaldehyde PBE0 lowest singlet, full response | 3.99347 eV |
| 09 | Peroxide reduction absolute errors, 6-31G(d), parent → fitted | 6.47 → 8.00 kcal/mol |
| 12 | Water SF/BHHLYP, 6-31G, first target spin expectation | 0.01725 |
| 13 | CH₂ full LSDA response, magnitude of the spin rotation energy | below 10⁻⁸ Eh |
| 15 | Largest absolute error of four reconstructed singlet roots on water | below 10⁻⁶ Eh |
| 16 | LiH active-space electronic FCI control | −8.87337647 Eh |
| 17 | Water S₀ derivative, first H x component | 0.019410 Eh/bohr |
| 18 | Ethylene singlet gap after six steps | 0.00235 eV |
| 19 | Water first triplet sublevel range | 0.26166 cm⁻¹ |

## Keep the chapters reproducible

Follow the [validation guide](VALIDATION.md) for tested Python 3.12 environments, the Chapter 08 solver comparison and automated checks. Run `python tools/replay.py --only 01 02 08` to verify the PBE, B3LYP and TDDFT examples without changing any saved files. For all chapters install the spin requirements and use `python tools/replay.py --all --report run.json`.

Edit the notebooks first. The [chapter builder](tools/chapters.py) extracts the text, Python cells, output streams and PNG figures. Run commands from the repository root.

```bash
python tools/build_navigation.py --check  # subject pages and roadmap
python tools/validate_links.py
python -m unittest discover -s tests
python tools/chapters.py --check  # verify that saved notebooks and chapters agree
python tools/chapters.py          # render the existing saved outputs
python tools/chapters.py --run --only P03  # run one chapter and regenerate its Markdown
python tools/chapters.py --run    # execute all notebooks and regenerate all chapters
```

The `--run` option executes notebook code. Running the entire collection includes the optional C example and the spin-flip dependencies. Review output before committing it. The [study guide](STUDY.md) includes the primary papers, software references and extensions for further study.

See [Contributing](CONTRIBUTING.md) for the publication checks and chapter naming conventions.

## Reuse and attribution

Original code uses MIT. Original teaching text and figures use CC BY 4.0. See [scope, attribution and third-party material](LICENSE.md).
