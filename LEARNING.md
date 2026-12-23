# Learning Inside DFT

[Home](README.md) · [Theory](THEORY.md) · [Notation](NOTATION.md) · [Glossary](GLOSSARY.md) · [Exercises](STUDY.md) · [Reading](REFERENCES.md)

**68 of 68 chapters available.** Each linked title opens the full lesson. View shows saved results. Colab starts an independent notebook. Select Runtime → Run all to activate the controls. All ten subject indexes are linked below.

## Choose a starting point

**Start with vectors**<br>
[M01](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) → [M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) → [M03](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) → [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) → [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) → [M06](chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) → [M07](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) → [M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) → [M09](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) → [M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) → [P01](chapters/P01-molecular-linear-algebra.md)<br>
Recover the electron count of water.

**Learn quantum mechanics**<br>
[Q01](chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) → [Q02](chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) → [Q03](chapters/02-quantum-mechanics/Q03-operators-and-observables.md) → [Q04](chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) → [Q05](chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) → [Q06](chapters/02-quantum-mechanics/Q06-variational-principle.md) → [Q07](chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) → [Q08](chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) → [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) → [Q10](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) → [P01](chapters/P01-molecular-linear-algebra.md) → [P02](chapters/P02-electrons-and-correlation.md)<br>
Follow a wavefunction from probability and spin to a correlated molecular density.

**Calculate a bond force**<br>
[M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) → [Q06](chapters/02-quantum-mechanics/Q06-variational-principle.md) → [Q07](chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) → [Q04](chapters/02-quantum-mechanics/Q04-schrodinger-equation.md)<br>
Vary the trial space at fixed geometry, then vary the geometry and keep the overlap derivative.

**Connect determinants to DFT**<br>
[Q05](chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) → [Q08](chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) → [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) → [Q10](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) → [P02](chapters/P02-electrons-and-correlation.md) → [P05](chapters/P05-foundations-of-dft.md) → [01](chapters/01-density-to-pbe.md)<br>
Build an antisymmetric state, recover the pair density and identify the information lost in the electron density.

**Learn DFT theory**<br>
[Q10](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) → [P05](chapters/P05-foundations-of-dft.md) → [T01](chapters/04-dft-theory/T01-wavefunction-to-density.md) → [T02](chapters/04-dft-theory/T02-functional-derivatives.md) → [T03](chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) → [T04](chapters/04-dft-theory/T04-levy-lieb-search.md) → [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) → [T06](chapters/04-dft-theory/T06-exchange-correlation-hole.md) → [T07](chapters/04-dft-theory/T07-adiabatic-connection.md) → [T08](chapters/04-dft-theory/T08-density-scaling.md) → [T09](chapters/04-dft-theory/T09-derivative-discontinuity.md) → [T10](chapters/04-dft-theory/T10-fractional-charge-and-spin.md) → [01](chapters/01-density-to-pbe.md)<br>
Build a Kohn–Sham solver and test its assumptions against interacting states and exact constraints.

**Explain the correlation energy**<br>
[Q08](chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) → [Q10](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) → [T04](chapters/04-dft-theory/T04-levy-lieb-search.md) → [T06](chapters/04-dft-theory/T06-exchange-correlation-hole.md) → [T07](chapters/04-dft-theory/T07-adiabatic-connection.md) → [T08](chapters/04-dft-theory/T08-density-scaling.md)<br>
Separate the physical interaction hole from the energy obtained by integrating the coupling strength.

**Understand molecular gaps and dissociation**<br>
[P02](chapters/P02-electrons-and-correlation.md) → [P05](chapters/P05-foundations-of-dft.md) → [T07](chapters/04-dft-theory/T07-adiabatic-connection.md) → [T09](chapters/04-dft-theory/T09-derivative-discontinuity.md) → [T10](chapters/04-dft-theory/T10-fractional-charge-and-spin.md)<br>
Use charged molecules and separated fragments to distinguish a potential step from errors in approximate energies.

**Recover a potential**<br>
[T01](chapters/04-dft-theory/T01-wavefunction-to-density.md) → [T03](chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) → [T04](chapters/04-dft-theory/T04-levy-lieb-search.md)<br>
Compare a potential that a basis cannot detect with one that selects a target density.

**Implement the orbital equations**<br>
[M07](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) → [P04](chapters/P04-hartree-fock-scf.md) → [T02](chapters/04-dft-theory/T02-functional-derivatives.md) → [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) → [01](chapters/01-density-to-pbe.md) → [02](chapters/02-b3lyp-and-libxc.md)<br>
Build an LDA matrix, extend the derivative to a GGA and inspect the hybrid operator.

**Connect a state to a property**<br>
[M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) → [M07](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) → [Q01](chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) → [Q02](chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) → [Q03](chapters/02-quantum-mechanics/Q03-operators-and-observables.md) → [07](chapters/07-xc-response.md)<br>
Use energy differences and transition integrals to calculate a response.

**Compare isotopes**<br>
[M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) → [M09](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) → [Q04](chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) → [P04](chapters/P04-hartree-fock-scf.md)<br>
Separate boundary errors, potential errors and nuclear mass effects.

**Understand the basis**<br>
[M03](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) → [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) → [M06](chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) → [M07](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) → [P01](chapters/P01-molecular-linear-algebra.md)<br>
Decide whether a small residual implies an accurate orbital.

**Build density derivatives**<br>
[M02](chapters/01-mathematical-foundations/M02-complex-numbers.md) → [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) → [M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) → [01](chapters/01-density-to-pbe.md) → [04](chapters/04-r2scan.md)<br>
Check a density gradient before entering the GGA and meta-GGA formulas.

**Distinguish two derivatives**<br>
[M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) → [M09](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) → [P04](chapters/P04-hartree-fock-scf.md) → [15](chapters/15-openqp-mrsf.md) → [17](chapters/17-mrsf-gradients.md)<br>
Separate spatial density derivatives from nuclear energy gradients.

**Read two-electron code**<br>
[M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) → [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) → [M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) → [P02](chapters/P02-electrons-and-correlation.md) → [P03](chapters/P03-gaussian-integrals.md) → [P04](chapters/P04-hartree-fock-scf.md)<br>
Identify the exchange permutation and reconstruct the energy.

**Build a functional**<br>
[P03](chapters/P03-gaussian-integrals.md) → [P04](chapters/P04-hartree-fock-scf.md) → [P05](chapters/P05-foundations-of-dft.md) → [01](chapters/01-density-to-pbe.md) → [02](chapters/02-b3lyp-and-libxc.md) → [03](chapters/03-spin-pbe.md) → [04](chapters/04-r2scan.md)<br>
Compare your potential with Libxc.

**Read functional source code**<br>
[T02](chapters/04-dft-theory/T02-functional-derivatives.md) → [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) → [01](chapters/01-density-to-pbe.md) → [20](chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) → [21](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) → [22](chapters/08-local-and-semilocal-functionals/22-blyp.md) → [23](chapters/08-local-and-semilocal-functionals/23-pw91.md) → [24](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md)<br>
Follow exchange and correlation from scalar formulas to Libxc, matrix elements and a working Python callback.

**Reconstruct double hybrids**<br>
[M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) → [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) → [22](chapters/08-local-and-semilocal-functionals/22-blyp.md) → [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) → [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) → [32](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md)<br>
Transform occupied–virtual integrals, sum opposite and same spins and keep dispersion separate.

**Study a hydrogen bond**<br>
[05](chapters/05-cam-b3lyp.md) → [06](chapters/06-vv10.md) → [24](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) → [28](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) → [30](chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) → [32](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md)<br>
Compare a density-pair kernel with atom-pair dispersion. Track the orbital and basis conventions.

**Compare five functionals**<br>
[09](chapters/09-functional-design.md) → [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) → [32](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) → [33](chapters/10-benchmarking/33-functional-benchmarking.md)<br>
Build balanced reaction energies, inspect paired errors and measure the cost of a complete calculation.

**Build a hybrid meta-GGA**<br>
[04](chapters/04-r2scan.md) → [25](chapters/08-local-and-semilocal-functionals/25-tpss.md) → [26](chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md) → [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) → [28](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) → [29](chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md)<br>
Derive the kinetic and Fock terms separately, distinguish global and screened exchange, then combine both derivatives for ammonia.

**Compare gradient approximations**<br>
[T08](chapters/04-dft-theory/T08-density-scaling.md) → [01](chapters/01-density-to-pbe.md) → [22](chapters/08-local-and-semilocal-functionals/22-blyp.md) → [23](chapters/08-local-and-semilocal-functionals/23-pw91.md) → [24](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) → [06](chapters/06-vv10.md)<br>
Separate changes of the formula from changes of the density. Check whether a small energy contribution affects the potential.

**Study exchange and dispersion**<br>
[01](chapters/01-density-to-pbe.md) → [02](chapters/02-b3lyp-and-libxc.md) → [05](chapters/05-cam-b3lyp.md) → [06](chapters/06-vv10.md) → [09](chapters/09-functional-design.md)<br>
Separate local and nonlocal terms.

**Follow a spin flip**<br>
[Q05](chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) → [P02](chapters/P02-electrons-and-correlation.md) → [03](chapters/03-spin-pbe.md) → [07](chapters/07-xc-response.md) → [08](chapters/08-tddft.md) → [10](chapters/10-spin-algebra.md) → [11](chapters/11-triplet-reference.md) → [12](chapters/12-spin-flip-tda.md) → [13](chapters/13-transverse-kernel.md) → [14](chapters/14-mixed-reference.md) → [15](chapters/15-openqp-mrsf.md) → [16](chapters/16-nc-cv-mrsf.md)<br>
Track the reference and spin blocks.

**Read a gradient or spectrum**<br>
[15](chapters/15-openqp-mrsf.md) → [17](chapters/17-mrsf-gradients.md) → [18](chapters/18-state-tracking.md) → [19](chapters/19-soc-xas.md)<br>
Check state identity before interpreting energies.

## Check your understanding after M05

Follow M06–M10 in order or choose a question below. Each notebook creates its own inputs.

| Question | Try this before reading the result |
|---|---|
| [M06](chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) · Can QR reconstruct an unreliable basis? | Compare the reconstruction and orthogonality errors, then inspect the second pass. |
| [M07](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) · Does a small residual certify the right equation? | Evaluate the same eigenvectors with and without the overlap matrix. |
| [M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) · What is missing from a bond-axis plot? | At the midpoint compare the axial second derivative with the full Laplacian. |
| [M09](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) · When is the projected Hessian incomplete? | Hold the O–H lengths fixed and compare two predictions at a 14° displacement. |
| [M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) · Can symmetry hide an exchange error? | Compare blocks (0,0) and (0,1), then repeat the energy sum with the core frozen. |

## Quantum mechanics experiments

Use the controls after running each notebook. Write down a prediction before moving the slider.

| Chapter | Change one quantity | What should survive? |
|---|---|---|
| [Q01](chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) | Advance an equal-weight superposition by half a period. | The two energy populations stay equal while the right-side probability changes. |
| [Q02](chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) | Switch from overlapping orbital tests to perpendicular alternatives. | The state is fixed. Only the exclusive alternatives must sum to one. |
| [Q03](chapters/02-quantum-mechanics/Q03-operators-and-observables.md) | Vary relative phase at fixed energy populations. | The position distribution changes while the energy spread is fixed. |
| [Q04](chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) | Switch H₂ to D₂ at the same vibrational index. | The electronic potential and node count are unchanged. The level spacing changes. |
| [Q05](chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) | Take the coupled-spin phase from 0° to 180°. | Total z projection remains zero while triplet becomes singlet. |
| [Q06](chapters/02-quantum-mechanics/Q06-variational-principle.md) | Set the He exponent to 2, then to 1.6875. | The more diffuse orbital lowers the energy even though the nuclear charge stays fixed. |
| [Q07](chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) | Move the protons through 2.49 bohr separation. | The nuclear and electronic forces cancel at the minimum of the two-function curve. |
| [Q08](chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) | Move the fixed alpha electron from Li towards H. | The same-spin conditional density vanishes at the moving anchor. The integrated exchange hole stays at −1. |
| [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) | Choose a new ket, then lower the magnitude cutoff by raising p. | More weak couplings can appear. Triple substitutions remain zero at every threshold. |
| [Q10](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) | Compare LiH at 1.6 and 5.2 Å. | Two natural occupations approach one each. The trace stays at four. |

## DFT theory experiments

Run the notebook in Colab, predict the result of one control change, then compare with the saved output.

| Chapter | Change one quantity | What to check |
|---|---|---|
| [T01](chapters/04-dft-theory/T01-wavefunction-to-density.md) | Stretch LiH from 1.6 to 5.2 Å. | Compare the correlated and restricted dipoles. Check the integrated charge before interpreting the bond line. |
| [T02](chapters/04-dft-theory/T02-functional-derivatives.md) | Turn off the gradient term and shrink the rotation step. | A persistent error reveals the missing part of the exchange derivative. |
| [T03](chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) | Reverse the sign of the bias on H₂. | The density reflects, the slope changes sign and the energy stays fixed. |
| [T04](chapters/04-dft-theory/T04-levy-lieb-search.md) | Change the half-occupation and read the phase curve. | For one density the phase changes the repulsion. The lower envelope gives the constrained minimum. |
| [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) | Raise the water mixing fraction from 0.4 to 1. | Compare the energy with both residuals and check whether the run actually converged. |
| [T06](chapters/04-dft-theory/T06-exchange-correlation-hole.md) | Place the reference electron at the left nucleus and stretch H₂. | The partner moves to the right while the exchange hole spans both centres. Check the full three-dimensional integrals. |
| [T07](chapters/04-dft-theory/T07-adiabatic-connection.md) | Select a bias of 0.12 hartree and reduce the coupling. | Compare the site populations with and without potential adjustment. Inspect the midpoint density separately. |
| [T08](chapters/04-dft-theory/T08-density-scaling.md) | Compress water by a factor of two. | The electron count stays fixed. Kinetic energy quadruples, exchange doubles and correlation follows a different law. |
| [T09](chapters/04-dft-theory/T09-derivative-discontinuity.md) | Switch from H₂ at 6 bohr to F₂ and move across the integer. | Identify which slopes follow the charged-state energies. Only the site model supplies an exact step here. |
| [T10](chapters/04-dft-theory/T10-fractional-charge-and-spin.md) | Compare HF, PBE and PBE0 at 24 and 48 bohr. | Predict both molecular limits by doubling the corresponding atomic midpoint errors. |

## Local and semilocal experiments

Start with one density and its derivatives, then test the full molecular calculation. Chapters 20–24 include all formulas needed by their own notebooks. Use the [NumPy implementations](src/insidedft/semilocal/__init__.py) for independent projects.

| Chapter | Try this | What to test |
|---|---|---|
| [20](chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) | Move the Fermi spheres to contact. Stretch H₂ separately. | Check the vanishing momentum overlap and the exchange residual of the frozen one-electron state. |
| [21](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) | Change the sign of the spin polarization. | The energy is even. The two potentials swap. Compare the spin cost on the O₂ grid. |
| [22](chapters/08-local-and-semilocal-functionals/22-blyp.md) | Select C–O distances on either side of 1.24 Å. | The B88 and LYP contributions can have nonzero slopes near a minimum of the sum of all terms. |
| [23](chapters/08-local-and-semilocal-functionals/23-pw91.md) | Move the gradient marker through 0.1 at fixed density. | The small correction peaks in magnitude. Remove it and check the orbital derivative. |
| [24](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) | Switch between revPBE and RPBE near 2.91 Å. | The exchange curves cross. The molecular ordering also depends on which gradients the dimer and fragments sample. |

## Meta-GGA and hybrid experiments

Read 25 and 26 after 04. For a direct route to 29, combine the kinetic matrix of 25 with the restricted Fock contraction of 27. The [reusable formulas](src/insidedft/metahybrid/__init__.py) also appear inside the notebooks. Every slider uses cached data or a small local calculation.

| Chapter | Experiment | How to interpret it |
|---|---|---|
| [25](chapters/08-local-and-semilocal-functionals/25-tpss.md) | Vary α at fixed s. Compare the orbital derivative with and without the kinetic matrix. | Matching the energy alone leaves the kinetic derivative untested. |
| [26](chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md) | Compare 35 and 65 radial shells at 302 directions. Toggle the correlation switch. | Read both the spread with rotation and the shift in the angular mean. |
| [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Move from 25% to either endpoint of the exchange scan. | A fixed determinant gives the tangent. The relaxed energy drops below it. |
| [28](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) | Compare zero screening, HSE06 and 0.6 inverse bohr. | The kernel weakens monotonically. The difference between two exchange energies can change sign. |
| [29](chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md) | Compare opposite heights and add the five contributions at the planar geometry. | Reflection tests symmetry. A second grid tests integration. The path keeps N–H distances fixed. |

## Final four experiments

Run 30 and 32 at 2.72 Å to compare the same nuclear geometry. Chapter 30 uses fixed RHF states. Chapter 32 optimizes a double-hybrid reference and tests ghost centers. For a like-for-like basis convention, select own fragment bases in 32. For the perturbation derivation, work through 31 first.

| Chapter | Change one thing | Check your reasoning |
|---|---|---|
| [30](chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) | Move from 2.72 to 3.2 Å. | Compare the refit residual with the VV10 contribution. Why does a shortcut work only at some distances? |
| [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) | Stretch N₂ from 1.098 to 2 Å. | Track excitation costs and the size of the doubles correction before interpreting the flatter curve. |
| [32](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) | Switch counterpoise on, then set the same-spin weight to zero. | Identify the term that changes sign and the term independent of the ghost basis. |
| [33](chapters/10-benchmarking/33-functional-benchmarking.md) | Change MAE to RMS and CCSD(T) to CCSD. | Separate the sensitivity of the runner-up from the stability of the lowest MAE. Inspect the worst reaction. |

**Finish with an independent report.** Use the [reaction inputs](benchmarks/panel-33.json) and [saved energies](benchmarks/reactions-33.csv) to reconstruct the errors. State the basis, reference, grid, metric and cost budget. Predict the effect of dropping one reaction before calculating it. See [reusable code](src/insidedft/postscf/__init__.py) and [numerical checkpoints](benchmarks/README.md).

## Find a subject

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

Use the background column to revisit a prerequisite. For local runs see [installation](README.md#run-locally). The spin series has extra dependencies. Chapter 18 runs multiple gradient jobs. M01–M10 use small CPU calculations. M09 runs a scan of 41 independent water geometries. Q04 builds an 81-point H₂ curve on CPU and reuses it for both isotopes. Q10 solves 21 small full configuration interaction problems once and reuses the results when the slider moves. T09 computes three fluorine charge states on two grids. T10 builds six H₂ geometries before activating its controls.

## 01 · Mathematical foundations

Build the algebra behind a molecular calculation. Start with arithmetic, angles and basic Python. Use the numerical results as checkpoints before moving to P01.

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

## 02 · Quantum mechanics

Follow one electron from position probabilities to energy measurements. Build a radial solver, compare H₂ with D₂ and connect angular momentum to the two open shells of O₂. Then vary a trial orbital, derive a molecular force and follow LiH⁺ from a Slater determinant to a complete Hamiltonian. Finish by recovering the density and energy of neutral LiH from its correlated wavefunction.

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

## 03 · Electronic structure

Move from a finite orbital expansion to an electronic structure solver. If you can already explain why an overlap matrix appears, begin with P02 or P03.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [P01 · Molecular linear algebra](chapters/P01-molecular-linear-algebra.md) | [M03](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) [M04](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) [M05](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) | Count electrons in water and rotate benzene orbitals. | [View](notebooks/P01-molecular-linear-algebra.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P01-molecular-linear-algebra.ipynb) |
| [P02 · Electrons and correlation](chapters/P02-electrons-and-correlation.md) | [P01](chapters/P01-molecular-linear-algebra.md) | Compare H₂ and LiH along dissociation. | [View](notebooks/P02-electrons-and-correlation.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P02-electrons-and-correlation.ipynb) |
| [P03 · Gaussian integrals](chapters/P03-gaussian-integrals.md) | [P01](chapters/P01-molecular-linear-algebra.md) | Trace a contracted integral to libcint. | [View](notebooks/P03-gaussian-integrals.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P03-gaussian-integrals.ipynb) |
| [P04 · Hartree–Fock and SCF](chapters/P04-hartree-fock-scf.md) | [P02](chapters/P02-electrons-and-correlation.md) [P03](chapters/P03-gaussian-integrals.md) | Diagnose an unstable solution. | [View](notebooks/P04-hartree-fock-scf.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P04-hartree-fock-scf.ipynb) |
| [P05 · Foundations of DFT](chapters/P05-foundations-of-dft.md) | [P04](chapters/P04-hartree-fock-scf.md) | Test self-interaction and fractional charge. | [View](notebooks/P05-foundations-of-dft.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P05-foundations-of-dft.ipynb) |

## 04 · DFT theory

Start with P05. Recover a molecular density from a correlated state and test the potential that differentiates an energy functional. Use H₂ to explore density–potential uniqueness and the constrained search. Then implement the Kohn–Sham equations for water. Continue with exchange and correlation holes, coupling strength and scaling. Finish by comparing orbital gaps, charged states and two dissociation errors.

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

## 05 · Functional implementations

Follow energy ingredients through derivatives, quadrature and matrix assembly. Start with 01 for semilocal exchange or 02 for the Libxc interface.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [01 · Density to PBE](chapters/01-density-to-pbe.md) | [P01](chapters/P01-molecular-linear-algebra.md) [P04](chapters/P04-hartree-fock-scf.md) [P05](chapters/P05-foundations-of-dft.md) | Build a grid potential and close the SCF loop. | [View](notebooks/01-density-to-pbe.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-density-to-pbe.ipynb) |
| [02 · B3LYP and Libxc](chapters/02-b3lyp-and-libxc.md) | [01](chapters/01-density-to-pbe.md) | Recover a hybrid's ingredients in Python and C. | [View](notebooks/02-b3lyp-and-libxc.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-b3lyp-and-libxc.ipynb) |
| [03 · Spin PBE](chapters/03-spin-pbe.md) | [01](chapters/01-density-to-pbe.md) | Resolve gradients for two spin channels. | [View](notebooks/03-spin-pbe.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/03-spin-pbe.ipynb) |
| [04 · r²SCAN](chapters/04-r2scan.md) | [01](chapters/01-density-to-pbe.md) | Track the kinetic energy density. | [View](notebooks/04-r2scan.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-r2scan.ipynb) |
| [05 · CAM-B3LYP](chapters/05-cam-b3lyp.md) | [02](chapters/02-b3lyp-and-libxc.md) | Split short- and long-range exchange. | [View](notebooks/05-cam-b3lyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/05-cam-b3lyp.ipynb) |
| [06 · VV10](chapters/06-vv10.md) | [01](chapters/01-density-to-pbe.md) | Examine a nonlocal pair energy. | [View](notebooks/06-vv10.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/06-vv10.ipynb) |

## 06 · Response and functional design

Perturb a density, compute a spectrum or fit parameters. For the design exercise reserve the test reactions before fitting.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [07 · Exchange-correlation response](chapters/07-xc-response.md) | [01](chapters/01-density-to-pbe.md) [03](chapters/03-spin-pbe.md) | Check a kernel by finite differences. | [View](notebooks/07-xc-response.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/07-xc-response.ipynb) |
| [08 · Time-dependent DFT](chapters/08-tddft.md) | [07](chapters/07-xc-response.md) | Compare TDA and full response. | [View](notebooks/08-tddft.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-tddft.ipynb) |
| [09 · Functional design](chapters/09-functional-design.md) | [01](chapters/01-density-to-pbe.md) | Evaluate held-out reaction errors. | [View](notebooks/09-functional-design.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-functional-design.ipynb) |

## 07 · Spin-flip and excited states

Use the spin environment in requirements-spin.txt. Follow the determinant labels before comparing roots. Treat the equation walk-through in 16 separately from a production implementation.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [10 · Spin algebra](chapters/10-spin-algebra.md) | [P02](chapters/P02-electrons-and-correlation.md) | Construct spin eigenfunctions. | [View](notebooks/10-spin-algebra.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-spin-algebra.ipynb) |
| [11 · Triplet references](chapters/11-triplet-reference.md) | [03](chapters/03-spin-pbe.md) [10](chapters/10-spin-algebra.md) | Track open shells under torsion. | [View](notebooks/11-triplet-reference.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/11-triplet-reference.ipynb) |
| [12 · Spin-flip TDA](chapters/12-spin-flip-tda.md) | [08](chapters/08-tddft.md) [11](chapters/11-triplet-reference.md) | Assemble a collinear response matrix. | [View](notebooks/12-spin-flip-tda.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/12-spin-flip-tda.ipynb) |
| [13 · Transverse response](chapters/13-transverse-kernel.md) | [07](chapters/07-xc-response.md) [12](chapters/12-spin-flip-tda.md) | Inspect backward amplitudes. | [View](notebooks/13-transverse-kernel.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/13-transverse-kernel.ipynb) |
| [14 · Mixed references](chapters/14-mixed-reference.md) | [10](chapters/10-spin-algebra.md) [12](chapters/12-spin-flip-tda.md) | Combine two triplet references. | [View](notebooks/14-mixed-reference.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/14-mixed-reference.ipynb) |
| [15 · OpenQP and MRSF](chapters/15-openqp-mrsf.md) | [14](chapters/14-mixed-reference.md) | Reconstruct the response matrix. | [View](notebooks/15-openqp-mrsf.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/15-openqp-mrsf.ipynb) |
| [16 · Noncollinear closed–virtual MRSF](chapters/16-nc-cv-mrsf.md) | [13](chapters/13-transverse-kernel.md) [15](chapters/15-openqp-mrsf.md) | Inspect response blocks and spin completion. | [View](notebooks/16-nc-cv-mrsf.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/16-nc-cv-mrsf.ipynb) |
| [17 · MRSF gradients](chapters/17-mrsf-gradients.md) | [15](chapters/15-openqp-mrsf.md) | Compare analytic and displaced results. | [View](notebooks/17-mrsf-gradients.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/17-mrsf-gradients.ipynb) |
| [18 · State tracking](chapters/18-state-tracking.md) | [17](chapters/17-mrsf-gradients.md) | Follow states near an intersection. | [View](notebooks/18-state-tracking.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/18-state-tracking.ipynb) |
| [19 · Spin–orbit coupling and XAS](chapters/19-soc-xas.md) | [15](chapters/15-openqp-mrsf.md) | Compare valence and core spectroscopy. | [View](notebooks/19-soc-xas.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/19-soc-xas.ipynb) |

## 08 · Local and semilocal functionals

Derive local exchange and spin correlation, implement BLYP inside PySCF and reconstruct the PW91 matrix. Compare four PBE variants on a common set of water dimer orbitals. Use kinetic density in water and test rotational invariance in acetylene. Chapters 20–26 use the base environment and can be read independently of the spin-flip series.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [20 · LDA exchange](chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) | [01](chapters/01-density-to-pbe.md) | Intersect two Fermi spheres, build the H₂ matrix and test one-electron self-interaction. | [View](notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb) |
| [21 · VWN and PW92](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) | [20](chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) | Recover both spin potentials for triplet O₂ with VWN, PW92 and modified PW92. | [View](notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb) |
| [22 · BLYP](chapters/08-local-and-semilocal-functionals/22-blyp.md) | [02](chapters/02-b3lyp-and-libxc.md) [21](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) | Install B88 and LYP as a Python callback and stretch the C–O bond in formaldehyde. | [View](notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb) |
| [23 · PW91](chapters/08-local-and-semilocal-functionals/23-pw91.md) | [21](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) | Build the PW91 matrix in CO and identify the contribution of the smaller correlation correction. | [View](notebooks/08-local-and-semilocal-functionals/23-pw91.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/23-pw91.ipynb) |
| [24 · revPBE, RPBE and PBEsol](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) | [01](chapters/01-density-to-pbe.md) [23](chapters/08-local-and-semilocal-functionals/23-pw91.md) | Compare enhancement curves and counterpoise-corrected water dimer energies. | [View](notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb) |
| [25 · TPSS](chapters/08-local-and-semilocal-functionals/25-tpss.md) | [04](chapters/04-r2scan.md) | Build the kinetic contribution to the water XC matrix and test it by orbital rotation. | [View](notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb) |
| [26 · SCAN and rSCAN](chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md) | [04](chapters/04-r2scan.md) [25](chapters/08-local-and-semilocal-functionals/25-tpss.md) | Rotate acetylene to separate angular scatter, radial bias and functional changes. | [View](notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb) |

## 09 · Hybrid and double-hybrid functionals

Trace where the electronic structure engine must supply exchange, nonlocal correlation or perturbation theory. Solve PBE0 for LiF, integrate the HSE06 exchange hole in ethylene and reconstruct the M06-2X inversion profile of ammonia. Compare two long-range hybrids, derive the doubles correction and isolate spin and dispersion terms in a hydrogen bond.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [27 · PBE0](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | [01](chapters/01-density-to-pbe.md) [T07](chapters/04-dft-theory/T07-adiabatic-connection.md) | Solve the LiF hybrid equations and compare the relaxed energy with its tangent. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/27-pbe0.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/27-pbe0.ipynb) |
| [28 · HSE06](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) | [05](chapters/05-cam-b3lyp.md) [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Integrate a screened exchange hole and contract short-range exchange for ethylene. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/28-hse06.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/28-hse06.ipynb) |
| [29 · M06-2X](chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md) | [25](chapters/08-local-and-semilocal-functionals/25-tpss.md) [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Reconstruct both spin channels and the fitted exchange along ammonia inversion. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/29-m06-2x.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/29-m06-2x.ipynb) |
| [30 · ωB97X and ωB97X-V](chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) | [05](chapters/05-cam-b3lyp.md) [06](chapters/06-vv10.md) [28](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) | Separate the B97 refit from the VV10 interaction in the hydrogen fluoride dimer. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb) |
| [31 · B2PLYP](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) | [M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) [22](chapters/08-local-and-semilocal-functionals/22-blyp.md) [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Transform AO integrals, trace over spin and test doubles amplitudes along the N₂ stretch. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb) |
| [32 · DSD double hybrids](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) | [24](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) [30](chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) | Reconstruct DSD-BLYP/2013 with D3(BJ) and diagnose basis sharing and spin scaling. | [View](notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb) |

## 10 · Benchmarking

Compare five functionals with fresh frozen-core CCSD(T) references. Measure cost, examine shared species and test how the ranking changes with the metric or reference.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [33 · Functional benchmarking](chapters/10-benchmarking/33-functional-benchmarking.md) | [09](chapters/09-functional-design.md) [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) [32](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) | Build eight balanced reaction energies from 14 molecules, resample paired errors and inspect timing. | [View](notebooks/10-benchmarking/33-functional-benchmarking.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-benchmarking/33-functional-benchmarking.ipynb) |
