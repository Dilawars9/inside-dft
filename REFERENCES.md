# Inside DFT · Reading guide

[Learning path](README.md#learning-path) · [Download BibTeX](https://raw.githubusercontent.com/Dilawars9/inside-dft/main/REFERENCES.bib) · [View bibliography](REFERENCES.bib)

Choose a section by the question you are working on. The references include books, experimental data, lecture notes and articles. Citation keys match the UTF-8 BibTeX file. The original article records use Crossref metadata.

## M01–M05 · Mathematical foundations

[Read the series](chapters/01-mathematical-foundations/README.md) · [Equation guide](THEORY.md) · [Notation](NOTATION.md)

- **M01 and M04** use the equilibrium O–H distance and angle in [NIST CCCBDB, water](https://cccbdb.nist.gov/exp2x.asp?casno=7732185) (`NIST_Water`). Check the H–H distance against the other two observables.
- **M01 and M03** apply the least-squares projection argument in [Strang, MIT 18.06 lecture 16](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/) (`Strang_2010`). Replace Cartesian coordinates by overlap integrals to see the same normal equations.
- **M02 and M04** use [Szabo and Ostlund, Modern Quantum Chemistry](https://store.doverpublications.com/products/9780486691862) (`Szabo_1996`) for complex inner products and one-electron expectation values. Continue to `Helgaker_2000` for basis and orbital transformations.
- **M03** compares contracted hydrogen bases. Inspect the primitives with the [Basis Set Exchange](https://www.basissetexchange.org/) and read the [database paper](https://doi.org/10.1021/acs.jcim.9b00725) (`Pritchard_2019`).
- **M05** follows the secular problem from ethylene to benzene. Compare the ring eigenvectors with [MIT 5.61, lecture 26](https://ocw.mit.edu/courses/5-61-physical-chemistry-fall-2017/0d3d7427e4180c2e1b59bb0c09827092_MIT5_61F17_lec26.pdf) (`MIT_Huckel`). The RHF spectrum is an independent computation at a specified ideal geometry.

## M06–M10 · From basis stability to four-index integrals

- **M06** derives one-sided Jacobi rotations and tests loss of orthogonality. Read [Strang on QR](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-17-orthogonal-matrices-and-gram-schmidt/) and compare the SVD experiment with [Lehtola's pivoted Cholesky treatment](https://doi.org/10.1063/1.5139948) (`Lehtola_2019`). The latter selects basis functions by a different method.
- **M07** connects [Löwdin's treatment of overlap](https://doi.org/10.1063/1.1747632) (`Lowdin_1950`) to [Roothaan's molecular orbital equations](https://doi.org/10.1103/RevModPhys.23.69) (`Roothaan_1951`). Identify which quantities in H₂⁺ still depend on the overlap when the density iteration disappears.
- **M08** starts with the [spherical volume element](https://openstax.org/books/calculus-volume-3/pages/5-5-triple-integrals-in-cylindrical-and-spherical-coordinates). Compare [Becke's molecular quadrature](https://doi.org/10.1063/1.454033) (`Becke_1988Grid`) with [PySCF's density derivative channels](https://pyscf.org/_modules/pyscf/dft/numint.html).
- **M09** uses the central differences generalized in [Fornberg's paper on finite-difference weights](https://doi.org/10.1090/S0025-5718-1988-0935077-0) (`Fornberg_1988`). Follow the analytic side in [PySCF's RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html).
- **M10** applies [Møller and Plesset's perturbation theory](https://doi.org/10.1103/PhysRev.46.618) (`Moller_1934`). Trace a block from [AO-to-MO transformation](https://pyscf.org/_modules/pyscf/ao2mo/incore.html) into the [MP2 kernel](https://pyscf.org/_modules/pyscf/mp/mp2.html).

## Q01–Q05 · Quantum mechanics

[Read the series](chapters/02-quantum-mechanics/README.md) · [Try the controls](LEARNING.md#quantum-mechanics-experiments) · [Check numerical results](benchmarks/README.md)

For a first reading use Griffiths and Schroeter, [Introduction to Quantum Mechanics](https://doi.org/10.1017/9781316995433) (`Griffiths_2018`). For an operator-based treatment use Sakurai and Napolitano, [Modern Quantum Mechanics](https://doi.org/10.1017/9781108587280) (`Sakurai_2020`).

- **Q01** connects [MIT 8.04's wavefunction discussion](https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/a512b3a45fd80afefa7640c366839191_MIT8_04S16_LecNotes5.pdf) to the half-space integral of a prepared H₂⁺ wave packet. Compare the moving density with fixed energy probabilities.
- **Q02** combines [Dirac notation](https://ocw.mit.edu/courses/8-05-quantum-physics-ii-fall-2013/resources/lecture-9-diracs-bra-and-ket-notation/) with [PySCF's orbital projection](https://pyscf.org/_modules/pyscf/scf/addons.html#project_mo_nr2nr). Use `Lowdin_1950` to relate the orthogonalized directions to the original AOs.
- **Q03** uses [MIT's notes on projection operators](https://ocw.mit.edu/courses/8-05-quantum-physics-ii-fall-2013/4de6d044fa9d7e5b8998c5f8ca984a42_MIT8_05F13_Chap_04.pdf) and the [PySCF integral interface](https://pyscf.org/_modules/pyscf/gto/moleintor.html). Compare a direct second moment with an inserted finite resolution of the identity.
- **Q04** derives the [radial equation](https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/d1dbe77bd49b6a2eab52401dba351f64_MIT8_04S16_LecNotes20_21.pdf) and uses mass ratios and unit conversions from SciPy. See [CODATA 2022](https://doi.org/10.1063/5.0279860) (`Mohr_2025`) and compare the harmonic prediction with the ground-state row of [NIST hydrogen](https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Mask=1000) (`NIST_H2`).
- **Q05** uses the ground-state term and 1.20752 Å equilibrium distance in [NIST oxygen](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=1000) (`NIST_O2`). Read the [MIT angular momentum notes](https://ocw.mit.edu/courses/8-05-quantum-physics-ii-fall-2013/e765f050b2fd50a9d87d2ae801e9c52f_MIT8_05F13_Chap_09.pdf) and inspect the [ROHF source](https://pyscf.org/_modules/pyscf/scf/rohf.html) before interpreting orbital projections and total spin.

## Q06–Q10 · From trial functions to the pair density

Read the [derivations](chapters/02-quantum-mechanics/README.md) alongside the [NumPy functions](src/insidedft/quantum/__init__.py). In Q08–Q10 keep a separate record of spin projection, determinant order and tensor index order.

- **Q06** uses [MIT 5.61 on helium](https://ocw.mit.edu/courses/5-61-physical-chemistry-fall-2017/a851bf63608742b9982e5866130276aa_DpNZ70Uam0M.pdf). Check which terms scale linearly with the exponent and which scale quadratically before optimizing.
- **Q07** starts with [Born and Oppenheimer](https://doi.org/10.1002/andp.19273892002) (`Born_Oppenheimer_1927`). Compare the nuclear kinetic terms left out of the clamped calculation with the overlap derivative retained by [PySCF's gradient implementation](https://pyscf.org/_modules/pyscf/grad/rhf.html).
- **Q08** connects [Slater's determinants](https://doi.org/10.1103/PhysRev.34.1293) (`Slater_1929`) to the spin blocks of [PySCF's ROHF density](https://pyscf.org/_modules/pyscf/scf/rohf.html). Derive the same-spin conditional density before integrating the hole.
- **Q09** pairs the [configuration interaction review by Sherrill and Schaefer](https://doi.org/10.1016/S0065-3276%2808%2960532-8) with [PySCF's string enumeration](https://pyscf.org/_modules/pyscf/fci/cistring.html). Match one column of the Hamiltonian in a common determinant order before comparing spectra.
- **Q10** uses [Löwdin's density matrices and natural spin orbitals](https://doi.org/10.1103/PhysRev.97.1474) (`Lowdin_1955`). Distinguish individual spin orbitals from the spin-summed spatial occupations in the [PySCF FCI solver](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html#make_rdm12).

## P01 and P02 · Orbitals and many-electron states

Use the first paper for the metric transformation and the book for determinant algebra, basis transformations and density matrices.

- **Löwdin (1950)** · [On the Non-Orthogonality Problem Connected with the Use of Atomic Wave Functions in the Theory of Molecules and Crystals](https://doi.org/10.1063/1.1747632) · `Lowdin_1950`
- **Helgaker, Jørgensen and Olsen (2000)** · [Molecular Electronic‐Structure Theory](https://doi.org/10.1002/9781119019572) · `Helgaker_2000`

## P03 · Integral evaluation and fitting

Follow Gaussian products through higher angular momenta. Keep the orbital basis and the auxiliary basis distinct when reading the last two papers.

- **Boys (1950)** · [Electronic wave functions - I. A general method of calculation for the stationary states of any molecular system](https://doi.org/10.1098/rspa.1950.0036) · `Boys_1950`
- **McMurchie and Davidson (1978)** · [One- and two-electron integrals over cartesian gaussian functions](https://doi.org/10.1016/0021-9991(78)90092-x) · `McMurchie_1978`
- **Dunning (1989)** · [Gaussian basis sets for use in correlated molecular calculations. I. The atoms boron through neon and hydrogen](https://doi.org/10.1063/1.456153) · `Dunning_1989`
- **Weigend (2006)** · [Accurate Coulomb-fitting basis sets for H to Rn](https://doi.org/10.1039/b515623h) · `Weigend_2006`

## P04 · Hartree–Fock and stability

Read the matrix and spin formulations first. Then distinguish accelerating convergence from testing a stationary solution.

- **Roothaan (1951)** · [New Developments in Molecular Orbital Theory](https://doi.org/10.1103/revmodphys.23.69) · `Roothaan_1951`
- **Pople and Nesbet (1954)** · [Self-Consistent Orbitals for Radicals](https://doi.org/10.1063/1.1740120) · `Pople_1954`
- **Pulay (1982)** · [Improved SCF convergence acceleration](https://doi.org/10.1002/jcc.540030413) · `Pulay_1982`
- **Seeger and Pople (1977)** · [Self-consistent molecular orbital methods. XVIII. Constraints and stability in Hartree–Fock theory](https://doi.org/10.1063/1.434318) · `Seeger_1977`

## P05 · Density functional theory

The first three papers give the variational constructions. The final two connect integer ground states, fractional particle number and errors of approximations.

- **Hohenberg and Kohn (1964)** · [Inhomogeneous Electron Gas](https://doi.org/10.1103/physrev.136.b864) · `Hohenberg_1964`
- **Kohn and Sham (1965)** · [Self-Consistent Equations Including Exchange and Correlation Effects](https://doi.org/10.1103/physrev.140.a1133) · `Kohn_1965`
- **Levy (1979)** · [Universal variational functionals of electron densities, first-order density matrices, and natural spin-orbitals and solution of the v-representability problem](https://doi.org/10.1073/pnas.76.12.6062) · `Levy_1979`
- **Perdew et al. (1982)** · [Density-Functional Theory for Fractional Particle Number: Derivative Discontinuities of the Energy](https://doi.org/10.1103/physrevlett.49.1691) · `Perdew_1982`
- **Cohen, Mori-Sánchez and Yang (2008)** · [Insights into Current Limitations of Density Functional Theory](https://doi.org/10.1126/science.1158722) · `Cohen_2008`

## T01–T05 · DFT theory

[Read the chapters](chapters/04-dft-theory/README.md) · [Try the controls](LEARNING.md#dft-theory-experiments) · [Download citation data](REFERENCES.bib)

- **T01** pairs [Löwdin on density matrices](https://doi.org/10.1103/PhysRev.97.1474) with [Becke on grid integration](https://doi.org/10.1063/1.454033). Follow a first-order density through [PySCF's CI code](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html#make_rdm1) and compare a molecular dipole with the grid moment.
- **T02** differentiates the exchange enhancement in [Perdew, Burke and Ernzerhof](https://doi.org/10.1103/PhysRevLett.77.3865) (`Perdew_1996`). Track the density and gradient partials from [Libxc](https://pyscf.org/_modules/pyscf/dft/libxc.html#eval_xc) to [PySCF's matrix assembly](https://pyscf.org/_modules/pyscf/dft/numint.html).
- **T03** starts with [Hohenberg and Kohn](https://doi.org/10.1103/PhysRev.136.B864) and uses [Penz et al.](https://doi.org/10.1021/acsphyschemau.2c00069) (`Penz_2023`) to separate the variational argument from assumptions about the continuum eigenfunction.
- **T04** compares [Levy's constrained search](https://doi.org/10.1073/pnas.76.12.6062) (`Levy_1979`) with [Lieb's convex formulation](https://doi.org/10.1002/qua.560240302) (`Lieb_1983`). Use the H₂ singlet example to identify which steps depend on inversion symmetry and the two-orbital space.
- **T05** combines [Kohn and Sham](https://doi.org/10.1103/PhysRev.140.A1133) with the [Perdew–Wang uniform-gas parameterization](https://doi.org/10.1103/PhysRevB.45.13244). The numerical checks explicitly select the modified constants through `LDA_C_PW_MOD`. Compare [RKS energy assembly](https://pyscf.org/_modules/pyscf/dft/rks.html) and [SCF iteration](https://pyscf.org/_modules/pyscf/scf/hf.html#kernel).

## T06–T10 · Holes, scaling, gaps and fractional occupations

[Experiment guide](LEARNING.md#dft-theory-experiments) · [Theory index](chapters/04-dft-theory/README.md) · [Cases and tolerances](benchmarks/README.md)

- **T06** uses the [pair density and its holes](https://dft.uci.edu/pubs/MB00.pdf) and [Baerends on dissociated hydrogen](https://doi.org/10.1103/PhysRevLett.87.133004) (`Baerends_2001`). Compare the sign of the correlation hole near each nucleus with the sign of its integrated Coulomb contribution.
- **T07** pairs [Harris and Jones](https://doi.org/10.1088/0305-4608/4/8/013) (`Harris_Jones_1974`) with the [Hubbard dimer study](https://doi.org/10.1088/0953-8984/27/39/393001) (`Carrascal_2015`). Use the latter for the site constraint. Our two-site calculation retains the full projected repulsion matrix.
- **T08** derives the scaling relations discussed by [Levy and Perdew](https://doi.org/10.1103/PhysRevA.32.2010) (`Levy_Perdew_1985`). Compare the reduced gradient in [PBE](https://doi.org/10.1103/PhysRevLett.77.3865) with the scale-dependent correlation radius.
- **T09** follows [integer-energy slopes](https://doi.org/10.1103/PhysRevLett.49.1691) and [Perdew and Levy on gaps](https://doi.org/10.1103/PhysRevLett.51.1884) (`Perdew_Levy_1983`). Use the [NIST fluorine constants](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782414&Mask=1000) (`NIST_F2`) for the neutral geometry. Compare [UKS](https://pyscf.org/_modules/pyscf/dft/uks.html) with the fixed-orbital calculation.
- **T10** connects [fractional-spin constancy](https://doi.org/10.1063/1.2987202) (`Cohen_Spin_2008`) to [the flat-plane condition](https://doi.org/10.1103/PhysRevLett.102.066403) (`MoriSanchez_2009`). Track both spin densities through [Libxc's PySCF interface](https://pyscf.org/_modules/pyscf/dft/libxc.html).

## 01 · Semilocal functionals and integration

Separate the numerical integration scheme from the uniform gas, gradient approximation and hybrid construction.

- **Becke (1988)** · [A multicenter numerical integration scheme for polyatomic molecules](https://doi.org/10.1063/1.454033) · `Becke_1988Grid`
- **Perdew and Wang (1992)** · [Accurate and simple analytic representation of the electron-gas correlation energy](https://doi.org/10.1103/physrevb.45.13244) · `Perdew_1992`
- **Perdew, Burke and Ernzerhof (1996)** · [Generalized Gradient Approximation Made Simple](https://doi.org/10.1103/physrevlett.77.3865) · `Perdew_1996`
- **Adamo and Barone (1999)** · [Toward reliable density functional methods without adjustable parameters: The PBE0 model](https://doi.org/10.1063/1.478522) · `Adamo_1999`

## 02 · Hybrid ingredients

Read the local correlation, exchange, gradient correlation and hybrid papers alongside the Libxc IDs in the chapter. The two 1988 Becke entries have different citation keys.

- **Vosko, Wilk and Nusair (1980)** · [Accurate spin-dependent electron liquid correlation energies for local spin density calculations: a critical analysis](https://doi.org/10.1139/p80-159) · `Vosko_1980`
- **Becke (1988)** · [Density-functional exchange-energy approximation with correct asymptotic behavior](https://doi.org/10.1103/physreva.38.3098) · `Becke_1988Exchange`
- **Lee, Yang and Parr (1988)** · [Development of the Colle-Salvetti correlation-energy formula into a functional of the electron density](https://doi.org/10.1103/physrevb.37.785) · `Lee_1988`
- **Becke (1993)** · [Density-functional thermochemistry. III. The role of exact exchange](https://doi.org/10.1063/1.464913) · `Becke_1993`
- **Stephens et al. (1994)** · [Ab Initio Calculation of Vibrational Absorption and Circular Dichroism Spectra Using Density Functional Force Fields](https://doi.org/10.1021/j100096a001) · `Stephens_1994`

## 03 · Open-shell GGA

Read the spin dependence of the uniform gas in [Perdew and Wang](https://doi.org/10.1103/PhysRevB.45.13244), then the gradient corrections in [PBE](https://doi.org/10.1103/PhysRevLett.77.3865). Compare the three sigma channels with the polarized array layout in the [Libxc manual](https://libxc.gitlab.io/manual/).


## 04 · From SCAN to r²SCAN

Compare the iso-orbital indicator and the interpolation around unity. Read the correction alongside the original paper.

- **Sun et al. (2015)** · [Strongly Constrained and Appropriately Normed Semilocal Density Functional](https://doi.org/10.1103/physrevlett.115.036402) · `Sun_2015SCAN`
- **Furness et al. (2020)** · [Accurate and Numerically Efficient r²SCAN Meta-Generalized Gradient Approximation](https://doi.org/10.1021/acs.jpclett.0c02405) · `Furness_2020`
- **Furness et al. (2020)** · [Correction to “Accurate and Numerically Efficient r²SCAN Meta-Generalized Gradient Approximation”](https://doi.org/10.1021/acs.jpclett.0c03077) · `Furness_2020Correction`

## 05 · Screened exchange

Start with the short-range exchange model, then identify both exact exchange fractions and the complementary semilocal coefficients.

- **Iikura et al. (2001)** · [A long-range correction scheme for generalized-gradient-approximation exchange functionals](https://doi.org/10.1063/1.1383587) · `Iikura_2001`
- **Yanai et al. (2004)** · [A new hybrid exchange–correlation functional using the Coulomb-attenuating method (CAM-B3LYP)](https://doi.org/10.1016/j.cplett.2004.06.011) · `Yanai_2004`

## 06 · Nonlocal correlation

Follow the two-point energy through the pair derivative. The [open paper](https://arxiv.org/abs/1009.1421) also gives the homogeneous limit.

- **Vydrov and Van Voorhis (2010)** · [Nonlocal van der Waals density functional: The simpler the better](https://doi.org/10.1063/1.3521275) · `Vydrov_2010`

## 07 and 08 · Response and excited states

Read the time-dependent foundation, then the adiabatic matrix formulation and TDA. The final paper explains the singular-value decomposition of the transition matrix.

- **Runge and Gross (1984)** · [Density-Functional Theory for Time-Dependent Systems](https://doi.org/10.1103/physrevlett.52.997) · `Runge_1984`
- **Bauernschmitt and Ahlrichs (1996)** · [Treatment of electronic excitations within the adiabatic approximation of time dependent density functional theory](https://doi.org/10.1016/0009-2614%2896%2900440-x) · `Bauernschmitt_1996`
- **Hirata and Head-Gordon (1999)** · [Time-dependent density functional theory within the Tamm–Dancoff approximation](https://doi.org/10.1016/s0009-2614%2899%2901149-5) · `Hirata_1999`
- **Martin (2003)** · [Natural transition orbitals](https://doi.org/10.1063/1.1558471) · `Martin_2003`

## 09 · Building and testing a functional

Compare the actual gradient expansion choices in PBE and PBEsol with the educational deformation in this chapter. The triples correction supplies a fixed-basis comparator.

- **Perdew et al. (2008)** · [Restoring the Density-Gradient Expansion for Exchange in Solids and Surfaces](https://doi.org/10.1103/physrevlett.100.136406) · `Perdew_2008`
- **Raghavachari et al. (1989)** · [A fifth-order perturbation comparison of electron correlation theories](https://doi.org/10.1016/s0009-2614%2889%2987395-6) · `Raghavachari_1989`

## Software · PySCF, libcint and Libxc

PySCF organizes the calculation. The two native libraries evaluate Gaussian integrals and exchange–correlation expressions, respectively.

- **Sun et al. (2020)** · [Recent developments in the PySCF program package](https://doi.org/10.1063/5.0006074) · `Sun_2020`
- **Sun (2015)** · [Libcint: An efficient general integral library for Gaussian basis functions](https://doi.org/10.1002/jcc.23981) · `Sun_2015`
- **Lehtola et al. (2018)** · [Recent developments in Libxc — A comprehensive library of functionals for density functional theory](https://doi.org/10.1016/j.softx.2017.11.002) · `Lehtola_2018`

## Interfaces to keep open

[PySCF SCF guide](https://pyscf.org/user/scf.html) · [PySCF FCI conventions](https://pyscf.org/pyscf_api_docs/pyscf.fci.html) · [PySCF DFT guide](https://pyscf.org/user/dft.html) · [Libxc manual](https://libxc.gitlab.io/manual/) · [Libxc catalogue](https://libxc.gitlab.io/functionals/) · [libcint source](https://github.com/sunqm/libcint)

The chapters link to [a fixed PySCF source snapshot](https://github.com/Dilawars9/pyscf/tree/deb0662d4922243b18744aaf6d36564fe1ee5698) to make line references stable. The numerical examples use the PySCF 2.15.0 CPU package. Geometry and basis choices in the worked examples are specified in the notebooks. The computed numbers are internal checks, not experimental observations.

## Source tour for chapters 03–09

For the Python side, follow [PySCF numerical integration](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py) through [the XC wrapper](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py) and [the C bridge](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/lib/dft/libxc_itrf.c). The notebooks query the installed implementation and link to exact files in both source trees.

For Libxc 7.1.2, look first at [the mathematical definitions](https://gitlab.com/libxc/libxc/-/tree/7.1.2/maple), then [the C records and evaluation routines](https://gitlab.com/libxc/libxc/-/tree/7.1.2/src). Chapter 05 traces a mixture and chapter 06 shows which part of VV10 is evaluated by PySCF. For response, keep the [PySCF TDDFT guide](https://pyscf.org/user/tddft.html) open. Chapter 09 uses the [coupled-cluster interface](https://pyscf.org/user/cc.html).

## 10–12 · Spin algebra, open shells and spin-flip TDA

- [Sherrill and Schaefer, configuration interaction](https://doi.org/10.1016/S0065-3276(08)60532-8) · `Sherrill_1999`. Read the determinant selection rules alongside the explicit creation and annihilation operators in 10.
- [Pople and Nesbet, unrestricted orbitals](https://doi.org/10.1063/1.1740120) · Compare the two occupied subspaces in 11.
- [Shao, Head-Gordon and Krylov, spin-flip TDDFT](https://doi.org/10.1063/1.1545679) · `Shao_2003`. Follow the construction of the target states from a high-spin determinant.
- [Davidson, iterative diagonalization](https://doi.org/10.1016/0021-9991(75)90065-0) · `Davidson_1975`. Compare the correction equation with the residual history in 12.

## 13–16 · Transverse response and spin completeness

- [Li et al., multicollinear spin-flip TDDFT](https://doi.org/10.1021/acs.jctc.3c00059) · `Li_2023`. Work through the projected-spin quadrature before comparing [MCFun 0.3.0](https://pypi.org/project/mcfun/0.3.0/) and [PySCF-Forge 1.1.1](https://pypi.org/project/pyscf-forge/1.1.1/#files). In `pyscf/sftda` follow `numint2c_sftd.py`, `uhf_sf.get_ab_sf` and `uks_sf.CasidaTDDFT` in that order.
- [Lee et al., the mixed-reference construction](https://doi.org/10.1063/1.5044202) · `Lee_2018`. Contrast the density average with coherent response combinations.
- [Mironov et al., OpenQP](https://doi.org/10.1021/acs.jctc.4c01117) · `Mironov_2024`. Pair with the [versioned source guide and inputs](examples/openqp/README.md) and the [SF](https://open-quantum-platform.github.io/openqp-docs/workflows/sf-tddft/) and [MRSF](https://open-quantum-platform.github.io/openqp-docs/workflows/mrsf-tddft/) workflows.
- [Lashkaripour, Mazaherifar and Choi, nc-CV-MRSF-TDDFT](https://doi.org/10.26434/chemrxiv.15012024/v1) · `Lashkaripour_2026`. This is a versioned ChemRxiv preprint. Compare Eqs. (1)–(10) and Table 1 with 16. The molecular control blocks check the algebra independently of the inherited response.

## 17–19 · Derivatives, intersections and spectroscopy

- [Lee et al., analytic MRSF gradients](https://doi.org/10.1063/1.5086895) · `Lee_2019Grad`. Identify the orbital relaxation terms before studying the water displacement.
- [Lee et al., conical intersection benchmarks](https://doi.org/10.1021/acs.jpca.9b06142) · `Lee_2019CI`. Compare seam optimization with the constrained objective in 18.
- [Komarov et al., relativistic MRSF](https://doi.org/10.1021/acs.jctc.2c01036) · `Komarov_2023`. Pay attention to the complex amplitudes and spin projections.
- [Park et al., X-ray absorption](https://doi.org/10.1021/acs.jctc.2c00746) · `Park_2022`. Separate the effect of core-hole relaxation from changing the energy zero.

## 20–24 · Local and semilocal functionals

- **20.** [Dirac (1930)](https://doi.org/10.1017/S0305004100016108) · `Dirac_1930`. Recover the uniform-gas coefficient before applying spin scaling to molecular hydrogen.
- **21.** Compare [VWN](https://doi.org/10.1139/p80-159) · `Vosko_1980` and [PW92](https://doi.org/10.1103/PhysRevB.45.13244) · `Perdew_1992` at fixed density. The curvature near zero polarization probes the spin stiffness independently of the two endpoint energies.
- **21–24.** [Martins, Sturdza and Alonso](https://doi.org/10.1145/838250.838251) · `Martins_2003`. Trace the imaginary component of a perturbed energy through the calculation. An absolute value or conversion to real data can erase the derivative.
- **22.** Read [B88](https://doi.org/10.1103/PhysRevA.38.3098) · `Becke_1988Exchange` for the spin-density gradient and [LYP](https://doi.org/10.1103/PhysRevB.37.785) · `Lee_1988` for correlation. Follow the closed-shell reduction before combining them.
- **23.** Read the [PW91 applications paper](https://doi.org/10.1103/PhysRevB.46.6671) · `Perdew_PW91_1992` alongside its [erratum](https://doi.org/10.1103/PhysRevB.48.4978.2) · `Perdew_PW91_1993`. The notebook links the precise expressions used by Libxc.
- **24.** Compare [PBE](https://doi.org/10.1103/PhysRevLett.77.3865) · `Perdew_1996`, [revPBE](https://doi.org/10.1103/PhysRevLett.80.890) · `Zhang_1998`, [RPBE](https://doi.org/10.1103/PhysRevB.59.7413) · `Hammer_1999` and [PBEsol](https://doi.org/10.1103/PhysRevLett.100.136406) · `Perdew_2008`. Identify which approximations share a small-gradient coefficient and which share the large-gradient limit.
- **24.** [Boys and Bernardi](https://doi.org/10.1080/00268977000101561) · `Boys_Bernardi_1970`. Track the basis functions retained in each of the three energies of a counterpoise calculation.

## 25–29 · Meta-GGAs and hybrid functionals

- **25.** [Tao et al.](https://doi.org/10.1103/PhysRevLett.91.146401) · `Tao_2003` and [Perdew et al.](https://doi.org/10.1063/1.1665298) · `Perdew_2004`. Work through the exchange interpolation, then reduce the spin sum in the correlation formula for a restricted determinant.
- **26.** Read [SCAN](https://doi.org/10.1103/PhysRevLett.115.036402) · `Sun_2015SCAN` alongside [rSCAN](https://doi.org/10.1063/1.5094646) · `Bartok_2019`. Compare the denominator, rounding of the kinetic argument and polynomial switch individually. For the later r²SCAN construction revisit [04](chapters/04-r2scan.md).
- **27.** [Perdew, Ernzerhof and Burke](https://doi.org/10.1063/1.472933) · `Perdew_Hybrid_1996` motivate the mixing model. [Adamo and Barone](https://doi.org/10.1063/1.478522) · `Adamo_1999` apply the quarter fraction to PBE.
- **28.** Read the [exchange-hole model](https://doi.org/10.1063/1.476928) · `Ernzerhof_1998` before the [screened hybrid](https://doi.org/10.1063/1.1564060) · `Heyd_2003`. Distinguish the [choice of screening parameter](https://doi.org/10.1063/1.2404663) · `Krukau_2006` from [rescaling the reduced gradient](https://doi.org/10.1063/1.3185673) · `Henderson_2009`.
- **29.** [Zhao and Truhlar](https://doi.org/10.1007/s00214-007-0310-x) · `Zhao_2008`. Check the coefficients for M06-2X specifically. Trace the exchange weights through the [Libxc parameter table](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/hyb_mgga_x_m05.c).

## 30–33 · Range separation, perturbation theory and benchmarking

- **30.** Compare [Chai and Head-Gordon](https://doi.org/10.1063/1.2834918) · `Chai_2008` with [Mardirossian and Head-Gordon](https://doi.org/10.1039/C3CP54374A) · `Mardirossian_2014`. Inspect both exchange fractions and all three polynomial tables before adding [VV10](https://doi.org/10.1063/1.3521275) · `Vydrov_2010`.
- **31.** [Grimme's B2PLYP](https://doi.org/10.1063/1.2148954) · `Grimme_2006` separates the mixed SCF calculation from the subsequent doubles energy. Trace the spin multiplicities through [PySCF's MP2 contraction](https://pyscf.org/_modules/pyscf/mp/mp2.html#kernel).
- **32.** Use [Kozuch and Martin](https://doi.org/10.1002/jcc.23391) · `Kozuch_2013` for the 2013 DSD-BLYP fit. Read [Grimme et al. on D3](https://doi.org/10.1063/1.3382344) · `Grimme_2010` and [BJ damping](https://doi.org/10.1002/jcc.21759) · `Grimme_2011`. The small H/F table comes from the published [simple-dftd3 reference data](https://github.com/dftd3/simple-dftd3/blob/v1.2.1/src/dftd3/reference.f90). In the Fortran pair array the first index varies fastest.
- **33.** Compare [Raghavachari et al.](https://doi.org/10.1016/S0009-2614(89)87395-6) · `Raghavachari_1989` for the reference method, [Goerigk et al.](https://doi.org/10.1039/C7CP04913G) · `Goerigk_2017` for the scope of large chemical benchmarks, and [Pernot and Savin](https://doi.org/10.1063/5.0006202) · `Pernot_2020` for ranking uncertainty. The chapter uses its own eight reactions and equally weighted errors.
