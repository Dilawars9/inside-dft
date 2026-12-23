# Inside DFT · Reading guide

[Learning path](README.md#learning-path) · [Download BibTeX](https://raw.githubusercontent.com/Dilawars9/inside-dft/main/REFERENCES.bib) · [View bibliography](REFERENCES.bib)

Choose a section by the question you are working on. Each linked title resolves through its DOI. Citation keys match the UTF-8 BibTeX file. Bibliographic metadata was retrieved from Crossref and normalized for this project.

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

## Software · PySCF, libcint and Libxc

PySCF organizes the calculation. The two native libraries evaluate Gaussian integrals and exchange–correlation expressions, respectively.

- **Sun et al. (2020)** · [Recent developments in the PySCF program package](https://doi.org/10.1063/5.0006074) · `Sun_2020`
- **Sun (2015)** · [Libcint: An efficient general integral library for Gaussian basis functions](https://doi.org/10.1002/jcc.23981) · `Sun_2015`
- **Lehtola et al. (2018)** · [Recent developments in Libxc — A comprehensive library of functionals for density functional theory](https://doi.org/10.1016/j.softx.2017.11.002) · `Lehtola_2018`

## Interfaces to keep open

[PySCF SCF guide](https://pyscf.org/user/scf.html) · [PySCF FCI conventions](https://pyscf.org/pyscf_api_docs/pyscf.fci.html) · [PySCF DFT guide](https://pyscf.org/user/dft.html) · [Libxc manual](https://libxc.gitlab.io/manual/) · [Libxc catalogue](https://libxc.gitlab.io/functionals/) · [libcint source](https://github.com/sunqm/libcint)

The chapters link to [a fixed PySCF source snapshot](https://github.com/Dilawars9/pyscf/tree/deb0662d4922243b18744aaf6d36564fe1ee5698) to make line references stable. The numerical examples use the PySCF 2.15.0 CPU package. Geometry and basis choices in the worked examples are specified in the notebooks. The computed numbers are internal checks, not experimental observations.
