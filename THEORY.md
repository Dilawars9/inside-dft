# Theory · From a displacement to a Kohn–Sham matrix

[Learning guide](LEARNING.md) · [Symbols and shapes](NOTATION.md) · [Glossary](GLOSSARY.md) · [Reading](REFERENCES.md)

Use this page to follow one quantity through several chapters. The full calculations live in the linked lessons. [T01–T05](chapters/04-dft-theory/README.md) develop the density, variational principles and molecular Kohn–Sham solver. T06–T10 use the resulting equations to test exchange and correlation, scaling, molecular gaps and dissociation.

## 1 · Coordinate, function, coefficient

In Cartesian coordinates, the squared length of a bond is the sum of squared components. For a function, replace the sum by an integral and conjugate the first argument. Substitute a finite expansion twice.

```math
\begin{aligned}
\psi_i(\mathbf r)&=\sum_\mu \chi_\mu(\mathbf r) C_{\mu i},\\[0pt]
\langle \psi_i|\psi_j\rangle
&=\sum_{\mu\nu} C_{\mu i}^* \left(\int\chi_\mu^*\chi_\nu\,d^3r\right)C_{\nu j}
=(C^\dagger S C)_{ij}.
\end{aligned}
```

The choice of coordinates determines the metric. Use `np.vdot(c,S@d)` for two orbital columns. `np.vdot(c,d)` implicitly assumes orthonormal AOs. A global phase cancels in the norm, while a relative phase affects cross terms.

[Bond geometry](chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) · [Complex phases](chapters/01-mathematical-foundations/M02-complex-numbers.md) · [Overlap metric](chapters/P01-molecular-linear-algebra.md)

## 2 · Projection and the generalized eigenproblem

The best approximation to a target $Yc$ in the space spanned by $X$ leaves a residual perpendicular to every column of $X$. If the functions are independent, solve the normal equations. Similarly project the orbital equation onto the bras of the AO basis.

```math
X^\dagger(Yc-Xa)=0\ \Longrightarrow\ Sa=Bc,\quad B=X^\dagger Y,
\qquad \hat f\psi_i=\epsilon_i\psi_i\ \Longrightarrow\ Fc_i=Sc_i\epsilon_i.
```

The dagger on a function list includes the spatial inner product. In a finite basis, solving the projected equation sets the **projected** residual to zero. Components outside the span can remain. Test `F@C-(S@C)*eps` and separately check `C.conj().T@S@C`. At degeneracy compare entire subspaces.

[Compression of H₂](chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) · [Benzene spectrum](chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) · [SCF](chapters/P04-hartree-fock-scf.md)

## 3 · Density and expectations

Let $`n_i`$ be spatial orbital occupations. The diagonal of the one-particle kernel gives the electron density.

```math
D=C\,\mathrm{diag}(n)C^\dagger,\qquad
\rho(\mathbf r)=\sum_{\mu\nu}\chi_\mu(\mathbf r)D_{\mu\nu}\chi_\nu^*(\mathbf r),
\qquad N=\int\rho\,d^3r=\mathrm{Tr}(DS).
```

A one-electron observable with AO integrals $A$ has expectation $`\mathrm{Tr}(DA)`$. Rotate a set of equally occupied columns by a unitary matrix. The orbital decomposition changes while $D$ stays fixed. With occupations 0 or 2 one has $DSD=2D$. Fractional occupations remove this particular identity.

[Dipole of water](chapters/01-mathematical-foundations/M04-matrices-and-operators.md) · [Correlated density matrices](chapters/P02-electrons-and-correlation.md)

## 4 · What Kohn–Sham theory separates

For a fixed nuclear geometry, group kinetic energy and electron repulsion in the universal constrained search over normalized antisymmetric states yielding the chosen density.

```math
F[\rho]=\inf_{\Psi\mapsto\rho}\langle\Psi|\hat T+\hat W|\Psi\rangle,\qquad
E_{xc}=F-T_s-E_\mathrm{H}.
```

Here $`T_s`$ is the noninteracting kinetic-energy functional and $`E_\mathrm{H}`$ is the classical Coulomb energy. Adding the external potential integral and the nuclear repulsion gives the total energy. The definition of $`E_{xc}`$ includes a kinetic difference. See [P05](chapters/P05-foundations-of-dft.md) for the constraints, examples and limits.

## 5 · From energy per electron to a matrix

For an unpolarized GGA in a real AO basis, let $`\sigma=\nabla\rho\cdot\nabla\rho`$ and $`f=\rho\epsilon_{xc}`$. A density perturbation changes both arguments.

```math
\delta E_{xc}=\int\left[f_\rho\,\delta\rho+
2 f_\sigma\nabla\rho\cdot\nabla\delta\rho\right]d^3r.
```

Insert the variation of the real AO density and collect the coefficients of the density matrix variation. This weak form only needs first spatial derivatives on a fixed grid.

```math
(V_{xc})_{\mu\nu}=\sum_g w_g\left[
f_\rho\,\chi_\mu\chi_\nu+
2 f_\sigma\,\nabla\rho\cdot
(\chi_\mu\nabla\chi_\nu+\chi_\nu\nabla\chi_\mu)\right]_g .
```

Libxc's `vrho` and `vsigma` differentiate the volume energy $f$. Integrate its `exc` with density as well as quadrature weights. A directional finite difference of $`E_{xc}`$ should match $`\mathrm{Tr}(V_{xc}\,\delta D)`$.

[PBE](chapters/01-density-to-pbe.md) · [Two spin channels](chapters/03-spin-pbe.md) · [Kinetic energy density](chapters/04-r2scan.md) · [Kernel](chapters/07-xc-response.md)

## 6 · Energy versus orbital matrix

For nonhybrid restricted PBE, $h$ contains kinetic and nuclear attraction integrals, and $J$ is the Coulomb matrix of the total density. The pair energy carries one half to count each pair once. Differentiation produces the full Coulomb potential.

```math
\begin{aligned}
F_\mathrm{KS}&=h+J+V_{xc},\\[0pt]
E_\mathrm{tot}&=\mathrm{Tr}(Dh)+\frac{1}{2}\mathrm{Tr}(DJ)+E_{xc}
+\sum_{A\lt B}\frac{Z_A Z_B}{R_{AB}}.
\end{aligned}
```

In general the exchange-correlation energy differs from the trace of its potential against the density. A hybrid also needs the appropriate nonlocal exchange term. Follow [B3LYP](chapters/02-b3lyp-and-libxc.md), [range separation](chapters/05-cam-b3lyp.md) and [nonlocal correlation](chapters/06-vv10.md) for three different extensions. Continue to [response](chapters/06-response-and-functional-design/README.md) and [spin-flip methods](chapters/07-spin-flip-and-excited-states/README.md) for excitations.

## 7 · Five diagnostics for the mathematics behind a calculation

**Is the orbital space well resolved?** With AO columns represented by $A$, the metric $`S=A^\dagger A`$ has eigenvalues equal to squared singular values. Test both reconstruction and orthogonality after QR. After discarding directions, test the residual inside the retained space. [M06](chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) and [M07](chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) explain when the full residual can remain nonzero.

```math
A=QR,\quad Q^\dagger Q=I,\qquad
X^\dagger S X=I,\quad X^\dagger(FC-SC\epsilon)=0.
```

**Which coordinates move?** [M08](chapters/01-mathematical-foundations/M08-multivariable-calculus.md) varies the electronic observation point at fixed density matrix. For real AO values $f$ at one point and a symmetric $D$,

```math
\nabla^2\rho=2(\nabla^2 f)^T Df+2\sum_k(\partial_k f)^T D(\partial_k f).
```

[M09](chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) moves the nuclear positions $x(q)$ and recomputes the electronic state. Here $J$ denotes the coordinate Jacobian rather than the Coulomb matrix. The bend paths in water are nonlinear.

```math
H_q=J^T H_x J+\sum_a(\partial_{x_a}E)\,\nabla_q^2 x_a.
```

**Which axes are paired?** In [M10](chapters/01-mathematical-foundations/M10-tensors-and-einsum.md), exchange changes $(ia|jb)$ to $(ib|ja)$ for real spatial orbitals. Interchanging the two electron pairs gives $(jb|ia)$ and leaves the original value unchanged. Compare mixed occupied pairs to test the difference.

## 8 · What is measured in a finite orbital space?

[Q01](chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) computes the probability of a spatial region by integrating the squared amplitude over that region. [Q02](chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) projects onto an orbital subspace. A spatial partition and an orbital expansion answer different questions. Two overlapping atomic orbitals define two separate projection tests.

For AO functions $X$, metric $`S=X^\dagger X`$ and independent coefficient columns $B$, the coefficient projector onto their span and its AO integral matrix are related by

```math
P=B(B^\dagger S B)^{-1} B^\dagger S,\qquad
P^2=P,\quad P^\dagger S=SP,\quad
\Pr(\mathrm{yes})=c^\dagger S P c.
```

[Q03](chapters/02-quantum-mechanics/Q03-operators-and-observables.md) puts this distinction to work. For $`Z=X^\dagger \hat z X`$, the missing part of the second moment is the squared norm outside the finite span. The full-space projector onto the AO span is $`\Pi=X S^{-1}X^\dagger`$.

```math
\langle\psi|\hat z^2|\psi\rangle-c^\dagger Z S^{-1} Z c
=\|(1-\Pi)\hat z|\psi\rangle\|^2.
```

[Q04](chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) changes to a sampled radial representation. For grid spacing $h$, the metric for reduced radial function samples is $hI$. A Euclidean-normalized eigenvector must be divided by $`\sqrt h`$. Vary the spacing and the outer wall separately.

[Q05](chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) changes to a spin product basis. In the two-spin-½ space, the only eigenvalues of total spin squared are 0 and 2 in atomic units. The corresponding triplet and singlet projectors are $S^2/2$ and $I-S^2/2$. Additional spin sectors require a new spectral decomposition.

## From a trial orbital to a correlated density

[Q06](chapters/02-quantum-mechanics/Q06-variational-principle.md) minimizes the Rayleigh quotient in a linearly independent basis. For a normalized, isolated stationary root, [Q07](chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) differentiates the generalized eigenproblem with respect to a nuclear distance $R$. Left multiplication by $`c^\dagger`$ cancels the terms containing $c'$ since $`c^\dagger H=\epsilon c^\dagger S`$.

```math
Hc=\epsilon Sc,\qquad c^\dagger Sc=1,\qquad
\frac{dU}{dR}=c^\dagger(H'-\epsilon S')c+V_{NN}'.
```

Here $H$ is the one-electron Hamiltonian of H₂⁺. The primes include changes of the basis functions. Negate this derivative for the bond force. Adding the nuclear term twice or dropping the overlap term will spoil the comparison with a central difference.

[Q08](chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) takes a different step. It forms a normalized antisymmetric product of orthonormal spin orbitals. Let $x$ denote position and spin. For one determinant with occupied kernel $`\gamma(x,y)`$ the ordered pair density factorizes.

```math
P(x,y)=\gamma(x,x)\gamma(y,y)-|\gamma(x,y)|^2,\qquad
\int |\gamma(x,y)|^2\,dy=\gamma(x,x).
```

Dividing by the density at the fixed electron and subtracting the unconditional density leaves a hole integrating to $-1$. For a superposition of determinants the pair density generally requires additional information. [Q09](chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) constructs the Hamiltonian connecting determinants by at most two substitutions. [Q10](chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) contracts the resulting state into $D$ and $G$.

```math
D_{pq}=\langle E_{qp}\rangle,\qquad
G_{pqrs}=\langle E_{pq}E_{rs}\rangle-\delta_{qr}D_{sp},\qquad
\sum_r G_{pqrr}=(N-1)D_{qp}.
```

For spin-summed substitutions $`E_{pq}`$ and chemists' integrals, the energy in this orthonormal spatial basis is

```math
E=\sum_{pq}h_{pq}D_{qp}
+\frac12\sum_{pqrs}(pq|rs)G_{pqrs}+V_{NN}.
```

The one-particle density fixes the first sum. Q10 changes a relative sign between double occupations to change the second sum while preserving the first. In [P05](chapters/P05-foundations-of-dft.md), ask how minimizing over states with a prescribed density changes this question.

## Two variational bounds and a self-consistency test

[T01](chapters/04-dft-theory/T01-wavefunction-to-density.md) obtains $n$ by tracing a state. The inverse question in [T03](chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) concerns a ground density. Write $`\langle v,n\rangle=\int vn`$. Keeping the state for $v$ fixed under a change to $w$ gives an upper bound in potential space.

```math
E[w]\le E[v]+\langle w-v,n_v\rangle.
```

In [T04](chapters/04-dft-theory/T04-levy-lieb-search.md), fixing the potential while varying the target density gives a lower bound in density space.

```math
F[n]\ge E[v]-\langle v,n\rangle
=F[n_v]-\langle v,n-n_v\rangle.
```

These are consequences of the same minimization. Draw the line in each notebook and check which side contains the curve. When the functional is differentiable along particle-conserving variations at the minimum, its derivative equals $-v$ up to a constant. The supporting inequality remains meaningful without differentiability.

[T02](chapters/04-dft-theory/T02-functional-derivatives.md) tests the first variation of one term in an approximate energy. [T05](chapters/04-dft-theory/T05-kohn-sham-equations.md) adds the terms and varies the orbitals. At a closed-shell stationary point rotate occupied orbital $i$ towards empty orbital $a$. The derivative of the total energy with respect to the angle must vanish.

```math
\dot P=2(c_a c_i^\dagger+c_i c_a^\dagger),\qquad
\dot E=\mathrm{Tr}(F\dot P)=4\,\mathrm{Re}(c_a^\dagger F c_i)=0.
```

For real orbitals this condition for every occupied–virtual pair is equivalent to $FPS-SPF=0$ for the occupied projector with spin factor two. Check occupations as well. An excited determinant built from a different subset of eigenvectors can also commute with the matrix.

## What stays fixed during a DFT test?

The five experiments below distinguish the quantity being varied from the quantities being preserved.

| Experiment | Vary | Preserve | Independent check |
|---|---|---|---|
| [T06 · Hole](chapters/04-dft-theory/T06-exchange-correlation-hole.md) | Position of a reference electron | Ground state at a given geometry | The partner count is one and the total hole integrates to −1 |
| [T07 · Coupling](chapters/04-dft-theory/T07-adiabatic-connection.md) | Repulsion strength and compensating bias | Both site populations | Coupling integral agrees with endpoint energy difference after subtracting first order |
| [T08 · Scaling](chapters/04-dft-theory/T08-density-scaling.md) | Coordinate scale | Particle count and normalized orbital occupations | Directly transformed basis and scaled quadrature agree |
| [T09 · Gap](chapters/04-dft-theory/T09-derivative-discontinuity.md) | Particle count | Nuclear geometry and external Hamiltonian | The difference of one-sided slopes equals the integer gap for the ensemble interpolation |
| [T10 · Errors](chapters/04-dft-theory/T10-fractional-charge-and-spin.md) | Spin occupations | Single spatial orbital on the atomic test | Two midpoint errors predict the separate molecular limits |

### Relating the hole, coupling strength and scaling

Let $`u(\lambda)=\langle W\rangle_\lambda-\langle W\rangle_0`$ on the continuum density-constrained path. Its endpoint is the interaction correlation, and its integral is the full correlation energy. Differentiating the coordinate-scaling identity gives a second route to the kinetic part.

```math
E_c=\int_0^1 u(\lambda)\,d\lambda,\qquad
T_c=E_c-u(1)=
\left.\frac{d E_c[n_\gamma]}{d\gamma}\right|_{\gamma=1}-E_c[n].
```

T06 computes an endpoint for a two-electron singlet. T07 verifies the corresponding area identity for a site density, where the fixed one-body operator includes hopping. T08 differentiates an approximate water correlation functional. These three numbers belong to different calculations. Their shared structure is the distinction between an endpoint, an integral and a derivative.

### Connecting gaps with fractional occupations

Let $`m_-`$ and $`m_+`$ be the slopes of the two integer chords at electron number $N$. If the one-sided derivatives of an approximate energy are $`s_-`$ and $`s_+`$, simple subtraction gives

```math
(m_+-m_-)-(s_+-s_-)=(m_+-s_+)-(m_--s_-).
```

A curved energy can therefore produce an integer gap different from the difference of its local slopes. T09 evaluates those slopes for frozen neutral orbitals. T10 measures a related departure from a chord over an entire interval. The spin path instead compares degenerate states at the same particle number.

## 20–24 · From a pointwise energy to an orbital matrix

On a fixed quadrature grid, write $`E_{xc}=\sum_g w_g f(n_g,\sigma_g)`$ with $`f=n\epsilon_{xc}`$ and $`\sigma=\nabla n\cdot\nabla n`$. Libxc returns `exc` as $`\epsilon_{xc}`$ and `vrho` and `vsigma` as $`f_n`$ and $`f_\sigma`$. The distinction follows from differentiating the product

```math
f_n=\epsilon_{xc}+n\partial_n\epsilon_{xc},
\qquad f_\sigma=n\partial_\sigma\epsilon_{xc}.
```

For real basis functions and the spin-summed density matrix, a variation $`\delta D_{\mu\nu}`$ contributes $`\chi_\mu\chi_\nu\delta D_{\mu\nu}`$ to the density. Since $`\delta\sigma=2\nabla n\cdot\nabla\delta n`$, the coefficient of this variation in the energy is

```math
V_{\mu\nu}^{xc}=\sum_g w_g
\left[f_n\chi_\mu\chi_\nu+
2 f_\sigma\nabla n\cdot
(\chi_\nu\nabla\chi_\mu+\chi_\mu\nabla\chi_\nu)\right]_g.
```

This expression sums over all ordered AO pairs. In a check perturbing a symmetric pair of off-diagonal matrix elements together, both entries contribute. At fixed grid and orbitals, compare the numerical directional derivative with $`\mathrm{Tr}(V^{xc}\delta D)`$. A recipe can agree in total energy while failing that test.

[20](chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) drops the gradient term for local exchange. [21](chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) changes variables to total density and spin polarization. [22](chapters/08-local-and-semilocal-functionals/22-blyp.md) hands the partials to PySCF. [23](chapters/08-local-and-semilocal-functionals/23-pw91.md) assembles the matrix explicitly. [24](chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) holds each system's orbitals fixed to isolate changes in the energy expression.

## 25–29 · Which terms require orbitals?

Use real restricted orbitals, the spin-summed density matrix and the positive kinetic density. Let $`G_k`$ be the row of AO derivatives along axis $k$. Each grid point adds $`\tau=\sum_k G_k D G_k^T/2`$. Its variation at fixed basis gives

```math
V^\tau=\frac12\sum_{g,k}w_g f_{\tau,g} G_{kg}^T G_{kg}.
```

This term depends on occupied orbitals through $D$. Fock exchange also depends on $D$, through the two-point density matrix. For a kernel $w$ the exchange contribution to the energy is $`-a\,\mathrm{Tr}(D K_w[D])/4`$. Interchanging the two AO pairs shows that varying either copy of $D$ contributes equally. The matrix is therefore $`-a K_w[D]/2`$.

| Chapter | Semilocal integrand divided by density | Additional matrix beyond the density and gradient terms |
|---|---|---|
| [25](chapters/08-local-and-semilocal-functionals/25-tpss.md) | TPSS exchange and correlation | Kinetic |
| [26](chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md) | SCAN or rSCAN exchange and correlation | Kinetic |
| [27](chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | 75% PBE exchange and all PBE correlation | −0.125 times full exchange matrix |
| [28](chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) | Full model exchange minus 25% short-range model exchange and all PBE correlation | −0.125 times short-range exchange matrix |
| [29](chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md) | Fitted exchange and both correlation channels | Kinetic and −0.27 times full exchange matrix |

For an independent derivative check rotate an occupied column $`c_i`$ towards an empty column $`c_a`$. Differentiating the projector gives $`D'=2(c_i c_a^T+c_a c_i^T)`$. A single energy term can have a nonzero derivative $`4c_i^TVc_a`$ at a stationary solution. The derivative of the **sum** must vanish for every occupied–virtual rotation of a converged unconstrained determinant.

## 30–33 · What is optimized and what is added afterward?

For a fixed occupied projector, the Fock contribution in [30](chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) depends on pairs of orbitals. VV10 depends on pairs of density samples. A self-consistent implementation includes their respective variations in the orbital equations. The fixed RHF experiment deliberately holds the states constant to compare just the energy formulas.

In [31](chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) and [32](chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md), solve for a hybrid reference, then sum over occupied and empty orbitals. With ordered spatial indices, write $g=(ia|jb)$, $h=(ib|ja)$, and let $`\Delta`$ be the positive double excitation cost.

```math
E_{\rm OS}=-\sum_{ijab}\frac{g^2}{\Delta},\qquad
E_{\rm SS}=-\frac12\sum_{ijab}\frac{(g-h)^2}{\Delta}.
```

When both weights equal 0.27 the combined term reduces to $`-0.27\sum g(2g-h)/\Delta`$ by virtual-index relabeling. Different weights keep the pair channels distinct. Changing a post-SCF coefficient at fixed reference has a linear effect. Changing the reference exchange fraction also changes the integral transformation and denominators. The two operations answer different questions.

[33](chapters/10-benchmarking/33-functional-benchmarking.md) compares total energies through balanced reactions. If errors on species have covariance $`\Sigma`$, the linear map to reactions gives covariance $`k^2\nu\Sigma\nu^T`$ for conversion factor $k$. Even diagonal species covariance can produce off-diagonal reaction covariance. Examine which rows share hydrogen before treating the errors as independent.
