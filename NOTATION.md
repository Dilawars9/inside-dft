# Notation and array shapes

[Theory](THEORY.md) · [Learning guide](LEARNING.md) · [Glossary](GLOSSARY.md)

## One convention to follow through the notebooks

Count $K$ atomic orbitals, $L$ molecular orbitals, $G$ grid points and $A$ atoms. Python numbers axes from zero. Greek indices label basis functions, $i,j$ label orbitals and $g$ labels points. In response theory $i,j$ often denote occupied columns and $a,b$ virtual columns. Individual chapters identify local conventions.

| Quantity | Shape | Meaning in code |
|---|---|---|
| Nuclear coordinates | (A, 3) | `mol.atom_coords()` returns bohr by default |
| $`C_{\mu i}`$ | (K, L) | `C[:,i]` is one orbital in AO coefficients |
| $`n_i`$ | (L,) | Occupancy per orbital, 0 or 2 for ordinary closed-shell RHF |
| $`S_{\mu\nu}`$ | (K, K) | AO overlap, the metric for coefficient vectors |
| $`D_{\mu\nu}`$ | (K, K) | `(C*n) @ C.conj().T` |
| $`F_{\mu\nu}`$ | (K, K) | Fock or Kohn–Sham integral matrix |
| $`\epsilon_i`$ | (L,) | Orbital energies in hartree |
| $`A_{g\mu}`$ | (G, K) | Spatial AO values at grid points |
| $`w_g`$ | (G,) | Integration weights, volume in bohr cubed |
| $`\rho_g`$ | (G,) | Electron count per volume |
| $`\nabla\rho`$ | (3, G) | Cartesian components in the spin-free GGA examples |
| $`X_{k\mu\nu}`$ | (3, K, K) | Position integral matrices for x, y, z |
| $`(\mu\nu\mid\lambda\eta)`$ | (K, K, K, K) | Unpacked two-electron integrals in chemists' notation |

## Operations

- `@` contracts a matrix column index with the next row index. `*` multiplies element by element and may broadcast.
- `C.T` interchanges axes for a matrix. `C.conj().T` takes the adjoint. `np.vdot(x,y)` conjugates the first vector.
- `np.einsum("ij,ji->",D,S)` gives the trace of the product. For real symmetric matrices an accidental transposition may go undetected.
- In $H v = E v$, $E$ is an eigenvalue. A Kohn–Sham orbital energy and a molecular total energy answer different questions.
- M05 uses $`\alpha,\beta`$ for Hückel parameters. In spin calculations these symbols label spin channels. In M02 $i$ inside an exponential is the imaginary unit, written `1j` in Python.

## Units

Use atomic units for integrals. `pyscf.lib.param.BOHR` gives ångström per bohr, so divide a distance in ångström by this number to convert to bohr. Convert degrees to radians before differentiating a trigonometric function. An mEh is one thousandth of a hartree. M05's dimensionless model levels are in units of the magnitude of the hopping integral.

## Index checks for M06–M10

| Chapter | Array | Interpretation |
|---|---|---|
| M06 | `U, sigma, Vt` | Real thin SVD. Reconstruct as `(U*sigma)@Vt`. |
| M07 | `X` | K AO rows and one column per retained overlap eigenvector. |
| M08 | `ao` | Shape (10, G, K). Channels are value, x, y, z, xx, xy, xz, yy, yz, zz. |
| M09 | `blocks` | PySCF axes (atom, atom, Cartesian, Cartesian). Use `transpose(0,2,1,3)` before reshaping. |
| M10 | `G[i,a,j,b]` | Occupied, virtual, occupied, virtual. Local virtual index 0 maps to the first unoccupied MO. |

A derivative with respect to a radian angle becomes a derivative with respect to degrees by multiplication by $`\pi/180`$. Apply that factor once for each angular differentiation. In M08 position derivatives instead add one inverse bohr per derivative.

## Quantum mechanics conventions

- Q01 uses $g,u$ for the even and odd one-electron states of H₂⁺. The atomic time unit is $`\hbar/E_h`$. A relative phase changes by $`2\pi`$ over one period.
- Q02 uses $S$ for overlap. If $X$ lists the AO kets and $c$ is a coefficient column, the bra acting on other coefficient columns is $`c^\dagger S`$.
- Q03 uses $`\Delta A`$ for a standard deviation and $[A,B]=AB-BA$ for a commutator. Position squared is component zz of `int1e_rr`.
- Q04 uses $`u(r)=rR_\ell(r)`$ for the reduced radial wavefunction. Here $R$ can also denote the internuclear distance when the independent variable describes nuclear motion.
- Q05 uses $S$ for spin and $G$ for the oxygen AO overlap. Matrices use descending magnetic quantum number. The two-spin product order is $`\alpha\alpha,\alpha\beta,\beta\alpha,\beta\beta`$. The PySCF input `spin` is the alpha electron count minus the beta count.
- Q06 uses $a$ for a Gaussian exponent in $`\mathrm{bohr}^{-2}`$ and $`\zeta`$ for an exponential orbital parameter in $`\mathrm{bohr}^{-1}`$. The helium nuclear charge stays at $Z=2$ while $`\zeta`$ varies.
- Q07 uses $S$ for the scalar overlap of two hydrogen orbitals in the analytic example and for a matrix in the Gaussian example. $U(R)$ includes nuclear repulsion. The force conjugate to increasing separation is $-dU/dR$.
- Q08 uses $`x=(\mathbf r,\sigma)`$ for a combined electron coordinate. Rows of the Slater matrix label electrons. Columns label occupied spin orbitals.
- Q09 orders spin orbitals with all alpha indices before beta indices. The tensor $`g_{pqrs}=\langle pq\Vert rs\rangle`$ uses antisymmetrized spin-orbital integrals. CI array rows label alpha strings and columns label beta strings.
- Q10 uses orthonormal spatial orbitals. With $`E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}`$, the first array is $`D_{pq}=\langle E_{qp}\rangle`$. The second is $`G_{pqrs}=\langle E_{pq}E_{rs}\rangle-\delta_{qr}D_{sp}`$ and contracts with unmodified chemists’ integrals $(pq|rs)$. Its trace counts ordered pairs.

## DFT theory conventions

- T01 writes $D$ for the spin-summed MO density and $`P=CDC^\dagger`$ in the AO basis. The local electron number density $n$ is positive and integrates to $N$. Electrons enter the electric dipole with negative charge.
- T02 uses $`f=n\epsilon`$ for energy per volume and $`\sigma=|\nabla n|^2`$. The independent partials $`f_n,f_\sigma`$ become a potential through a first variation. The rotation parameter is in radians.
- T03 writes $E[v]$ for electronic energy. A change $`v\mapsto v+c`$ shifts $E[v]$ by $Nc$. The bias parameter changes the attractions at two fixed centres.
- T04 uses $F[n]$ for the internal constrained energy. In the two-orbital singlet example $p$ is half the antibonding occupation. The supporting coefficient is $c=-F'(p)$ with the density parameter as independent variable.
- T05 uses $F$ for the Kohn–Sham matrix. The AO overlap is $S$ and the orthogonalizer is $X=S^{-1/2}$. Local exchange and correlation are given per electron. Only the quadrature energy includes a factor of density in addition to the weights.
- T06 uses an ordered pair density $`P(\mathbf r,\mathbf r')`$ with integral $N(N-1)$. The first coordinate anchors the reference electron. Every conditional normalization integrates over the second coordinate.
- T07 uses $`\lambda`$ for interaction strength and $`q=(n_R-n_L)/2`$ for a site population difference. The ground energy includes the compensating bias $bq$. The constrained internal energy excludes it.
- T08 uses $`n_\gamma(\mathbf r)=\gamma^3 n(\gamma\mathbf r)`$. A grid point moves to its old coordinate divided by $`\gamma`$, so $`\gamma\gt 1`$ compresses the state.
- T09 orders sector energies as $`E_{N-1},E_N,E_{N+1}`$. Positive affinity means that electron attachment lowers the energy. A difference between two approximate gap estimates does not establish an exact potential jump.
- T10 uses $a,b$ for the two spin occupations of one spatial orbital. The charge edge has $(q,0)$ and the spin edge has $(1-t,t)$. The fractional errors use each method's own integer endpoints.

## 20–24 · Local and semilocal functionals

- Spin densities are $`n_\alpha,n_\beta`$, total density is $`n=n_\alpha+n_\beta`$, and $`\zeta=(n_\alpha-n_\beta)/n`$ for $`n\gt 0`$. The local density parameter is $`r_s=(3/(4\pi n))^{1/3}`$ in bohr.
- For closed shells, $`\sigma=|\nabla n|^2`$, $`k_F=(3\pi^2 n)^{1/3}`$, $`k_s=\sqrt{4k_F/\pi}`$ in atomic units, $`s=\sqrt{\sigma}/(2k_F n)`$ and $`t=\sqrt{\sigma}/(2k_s n)`$. B88 uses a spin-density gradient variable, so its argument requires the conversion in 22.
- A grid weight multiplies $`f=n\epsilon_{xc}`$. The potential uses partial derivatives of $f$. See [the matrix derivation](THEORY.md).
- In 24, $`\Delta E=E_{AB}^{AB}-E_A^{AB}-E_B^{AB}`$ uses the dimer basis in every term. Negative values mean attraction for the specified frozen fragment geometries.

## 25–29 · Orbital dependence

- $`G_k`$ contains AO derivatives. With spin-summed $D$, the positive kinetic energy density is $`\tau=\frac12\sum_kG_kDG_k^T`$. $`\tau_W=\sigma/(8n)`$ and $`\tau_U=3k_F^2n/10`$ are the one-orbital and uniform reference values.
- TPSS uses $`z=\tau_W/\tau`$. SCAN uses $`\alpha=(\tau-\tau_W)/\tau_U`$. The regularized argument in 26 changes both numerator behavior and denominator.
- In 27–29, $a$ denotes a fraction of exact exchange. In 28, $`\omega`$ has units of inverse bohr, $`y=k_F r`$ measures a scaled pair separation and $`\nu=\omega/k_F`$. The scalar hole shape $J(s,y)$ and the AO Hartree matrix $J$ have different roles.
- In 29 the dimensionless spin kinetic variable $T$ is distinct from the total kinetic energy. $`K_{\rm AO}`$ distinguishes the exchange matrix from the uniform spin coefficient $K$. Heights use ångström and energy differences use kcal/mol.

## 30–33 · Range separation and pair sums

- In 30, $`a_L`$ is the long-range Fock fraction and $`\beta`$ is the increment toward short range. The VV10 pair energy uses squared distances and a distinct density grid.
- In 31 and 32, `g[i,a,j,b]` stores $(ia|jb)$ in chemists' notation. The occupied indices exclude frozen cores. `amp` stores spatial doubles amplitudes in the same order. PySCF stores its amplitudes as `t2[i,j,a,b]`.
- OS and SS denote opposite-spin and same-spin contributions summed over ordered spatial pairs. The Fock exchange label HF is distinct from the molecular formula of hydrogen fluoride.
- In 33, $`\nu`$ has reactions down its rows and molecules across columns. Products are positive. A positive residual means the predicted reaction energy exceeds the reference, even if both values are negative.
