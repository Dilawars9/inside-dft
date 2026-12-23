# Reusable teaching code

Install from the project root with `python -m pip install -e .` or put `src` on your Python path. The [twelve NumPy functions](linalg/__init__.py) also appear in full in the [notebooks](../../notebooks/01-mathematical-foundations/README.md). Tests check that the implementations agree.

```python
import numpy as np
from insidedft.linalg import bond_angle, phase_pair, project_basis, rotate_density, huckel

print(np.rad2deg(bond_angle([1, 0, 0], [0, 1, 0])))
S = np.array([[1., .3], [.3, 1.]])
c = phase_pair(np.pi/3, .3)
print(np.vdot(c, S @ c))
print(project_basis(S, S, c))
energy, C = np.linalg.eigh(huckel(6, ring=True))
D = rotate_density(C, [2, 2, 2, 0, 0, 0], np.eye(6))
print(np.trace(D), D[0, 1])
```

The caller supplies independent basis functions, a positive definite Gram matrix, consistent cross overlaps and a unitary rotation. For the electronic structure implementations continue to [PBE](../../examples/pbe.py) and [Libxc](../../examples/libxc_b3lyp_point.c).

## M06–M10 · What each function expects

| Lesson | Function | Contract |
|---|---|---|
| M06 | `gram_schmidt(A, passes=2)` | Return thin Q and upper triangular R. Reject a column whose residual falls below the relative tolerance. |
| M06 | `jacobi_svd(A)` | Return U, descending singular values and transposed V for a small real full-column-rank NumPy array. |
| M07 | `canonical_eigh(H,S,rtol)` | Hermitian H and positive semidefinite S. Return eigenvalues, coefficients and retained orthogonalizer X. The cutoff applies to overlap eigenvalues. |
| M08 | `simpson(values,h)` | Supply an odd number of uniformly spaced samples including both endpoints. |
| M08 | `density_derivatives(ao,D)` | Use real PySCF AO derivatives through second order and a symmetric density matrix. Return the density, three gradient components and Laplacian. |
| M09 | `central_model(energy,q,steps)` | Use one positive step per coordinate. Return the centre energy, gradient and Hessian in the units of q. |
| M10 | `transform_eri(eri,C1,C2,C3,C4)` | Supply unpacked AO integrals. Output axes follow the four input coefficient matrices in chemists’ order. |

Try a two-site generalized problem and verify its residual. This small numerical example needs only NumPy.

```python
import numpy as np
from insidedft.linalg import canonical_eigh
S = np.array([[1., .3],[.3, 1.]])
H = np.array([[-1., -.5],[-.5, -1.]])
eps,C,X = canonical_eigh(H,S)
np.testing.assert_allclose(C.T@S@C,np.eye(2),atol=1e-12)
np.testing.assert_allclose(H@C,(S@C)*eps,atol=1e-12)
```

## Q01–Q10 · Quantum mechanics

The [quantum module](quantum/__init__.py) contains the same ten functions as the [standalone notebooks](../../notebooks/02-quantum-mechanics/README.md). They require NumPy. The molecular examples also use PySCF and SciPy.

```python
import numpy as np
from insidedft.quantum import two_state, spectral_moments, angular_momentum

a = two_state(np.pi/2, np.pi/3)
print(spectral_moments([-1., 1.], a))  # mean zero, standard deviation one
x,y,z = angular_momentum(.5)
np.testing.assert_allclose(x@y-y@x, 1j*z)
```

| Function | Input convention | Result |
|---|---|---|
| `two_state(theta, phase)` | Radian angles in an orthonormal pair | Last axis stores two complex amplitudes |
| `metric_projector(B, S)` | Independent columns of B and positive AO overlap S | Coefficient map, self-adjoint in the S metric |
| `spectral_moments(values, amplitudes)` | Discrete values and one normalized vector of amplitudes | Mean and standard deviation |
| `radial_diagonals(r, potential, mass, ell)` | Equally spaced interior radii in bohr, energy in hartree, mass in electron masses | Main and adjacent diagonals with zero Dirichlet endpoints |
| `angular_momentum(j)` | Nonnegative integer or half-integer | Three generators in descending m order with ℏ = 1 |
| `gaussian_hydrogen(exponents, charge)` | Positive exponents in inverse bohr squared, nuclear charge in atomic units | Overlap and one-electron matrices of concentric normalized s Gaussians |
| `h2plus_1s(distance)` | Positive separation in bohr | Overlap, diagonal and off-diagonal electronic matrix elements for two hydrogen 1s functions |
| `slater_amplitude(values)` | Rows are electron coordinates, columns are orthonormal spin orbitals | Antisymmetric amplitude including the factorial normalization |
| `slater_condon(bra, ket, h, g)` | Sorted occupation tuples, spin-orbital one-body matrix and antisymmetrized physicists’ integrals | Electronic Hamiltonian entry in the specified determinant phases |
| `ci_rdms(ci, n, electrons)` | Normalized CI array in PySCF string order, spatial orbital count and (alpha, beta) populations | Spin-summed one- and two-particle matrices in the Q10 convention |

For a minimal check, put two electrons in a superposition of doubly occupied orbitals. The relative phase changes the pair transfer amplitude while leaving both occupations fixed.

```python
import numpy as np
from insidedft.quantum import ci_rdms

for sign in (1, -1):
    ci = np.diag([1., sign]) / np.sqrt(2)
    D, G = ci_rdms(ci, 2, (1, 1))
    np.testing.assert_allclose(D, np.eye(2))
    print(sign, G[0,1,0,1])  # +1 or -1
```

Use these functions for small systems. The explicit permutation sum takes factorial time. The CI calculation stores one vector per ordered spatial orbital pair.

## T01–T10 · DFT theory

The [theory module](theory/__init__.py) uses NumPy. Each [notebook](../../notebooks/04-dft-theory/README.md) includes its corresponding function and the molecular calculation that tests it.

| Function | Input convention | Result |
|---|---|---|
| `ci_one_body(ci, n, electrons)` | Normalized alpha-by-beta CI matrix, spatial orbital count and spin populations | Spin-summed first-order density via electron removal |
| `pbe_x_partials(rho, sigma)` | Positive total density and squared density gradient | PBE exchange per volume and its two partial derivatives |
| `two_electron_matrix(h, eri)` | Real orthonormal orbitals with chemists’ integrals | Hamiltonian in the one-alpha, one-beta basis, beta index fastest |
| `singlet_search(p, A, B, K, odd)` | Half the u occupation and T04 internal matrix entries | Singlet constrained minimum for the specified inversion-even family |
| `lda_pw92(rho)` | Positive unpolarized density in atomic units | Local exchange plus modified PW92 correlation per electron and the derivative of the volume energy |
| `singlet_hole(ci, anchor, orbitals)` | Normalized two-electron singlet CI table, one orbital row at the anchor and partner rows | Conditional density, exchange hole and physical correlation hole |
| `constrained_ground(H, Q, target)` | Hermitian matrices and target expectation with a continuous bracketed response | Bias, ground vector and energy with the bias contribution removed |
| `uniform_scale(points, weights, fields, gamma)` | N points, N weights and a 4 × N array with density and three derivatives | Transformed points, volume weights and fields |
| `gap_components(energies, homo, lumo)` | Cation, neutral and anion energies in that order, plus neutral frontier energies | Ionization, affinity, fundamental gap, orbital gap and difference |
| `one_orbital_terms(alpha, beta, h, J)` | Fractional occupations, one-body integral and orbital self-repulsion | One-body energy, Hartree energy and Fock exchange |

Compare the energy conventions in `pbe_x_partials` and `lda_pw92`. A local functional returns energy per electron here. Multiply by the density before comparing with a derivative of the volume energy.

```python
import numpy as np
from insidedft.theory import lda_pw92, pbe_x_partials

n = np.array([.001, .2, 2.])
fx, fn, fs = pbe_x_partials(n, 0.)
eps, v = lda_pw92(n)
print("PW92 correlation per electron", eps - fx/n)
print("PW92 correlation potential", v - fn)
```

This subtraction works because the PBE exchange enhancement is one at zero gradient. The functions assume densities in the physical range. The molecular notebooks control contributions in the far tail explicitly.

## 20–24 · Local and semilocal functionals

The [seven NumPy functions](semilocal/__init__.py) use atomic units. Try the zero-gradient limit before passing a molecular grid.

```python
import numpy as np
from insidedft.semilocal import (
    dirac_exchange, local_correlation, blyp_parts, pw_unpolarized,
    pw91_parts, pbe_family, gga_partials,
)

n = np.array([.01, .1, 1.])
sigma = np.array([0., .001, .04])
fx, va, vb = dirac_exchange(n/2, n/2)
ec = local_correlation(n, 0., "PW92")
np.testing.assert_allclose(ec, pw_unpolarized(n, modified=False))
np.testing.assert_allclose(sum(pw91_parts(n, 0.)), fx/n + ec)
for recipe in (blyp_parts, pw91_parts, lambda n, s: pbe_family(n, s, "RPBE")):
    exc, vrho, vsigma = gga_partials(recipe, n, sigma)
    print(exc, vrho, vsigma)
```

`dirac_exchange` returns energy per volume and both spin potentials. `local_correlation` returns energy per electron given total density, spin polarization and one of `VWN`, `PW92` or `PW_MOD`. The GGA recipes take a positive closed-shell density and its squared gradient. They return components per electron. `gga_partials` sums these components and differentiates their product with the density by complex steps. Preserve imaginary perturbations in any recipe you supply. Handle vacuum points before calling the recipes. See [the BLYP callback](../../chapters/08-local-and-semilocal-functionals/22-blyp.md) for a molecular example.

## 25–29 · Kinetic density and orbital exchange

Use the [meta-GGA and hybrid functions](metahybrid/__init__.py) with real restricted densities in atomic units. `fields` expects AO values and three derivative arrays in the PySCF order, plus a symmetric spin-summed matrix. `matrix` returns separate contributions for density, squared gradient and kinetic density. `jk` takes full four-index integrals in chemists' order. The notebooks provide the quadrature, screening contexts and SCF steps.

```python
import numpy as np
from insidedft.metahybrid import tpss, scan, m06_2x, partials, hole_factor

n = np.array([.01, .1, 1.])
sigma = .6*n**(8/3)
tau = sigma/(8*n) + .3*(3*np.pi**2)**(2/3)*n**(5/3)
for recipe in (tpss, scan, lambda n,s,t: scan(n,s,t,True), m06_2x):
    exc, vrho, vsigma, vtau = partials(recipe, n, sigma, tau)
    print(exc, vtau)
print(hole_factor(np.array([.1, .5, 2.]), .11/(3*np.pi**2*n)**(1/3)))
```

Use positive densities and kinetic energies with physical gradients. Mask near-vacuum points as in the notebooks. `partials` uses complex steps on smooth branches. At a tie or a boundary check one-sided limits separately. `m06_2x` includes the fitted exchange weight and returns semilocal terms only. Add 54% Fock exchange once. `hole_factor` uses SciPy from the notebook requirements and returns a dimensionless enhancement. Its second input is the screening parameter divided by the local Fermi wave vector.

## 30–33 · Range separation, orbital pairs and benchmark scores

The [postscf module](postscf/__init__.py) includes the formulas used in the four notebooks. `wb97` returns only the semilocal contributions per electron. `vv10_energy` takes Cartesian coordinates in bohr and density fields on the separate pair grid. Install SciPy with the notebook requirements for these functions. `hf_pair` constructs coordinates in ångström for PySCF. `hf_d3` expects bohr and supports only the H/F subset of the 2013 DSD-BLYP two-body model.

Use this example to isolate a doubles correction after converging a restricted determinant. Install the project or put `src` on your Python path.

```python
from pyscf import gto, dft
from insidedft.postscf import ovov, pair_energies

mol = gto.M(atom="N 0 0 0; N 0 0 1.098", basis="cc-pvdz", unit="Angstrom", verbose=0)
calc = dft.RKS(mol)
calc.xc = ".53*HF+.47*B88,.73*LYP"
calc.grids.level = 2
calc.small_rho_cutoff = 0
calc.kernel()
assert calc.converged
C, e = calc.mo_coeff, calc.mo_energy
no = mol.nelectron//2
block = ovov(mol.intor("int2e", aosym="s1"), C[:,2:no], C[:,no:])
op, ss, amp = pair_energies(block, e[2:no], e[no:])
print(calc.e_tot + .27*(op+ss).sum())
```

The dense AO array is for small systems. Keep active occupied energies aligned with their coefficient columns. `error_summary` and `paired_mae` take a matrix of signed errors with one method per column. See [the benchmark example](../../benchmarks/README.md#reanalyze-chapter-33) to run them without computing orbitals.
