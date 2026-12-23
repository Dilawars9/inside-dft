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

## Q01–Q05 · Quantum mechanics

The [quantum module](quantum/__init__.py) contains the same five functions as the [standalone notebooks](../../notebooks/02-quantum-mechanics/README.md). They require NumPy. The molecular examples also use PySCF and SciPy.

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
