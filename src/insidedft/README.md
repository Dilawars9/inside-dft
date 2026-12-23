# Reusable teaching code

Install from the project root with `python -m pip install -e .` or put `src` on your Python path. The [five NumPy functions](linalg/__init__.py) also appear in full in the [notebooks](../../notebooks/01-mathematical-foundations/README.md). Tests check that the implementations agree.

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
