# Q08 · Pauli exclusion and a three-electron determinant in LiH⁺

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q08-antisymmetry-and-determinants.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q08-antisymmetry-and-determinants.ipynb)

[← Q07](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q09 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q09-slater-condon-rules.md)

**Which part of an electron's surroundings is emptied by antisymmetry alone?** Build the six signed terms of a three-electron Slater determinant for LiH⁺. Exchange two electron labels, rotate occupied orbitals, then condition on observing an alpha electron at a point. We will integrate the resulting exchange hole in three dimensions.

Use Q05 for spin products and Q07 for the molecular Hamiltonian. Our geometry is a fixed Li–H distance of 1.60 Å, chosen to connect to M10. Remove one electron from neutral LiH to obtain three. The reference is a restricted open-shell Hartree–Fock (ROHF) doublet. Every probability below refers to that single determinant.

**Run the experiment.** Use Runtime → Run all on a fresh Colab CPU or the [local setup](https://github.com/Dilawars9/inside-dft#run-locally). No repository checkout is needed in Colab. The printed numbers and static plots are saved. Run the control cell to move the slider.

```python
import os, sys
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault("OMP_NUM_THREADS", "1")
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    import subprocess
    from google.colab import output
    output.enable_custom_widget_manager()
    for package, spec in [("pyscf", "2.15.0"), ("ipywidgets", "8.1.7")]:
        try:
            current = version(package)
        except PackageNotFoundError:
            current = None
        if current is None or (package == "pyscf" and current != spec):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                                   package+"=="+spec])

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
from pyscf import gto, scf, lib
np.set_printoptions(precision=7, suppress=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
blue, red, gold = "#125576", "#c34934", "#ba7b0c"
print("PySCF", version("pyscf"), " NumPy", np.__version__)
```

```text
PySCF 2.15.0  NumPy 2.5.5
```

## 1 · Exchange acts on complete electron coordinates

Write $`x=(\mathbf r,\sigma)`$ for a spatial point and a discrete spin. Integration over $x$ means integration over space and a sum over both spin values. Identical fermions require

```math
\Psi(\ldots,x_i,\ldots,x_j,\ldots)=-\Psi(\ldots,x_j,\ldots,x_i,\ldots).
```

For $`x_i=x_j`$ the same number equals its own negative and must vanish. Two electrons can occupy the same spatial point with opposite spins because their complete coordinates differ. Conversely, repeating an occupied **spin orbital** makes the entire determinant vanish for every configuration.

Begin with three orthonormal spin orbitals $a,b,c$. Antisymmetrize their product by summing all assignments with the permutation sign. A swap reverses the parity of every assignment.

```math
\begin{aligned}
\sqrt{6}\,\Psi(x_1,x_2,x_3)={}&
a_1 b_2 c_3+b_1 c_2 a_3+c_1 a_2 b_3\\[0pt]
&-c_1 b_2 a_3-b_1 a_2 c_3-a_1 c_2 b_3 .
\end{aligned}
```

Here $`a_i=a(x_i)`$. The matrix $`M_{ip}=\phi_p(x_i)`$ has electron rows and orbital columns. This sum is its determinant. For $N$ electrons each assignment has unit norm and distinct assignments are orthogonal when integrated over all coordinates. The $N!$ terms therefore give squared norm $N!$ before division.

## 2 · Turn orbital coefficients into a spin-orbital matrix

Lithium and hydrogen contribute four protons in total. With charge +1 and $`N_\alpha-N_\beta=1`$, the system contains two alpha electrons and one beta electron. A doubly occupied ROHF spatial orbital supplies one column of each spin. A singly occupied orbital supplies the second alpha column. We use **all alpha columns first**, the determinant order used in Q09.

```python
mol = gto.M(atom="Li 0 0 0; H 0 0 1.60",unit="Angstrom",
            basis="sto-3g",charge=1,spin=1,verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-12)
assert mf.converged and mol.nelec == (2,1)
C = mf.mo_coeff
Ca = C[:,mf.mo_occ>0]
Cb = C[:,mf.mo_occ==2]
S = mol.intor("int1e_ovlp")
np.testing.assert_allclose(Ca.T@S@Ca,np.eye(2),atol=1e-12)
np.testing.assert_allclose(Cb.T@S@Cb,np.eye(1),atol=1e-12)
print("occupation numbers",mf.mo_occ,"energy / Eh",mf.e_tot)
print("spin squared, multiplicity",mf.spin_square())
print("nuclei in bohr\n",mol.atom_coords())

def spin_matrix(points,spins):
    ao = mol.eval_gto("GTOval_sph",np.asarray(points,float))
    alpha = np.asarray(spins)[:,None] == 0
    return np.hstack([(ao@Ca)*alpha,(ao@Cb)*(~alpha)])

points = np.array([[.1,0.,.1],[0.,.2,2.9],[.3,.1,-.2]])
M = spin_matrix(points,[0,0,1])
print("alpha, alpha, beta rows\n",M)
```

```text
occupation numbers [2. 1. 0. 0. 0. 0.] energy / Eh -7.613946168391892
spin squared, multiplicity (0.75, 2.0)
nuclei in bohr
 [[0.        0.        0.       ]
 [0.        0.        3.0235618]]
alpha, alpha, beta rows
 [[ 1.6995097 -0.1542583  0.       ]
 [ 0.0020207  0.49465    0.       ]
 [ 0.        -0.         0.8938513]]
```

The zeros come from $`\langle\alpha|\beta\rangle=0`$. For this particular spin assignment only the two permutations that place the beta orbital in row three survive. The normalization still refers to all allowed spin assignments.

## 3 · Implement the sign from inversions

Count the pairs $`i\lt j`$ with $`\pi(i)\gt \pi(j)`$. Each adjacent swap changes the parity of that count. The permutation (2, 0, 1) has two inversions and enters with a plus sign. The following implementation is factorial in electron count. Use it to see the algebra and compare against a factorization-based determinant before scaling up.

```python
def slater_amplitude(values):
    """Leibniz expansion for small Slater determinants of orthonormal spin orbitals."""
    from itertools import permutations
    from math import factorial
    M = np.asarray(values)
    if M.ndim != 2 or M.shape[0] != M.shape[1]:
        raise ValueError("Use one coordinate row for every occupied spin orbital")
    n = len(M)
    result = 0.
    for perm in permutations(range(n)):
        inversions = sum(perm[i] > perm[j] for i in range(n) for j in range(i+1,n))
        result += (-1)**inversions * np.prod(M[np.arange(n),list(perm)])
    return result/np.sqrt(factorial(n))

from math import factorial
amplitude = slater_amplitude(M)
print("amplitude",amplitude)
print("rows exchanged",slater_amplitude(M[[1,0,2]]))
print("columns exchanged",slater_amplitude(M[:,[1,0,2]]))
np.testing.assert_allclose(amplitude,np.linalg.det(M)/np.sqrt(factorial(3)),atol=1e-15)
np.testing.assert_allclose(slater_amplitude(M[[1,0,2]]),-amplitude)
np.testing.assert_allclose(slater_amplitude(M[:,[0,0,2]]),0,atol=1e-15)
assert abs(amplitude)>1e-6
```

```text
amplitude 0.3068826441959777
rows exchanged -0.3068826441959777
columns exchanged -0.3068826441959777
```

**Coalescence experiment.** Hold the first two spatial coordinates equal. For equal spins the corresponding rows coincide. For opposite spins different column blocks survive. The third electron remains at a different position.

```python
coincident = points[[0,0,1]]
same = slater_amplitude(spin_matrix(coincident,[0,0,1]))
unlike = slater_amplitude(spin_matrix(coincident,[0,1,0]))
print("same-spin and opposite-spin amplitudes",same,unlike)
assert abs(same)<1e-14 and abs(unlike)>1e-6
```

```text
same-spin and opposite-spin amplitudes 0.0 -0.5834863784171059
```

## 4 · What if the orbitals are not orthogonal?

Let $`G_{pq}=\langle\phi_p|\phi_q\rangle`$. Expand the bra and ket into permutations $`\pi,\tau`$. Integrating each electron gives a product $`\prod_i G_{\pi(i),\tau(i)}`$. For each fixed $`\pi`$, relabel the rows with $`\pi^{-1}`$ and sum over $`\tau`$. The resulting signed sum is $`\det G`$. All $N!$ choices of $`\pi`$ give the same answer. Consequently

```math
\left\|\frac{\det M}{\sqrt{N!}}\right\|^2=\det G,\qquad
\Psi_{\rm norm}=\frac{\det M}{\sqrt{N!\det G}}.
```

If $G$ is singular, no nonzero normalized determinant exists. For a nonsingular column transformation $B$, $`\det(MB)=\det M\det B`$ and $`G'=B^\dagger G B`$. The normalization removes $`|\det B|`$. A unitary occupied rotation is the special case of a pure phase change even before renormalizing.

```python
B = np.array([[1.,.8,0.],[0.,.35,0.],[0.,0.,1.]])
G = B.T@B
transformed = slater_amplitude(M@B)
print("squared norm",np.linalg.det(G),"amplitude ratio",transformed/amplitude)
np.testing.assert_allclose(transformed/np.sqrt(np.linalg.det(G)),amplitude)
phase = np.diag([1j,1.,1.])
np.testing.assert_allclose(slater_amplitude(M@phase),1j*amplitude)
```

```text
squared norm 0.12250000000000001 amplitude ratio 0.35
```

## 5 · Integrate out the unobserved electron

Define the occupied alpha row $`v(\mathbf r)=(\phi_1(\mathbf r),\phi_2(\mathbf r))`$. Its density is $`\rho_\alpha(\mathbf r)=v v^\dagger`$. The one-particle kernel is $`\gamma_\alpha(\mathbf r,\mathbf r')=v(\mathbf r)v(\mathbf r')^\dagger`$. Expanding the two-by-two determinant and squaring gives the **ordered** pair density

```math
P_{\alpha\alpha}(\mathbf r,\mathbf r')
=\rho_\alpha(\mathbf r)\rho_\alpha(\mathbf r')
-|\gamma_\alpha(\mathbf r,\mathbf r')|^2 .
```

The factor from choosing an ordered pair of electrons is $N(N-1)$. For our fixed alpha–alpha assignment the remaining beta integral is one. The factor six cancels the determinant's $1/6$. For opposite spins the exchange contraction vanishes and $`P_{\alpha\beta}=\rho_\alpha\rho_\beta`$ in this determinant.

Fix the first alpha electron at $`\mathbf r_0`$ with nonzero density. Divide by $`\rho_\alpha(\mathbf r_0)`$ to get the remaining conditional alpha density. Relative to the unconditional alpha density, its change is the exchange hole.

```math
h_x(\mathbf r'|\mathbf r_0)=
-\frac{|\gamma_\alpha(\mathbf r_0,\mathbf r')|^2}{\rho_\alpha(\mathbf r_0)},\qquad
\int h_x(\mathbf r'|\mathbf r_0)\,d^3r'=-1.
```

To prove the integral, expand the kernel square into two occupied indices. Integrating $`\phi_i^*(\mathbf r')\phi_j(\mathbf r')`$ sets $i=j$. The remaining sum is the denominator. At coalescence the hole cancels the full same-spin density. The opposite-spin conditional density remains $`\rho_\beta`$ here. A correlated wavefunction can change the opposite-spin conditional density too.

```python
def conditional(ao,z0):
    anchor = mol.eval_gto("GTOval_sph",np.array([[0.,0.,z0]]))[0]@Ca
    va,vb = ao@Ca,ao@Cb
    rho = np.sum(abs(va)**2,axis=1)
    hole = -abs(va@anchor.conj())**2/np.vdot(anchor,anchor).real
    return rho,rho+hole,np.sum(abs(vb)**2,axis=1),hole

from pyscf import dft
grid = dft.gen_grid.Grids(mol)
grid.level = 4
grid.build()
A = mol.eval_gto("GTOval_sph",grid.coords)
for z0 in [0.,1.5,3.]:
    fields = np.array(conditional(A,z0))
    counts = fields@grid.weights
    print("anchor",z0,"alpha, conditional alpha, beta, hole",counts)
    np.testing.assert_allclose(counts,[2.,1.,1.,-1.],atol=2e-5,rtol=0)
    assert fields[1].min()>-1e-12
```

```text
anchor 0.0 alpha, conditional alpha, beta, hole [ 2.  1.  1. -1.]
anchor 1.5 alpha, conditional alpha, beta, hole [ 2.  1.  1. -1.]
anchor 3.0 alpha, conditional alpha, beta, hole [ 2.  1.  1. -1.]
```

Check the pair formula pointwise without using an integral. The two occupied alpha rows at two points form a two-by-two determinant. Its squared magnitude divided by the first point's density must reproduce the conditional value.

```python
z0 = 1.5
sample = mol.eval_gto("GTOval_sph",np.array([[0.,0.,z0],[0.,0.,2.7]]))
v = sample@Ca
direct = abs(np.linalg.det(v))**2/(v[0]@v[0])
np.testing.assert_allclose(conditional(sample,z0)[1],[0.,direct],atol=2e-14)
print("conditional alpha at second point / bohr⁻³",direct)
```

```text
conditional alpha at second point / bohr⁻³ 0.022972752519839143
```

## 6 · Move the reference electron

The dashed vertical marker is the reference position, not a moving nucleus. Li is at zero and H near 3.02 bohr. Both panels show line samples. A square-root scale on the nonnegative densities makes the weak outer region visible beside the compact core. The hole panel retains its negative sign and a linear scale. The sum rule uses the full grid.

```python
zline = np.linspace(-2.5,6.,851)
line_ao = mol.eval_gto("GTOval_sph",np.column_stack([0*zline,0*zline,zline]))
def hole_view(anchor):
    rho,cond,beta,hole = conditional(line_ao,anchor)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    for y,name,color in [(rho,"All α",blue),(cond,"Remaining α",red),(beta,"Remaining β",gold)]:
        ax.plot(zline,np.sqrt(np.maximum(y,0)),label=name,color=color)
    ax.set(title="Conditional densities",ylabel="√density / bohr⁻³ᐟ²")
    ax.legend(frameon=False,fontsize=8)
    bx.fill_between(zline,hole,color=blue,alpha=.18)
    bx.plot(zline,hole,color=blue)
    bx.set(title=f"Exchange hole at z₀ = {anchor:.2f}",ylabel="Hole / bohr⁻³")
    for panel in [ax,bx]:
        panel.axvline(anchor,color=".25",ls="--",lw=1)
        for nucleus in mol.atom_coords()[:,2]:
            panel.axvline(nucleus,color=".65",ls=":",lw=.8)
        panel.set_xlabel("z / bohr")
    plt.show()

hole_view(2.5)
```

![Conditional densities around a fixed alpha electron and the same-spin exchange hole in LiH⁺](figures/Q08-antisymmetry-and-determinants-1.png)

```python
display(widgets.interactive(hole_view,anchor=widgets.FloatSlider(
    min=-1.,max=4.5,value=2.5,step=.05,description="z₀ / bohr",continuous_update=False)))
```

## 7 · Worked checks and references

**Remove one factor of spin.** For a single alpha electron the kernel is rank one, so the exchange hole equals minus the entire alpha density, whatever the anchor. No other alpha electron remains. This is the simplest route to understanding exact one-electron exchange cancellation in DFT.

**Does the hole move like a rigid charge cloud?** No. Moving the anchor changes the relative coefficients of the two occupied orbitals in the kernel. Its shape may change substantially while the integral remains minus one. The value at the reference point and the global normalization are independent tests.

Read [Slater's determinant paper](https://doi.org/10.1103/PhysRev.34.1293), [Szabo and Ostlund](https://store.doverpublications.com/products/9780486691862) on antisymmetry, and [Löwdin on density matrices](https://doi.org/10.1103/PhysRev.97.1474). Compare `Ca@Ca.T` and `Cb@Cb.T` with [PySCF's ROHF density construction](https://pyscf.org/_modules/pyscf/scf/rohf.html). Q09 retains this electron and orbital ordering and lets all determinants in the fixed spin-projection sector interact.

[← Q07](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q09 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q09-slater-condon-rules.md)
