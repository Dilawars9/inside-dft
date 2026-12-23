# M07 · Nonorthogonal spaces and the molecular ion H₂⁺

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M07-nonorthogonal-spaces.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M07-nonorthogonal-spaces.ipynb)

[← M06](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M08 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M08-multivariable-calculus.md)

**Why does diagonalizing a perfectly symmetric molecular Hamiltonian with an ordinary eigensolver give the wrong bond energy?** Solve H₂⁺ three ways. Begin with a two-by-two determinant, reduce the general problem to orthonormal coordinates and compare two potential curves against PySCF.

Bring the phase normalization from M02 and the retained directions from M06. Both protons are fixed, and we use atomic units throughout. H₂⁺ has one electron. The one-body Hamiltonian is the whole electronic problem here, so no density iteration can hide a mistake in the overlap.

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

## 1 · Start with the energy of a trial orbital

Place the protons at $`z=\pm R/2`$. Let $`\psi=\sum_\mu c_\mu\chi_\mu`$ and write $`S_{\mu\nu}=\langle\chi_\mu|\chi_\nu\rangle`$. The electron feels both attractions. The positive nuclear contribution is a constant at each geometry.

```math
\hat h=-\tfrac12\nabla^2-\frac{1}{r_A}-\frac{1}{r_B},\qquad
E_{\rm tot}(c;R)=\frac{c^\dagger h c}{c^\dagger S c}+\frac1R.
```

The ratio removes the arbitrary scale of the orbital. Fix $`c^\dagger S c=1`$ instead, introduce a multiplier $`\epsilon`$, and require the first variation of $`c^\dagger h c-\epsilon(c^\dagger S c-1)`$ to vanish. For real coefficients a variation $`c\mapsto c+t d`$ yields

```math
\left.\frac{d}{dt}\right|_{0}
\big[(c+td)^T(h-\epsilon S)(c+td)\big]
=2d^T(hc-\epsilon Sc).
```

Every $d$ must give zero. For complex coefficients take twice the real part of the corresponding Hermitian expression and also test $id$. Thus $`hc=Sc\epsilon`$. Left multiplication by $`c^\dagger`$ identifies $`\epsilon`$ with the electronic expectation. The repulsion $1/R$ enters the final energy once.

```python
def ion(R, basis="sto-3g"):
    if R <= 0:
        raise ValueError("Separate the nuclei")
    mol = gto.M(atom=[("H",(0,0,-R/2)),("H",(0,0,R/2))],
                unit="Bohr",charge=1,spin=1,basis=basis,verbose=0)
    h = mol.intor("int1e_kin")+mol.intor("int1e_nuc")
    S = mol.intor("int1e_ovlp")
    return mol,h,S

mol,h,S = ion(2.)
print("number of electrons",mol.nelectron)
print("h / Eh\n",h,"\noverlap\n",S)
print("nuclear contribution / Eh",mol.energy_nuc())
assert mol.nelectron == 1
```

```text
number of electrons 1
h / Eh
 [[-0.954367  -0.6293756]
 [-0.6293756 -0.954367 ]]
overlap
 [[1.        0.4627777]
 [0.4627777 1.       ]]
nuclear contribution / Eh 0.5
```

## 2 · Solve the smallest nontrivial example on paper

For one identical normalized 1s function at each centre define $`a=h_{AA}=h_{BB}`$, $`b=h_{AB}`$ and $`s=S_{AB}`$. A nonzero solution requires

```math
0=\det(h-\epsilon S)=(a-\epsilon)^2-(b-\epsilon s)^2.
```

Factor the difference of squares. The symmetric combination uses the plus signs and the antisymmetric one the minus signs.

```math
\epsilon_\pm=\frac{a\pm b}{1\pm s},\qquad
c_\pm=\frac{(1,\pm1)^T}{\sqrt{2(1\pm s)}}.
```

Both signs follow from the same norm. The unnormalized vector $`(1,\pm1)^T`$ gives a numerator $`2(a\pm b)`$ and a denominator $`2(1\pm s)`$ in the energy quotient. M02 built a continuous family of phases. These two stationary solutions are its endpoints on the interval from 0 to $`\pi`$.

```python
a,b = h[0]
s = S[0,1]
sign = np.array([1.,-1.])
roots = (a+sign*b)/(1+sign*s)
coeff = np.vstack([np.ones(2),sign])/np.sqrt(2*(1+sign*s))
print("electronic / Eh",roots,"total / Eh",roots+1/2)
print("C\n",coeff)
np.testing.assert_allclose(h@coeff,(S@coeff)*roots,atol=1e-13)
np.testing.assert_allclose(coeff.T@S@coeff,np.eye(2),atol=1e-14)
```

```text
electronic / Eh [-1.0826954 -0.6049478] total / Eh [-0.5826954 -0.1049478]
C
 [[ 0.5846498  0.9647349]
 [ 0.5846498 -0.9647349]]
```

### A misleading shortcut

An ordinary eigensolver returns $`a\pm b`$. Both matrices happen to share directions in this special basis. The solver's vectors point along the right lines, masking a normalization error. Inspect the norm in the physical metric and recompute the quotient. For a larger basis even the directions can be wrong.

```python
wrong,V = np.linalg.eigh(h)
print("ordinary roots",wrong)
print("physical norms squared",np.diag(V.T@S@V))
print("ordinary residual",np.linalg.norm(h@V-V*wrong))
print("physical residual",np.linalg.norm(h@V-(S@V)*wrong))
quotients = np.diag(V.T@h@V)/np.diag(V.T@S@V)
np.testing.assert_allclose(np.sort(quotients),np.sort(roots))
```

```text
ordinary roots [-1.5837426 -0.3249914]
physical norms squared [1.4627777 0.5372223]
ordinary residual 8.777083671441753e-17
physical residual 0.7481929207964136
```

## 3 · Construct coordinates where an ordinary solver works

Diagonalize $`S=U\,\mathrm{diag}(s_i)U^\dagger`$. Keep the columns for which $`s_i\gt \tau s_{\max}`$. Divide **each retained column** by its own square root to obtain $`X=U_r\,\mathrm{diag}(s_r^{-1/2})`$. Multiplication shows $`X^\dagger S X=I_r`$. Write $c=Xy$ and multiply the orbital equation on the left by $`X^\dagger`$.

```math
(X^\dagger hX)y=y\epsilon,\qquad C=XY,\qquad C^\dagger S C=I_r.
```

The inner matrix is Hermitian. By contrast $S^{-1}h$ generally fails the ordinary Hermitian symmetry test. Passing that product to `eigh` can quietly discard a triangle of information. This algorithm uses canonical orthogonalization. At full rank the symmetric Löwdin transformation is $`XU^\dagger`$, a further unitary change of the orthonormal frame.

```python
def canonical_eigh(H, S, rtol=1e-10):
    """Solve a Hermitian problem in the retained overlap eigenspace."""
    if not 0 <= rtol < 1:
        raise ValueError("Expected a relative cutoff in [0,1)")
    s,U = np.linalg.eigh(S)
    if s[-1] <= 0 or s[0] < -1e-12*s[-1]:
        raise ValueError("Expected a positive semidefinite overlap")
    keep = s > rtol*s[-1]
    X = U[:,keep]/np.sqrt(s[keep])
    e,Y = np.linalg.eigh(X.conj().T@H@X)
    return e, X@Y, X

from scipy.linalg import eigh
def check_ion(R,basis):
    m,H,G = ion(R,basis)
    e,C,X = canonical_eigh(H,G)
    reference = eigh(H,G,eigvals_only=True)
    np.testing.assert_allclose(e,reference,atol=1e-10,rtol=0)
    np.testing.assert_allclose(C.T@G@C,np.eye(len(e)),atol=1e-10)
    residual = np.linalg.norm(H@C-(G@C)*e)
    assert residual < 1e-9
    total = e[0]+m.energy_nuc()
    hf = scf.RHF(m).run()
    np.testing.assert_allclose(total,hf.e_tot,atol=1e-10,rtol=0)
    D = np.outer(C[:,0],C[:,0])
    np.testing.assert_allclose(np.trace(D@G),1)
    return total,residual,np.linalg.norm(H@G-G@H)

for basis in ["sto-3g","cc-pvdz","cc-pvtz"]:
    print(basis,"E / Eh, residual, commutator norm",check_ion(2.,basis))
```

```text
sto-3g E / Eh, residual, commutator norm (np.float64(-0.5826953681094098), np.float64(3.597533769998862e-16), np.float64(2.220446049250313e-16))
cc-pvdz E / Eh, residual, commutator norm (np.float64(-0.6002646666876246), np.float64(1.863821448329315e-15), np.float64(1.1583861542954903))
cc-pvtz E / Eh, residual, commutator norm (np.float64(-0.6022444255722337), np.float64(5.3257483963291276e-14), np.float64(5.486900055788569))
```

The commutator measures the failure of the two matrices to share an ordinary orthonormal eigenbasis. The density has occupation one. Using the closed-shell factor of two here would give the wrong charge despite excellent eigenpair residuals.

## 4 · Cut a direction on purpose

With $X$ rectangular the equations only guarantee $`X^\dagger(hC-SC\epsilon)=0`$. The component outside the retained space need not vanish. Try increasingly aggressive thresholds on cc-pVDZ. The spaces are nested for this fixed overlap matrix. The variational principle says the ground energy can only rise, up to roundoff, as trial directions are removed.

```python
m,H,G = ion(2.,"cc-pvdz")
values = []
print("cutoff   rank   total / Eh     full residual    projected residual")
for cut in [1e-12,.01,.05,.15,.35,.6,.9]:
    e,C,X = canonical_eigh(H,G,cut)
    r = H@C[:,0]-e[0]*(G@C[:,0])
    values.append(e[0]+m.energy_nuc())
    print(f"{cut:7.1e}  {len(e):3d}  {values[-1]: .9f}  {np.linalg.norm(r):13.3e}  {np.linalg.norm(X.T@r):13.3e}")
    assert np.linalg.norm(X.T@r) < 1e-11
assert np.min(np.diff(values)) > -1e-10
```

```text
cutoff   rank   total / Eh     full residual    projected residual
1.0e-12   10  -0.600264667      5.538e-16      8.299e-16
1.0e-02   10  -0.600264667      5.538e-16      8.299e-16
5.0e-02    9  -0.600264667      8.761e-16      6.903e-16
1.5e-01    7  -0.540512008      1.414e-01      1.520e-15
3.5e-01    5  -0.540512008      1.414e-01      7.347e-16
6.0e-01    1  -0.531454136      2.047e-01      5.777e-16
9.0e-01    1  -0.531454136      2.047e-01      5.777e-16
```

A removed direction of opposite symmetry can leave the ground energy unchanged. A nonzero full residual with a tiny projected residual signals the effect of the chosen space. The large cutoffs are diagnostic examples. A threshold that changes the rank as the nuclei move can introduce a kink in an otherwise smooth curve.

## 5 · Sample two potential curves

At each distance form fresh matrices and solve for both lowest roots. At large separation H₂⁺ approaches H plus a proton. Use an isolated H calculation in **the same basis family** as a horizontal reference for each curve. At a finite separation the electron can borrow functions on the other centre. This simple difference includes basis effects and is not a counterpoise correction.

```python
bases = ["sto-3g","cc-pvdz"]
def atom_energy(basis):
    atom = gto.M(atom="H 0 0 0",basis=basis,spin=1,verbose=0)
    return scf.RHF(atom).run().e_tot

def state_energies(R,basis):
    m,h,S = ion(R,basis)
    e,_,_ = canonical_eigh(h,S)
    return e[:2]+m.energy_nuc()

radii = np.linspace(.8,8.,73)
limits = {b:atom_energy(b) for b in bases}
curves = {b:np.array([state_energies(r,b) for r in radii]) for b in bases}
for b in bases:
    k = np.argmin(curves[b][:,0])
    print(b,"isolated H",limits[b],"grid minimum at",radii[k],"bohr",
          "depth / Eh",limits[b]-curves[b][k,0])
    assert curves[b][k,0] < limits[b]
```

```text
sto-3g isolated H -0.4665818495572752 grid minimum at 2.0 bohr depth / Eh 0.11611351855213459
cc-pvdz isolated H -0.49927840341958307 grid minimum at 2.0 bohr depth / Eh 0.1009862632680415
```

A grid minimum is only a sampled estimate. The depth omits zero-point motion. A one-electron calculation has no missing electron correlation, yet its total energy can still depend strongly on the radial flexibility of the basis.

## 6 · Connect an energy point to its wavefunction

Move the bond length and switch between the two lowest energy-ordered roots. The left panel shows total energy. The right shows a line through the three-dimensional density. The dotted lines mark the nuclei. At $R=2$ inspect the central node of the second state. Moving towards dissociation makes the two lowest levels converge as interference weakens. We sort by energy at each distance without enforcing an excited-state symmetry label.

```python
def ion_view(distance,basis,root):
    m,h,S = ion(distance,basis)
    e,C,_ = canonical_eigh(h,S)
    z = np.linspace(-6,6,601)
    grid = np.column_stack([0*z,0*z,z])
    psi = m.eval_gto("GTOval_sph",grid)@C[:,root]
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    for i,color in enumerate([blue,red]):
        ax.plot(radii,curves[basis][:,i],color=color,label=f"Root {i}")
    ax.axhline(limits[basis],ls="--",color=gold,label="Isolated H")
    ax.scatter(distance,e[root]+1/distance,color="black",s=45,zorder=3)
    ax.set(title="H₂⁺  ·  "+basis,xlabel="R / bohr",ylabel="Total energy / Eh")
    ax.legend(frameon=False)
    bx.plot(z,abs(psi)**2,color=[blue,red][root])
    bx.fill_between(z,abs(psi)**2,color=[blue,red][root],alpha=.13)
    for j in (-1,1):
        bx.axvline(j*distance/2,ls=":",color=gold)
    bx.set(title=f"Root {root} at {distance:.1f} bohr",xlabel="z / bohr",ylabel="Density / bohr⁻³")
    plt.show()

ion_view(2.,"cc-pvdz",1)
```

![H₂⁺ potential curves and axial probability density at the selected separation](figures/M07-nonorthogonal-spaces-1.png)

```python
display(widgets.interactive(ion_view,
    distance=widgets.FloatSlider(min=.8,max=8.,step=.1,value=2.,description="R / bohr",continuous_update=False),
    basis=widgets.Dropdown(options=bases,value="cc-pvdz"),
    root=widgets.RadioButtons(options=[0,1],value=1)))
```

## 7 · Worked transfer to a different AO basis

Rescale each function by a different factor. Both matrices transform by congruence, $`h'=T^\dagger hT`$ and $`S'=T^\dagger S T`$. Substitute $c'=T^{-1}c$ to recover the original equation. Verify this invariance with all directions retained. The eigenvalues of the metric itself do change, so an aggressive relative cutoff need not retain equivalent subspaces.

```python
T = np.diag(np.linspace(.4,1.8,len(H)))
e0,C0,_ = canonical_eigh(H,G)
e1,C1,_ = canonical_eigh(T.T@H@T,T.T@G@T)
print("maximum eigenvalue shift / Eh",np.max(abs(e1-e0)))
np.testing.assert_allclose(e1,e0,atol=1e-10,rtol=0)
np.testing.assert_allclose(abs(C0[:,0]@G@T@C1[:,0]),1,atol=1e-11)
```

```text
maximum eigenvalue shift / Eh 1.7763568394002505e-15
```

**Read the solver.** Compare [Löwdin's overlap analysis](https://doi.org/10.1063/1.1747632) and [Roothaan's molecular orbital formulation](https://doi.org/10.1103/RevModPhys.23.69) with [PySCF's integral and eigensolver calls](https://pyscf.org/_modules/pyscf/scf/hf.html). Locate `get_hcore`, `get_ovlp` and `eig`. In [SciPy's documentation](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html) identify the default generalized eigenproblem and its normalization. P04 replaces the fixed $h$ with a density-dependent Fock matrix.

M08 asks how to reproduce a normalization by integrating a sampled function, and how to differentiate a molecular density at a point.

[← M06](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M08 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M08-multivariable-calculus.md)
