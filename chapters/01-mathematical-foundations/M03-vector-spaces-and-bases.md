# M03 · Vector spaces, bases and the missing part of an H₂ orbital

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M03-vector-spaces-and-bases.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M03-vector-spaces-and-bases.ipynb)

[← M02](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M02-complex-numbers.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M04 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M04-matrices-and-operators.md)

**Suppose you have a molecular orbital in ten atomic orbitals and can keep only two functions. Which two coefficients give the closest possible orbital?** We will compress an H₂ orbital, quantify the lost norm, and show why changing the basis can leave the approximation exactly invariant.

Bring M01's shortest residual and M02's conjugated inner product. We will build the required matrix operations from row-by-column sums. The target is a normalized occupied RHF orbital in cc-pVDZ. Treat it as a defined numerical target with its own basis error. Hydrogen distances below are in ångström.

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

## 1 · What does a basis actually span?

A vector space is closed under addition and multiplication by scalars. Square-integrable functions have these properties. A list of functions $`\chi_1,\ldots,\chi_m`$ generates all combinations $`\sum_i a_i\chi_i`$. The resulting set is the **span**. A normalized wavefunction has norm one. The normalized functions alone do not form a vector space because, for example, adding a state to its negative gives zero.

A basis is an independent spanning list for the space under discussion. Independence means that $`\sum_i a_i\chi_i=0`$ forces every coefficient to vanish. Two independent functions can have considerable overlap. Think of two axes crossing at a small angle.

For two unit functions with real overlap $s$, the combinations $`\chi_A+\chi_B`$ and $`\chi_A-\chi_B`$ have squared lengths $2(1+s)$ and $2(1-s)$. Their mutual overlap is $1-s+s-1=0$. Even before we talk about eigenvalues we can see that recovering the difference will be sensitive to errors as $s$ approaches one.

```python
def hydrogen(distance, basis):
    return gto.M(atom=[("H",(0.,0.,-distance/2)),("H",(0.,0.,distance/2))],
                 unit="Angstrom",basis=basis,verbose=0)

small = hydrogen(.74,"sto-3g")
large = hydrogen(.74,"cc-pvdz")
print("small",small.ao_labels())
print("large",large.ao_labels())
S = small.intor("int1e_ovlp")
T = large.intor("int1e_ovlp")
B = gto.intor_cross("int1e_ovlp",small,large)
print("S, T, B shapes",S.shape,T.shape,B.shape)
print("S\n",S,"\nB\n",B)
```

```text
small ['0 H 1s    ', '1 H 1s    ']
large ['0 H 1s    ', '0 H 2s    ', '0 H 2px   ', '0 H 2py   ', '0 H 2pz   ', '1 H 1s    ', '1 H 2s    ', '1 H 2px   ', '1 H 2py   ', '1 H 2pz   ']
S, T, B shapes (2, 2) (10, 10) (2, 10)
S
 [[1.        0.6598731]
 [0.6598731 1.       ]]
B
 [[ 0.981149   0.8105107  0.         0.         0.         0.6023682
   0.6855222  0.         0.        -0.4724557]
 [ 0.6023682  0.6855222  0.         0.         0.4724557  0.981149
   0.8105107  0.         0.         0.       ]]
```

Each AO label identifies a centre and a function. The large set includes radial flexibility and p functions. STO-3G and cc-pVDZ contract different primitives, so taking two entries from a cc-pVDZ coefficient vector would have no general physical meaning. Both geometries and coordinate frames must agree before integrals across the two bases can be interpreted as a compression at one geometry.

## 2 · Compute the inner products you actually need

Arrange the small functions in a row $X$ and the large ones in a row $Y$. Then $Xa$ and $Yc$ are functions. The notation $`X^\dagger Y`$ below means integrate all pair products over space. Use $i,j$ for the small functions and $`\mu,\nu`$ for the target.

```math
S_{ij}=\langle\chi_i|\chi_j\rangle,\quad
T_{\mu\nu}=\langle\eta_\mu|\eta_\nu\rangle,\quad
B_{i\mu}=\langle\chi_i|\eta_\mu\rangle.
```

The square matrices $S$ and $T$ are **Gram matrices**. Their diagonal entries are squared norms. For any nonzero coefficients in an independent list, $`a^\dagger S a=\|Xa\|^2\gt0`$. This guarantees a unique solution to the equations below. $B$ is rectangular. Multiplication by $c$ returns the two overlaps of the target with the small functions.

```python
mf = scf.RHF(large).run(conv_tol=1e-12)
assert mf.converged
c = mf.mo_coeff[:,0].copy()
# Choose a reproducible sign for the plots.
if (B @ c)[0] < 0:
    c *= -1
b = np.array([sum(B[i,mu]*c[mu] for mu in range(len(c))) for i in range(2)])
print("occupied target",c)
print("target norm squared",np.vdot(c,T@c))
print("overlaps with small AOs",b)
np.testing.assert_allclose(b,B@c)
np.testing.assert_allclose(np.vdot(c,T@c),1)
```

```text
occupied target [ 0.4036648  0.1737629 -0.         0.         0.0224975  0.4036648
  0.1737629  0.        -0.        -0.0224975]
target norm squared 0.9999999999999991
overlaps with small AOs [0.9097941 0.9097941]
```

## 3 · From one perpendicular to a system of equations

The residual is $r=Yc-Xa$. If it contains a component along some $`\chi_i`$, moving along that function can still reduce the error. Demand that each overlap vanish.

```math
0=\langle\chi_i|r\rangle
=\sum_\mu B_{i\mu}c_\mu-\sum_j S_{ij}a_j,
\qquad Sa=Bc.
```

Why does this give the global minimum? For a candidate solution $`a_*`$ and any displacement $d$, expand the squared error.

```math
\|r_*-Xd\|^2=\|r_*\|^2
-2\,\mathrm{Re}\langle r_*|Xd\rangle+d^\dagger Sd.
```

The middle term vanishes by construction. The last term is positive for any nonzero displacement. This also works with complex coefficients. The common error $a=Bc$ silently assumes $S=I$.

For our two functions, subtract $s$ times row one from row two. The coefficient of $`a_2`$ is $1-s^2$. Back substitution gives the companion expression for $`a_1`$.

```math
a_1=\frac{b_1-sb_2}{1-s^2},\qquad
a_2=\frac{b_2-sb_1}{1-s^2}.
```

```python
def project_basis(gram, cross, target):
    """Project target coefficients using S_small and <small|large>."""
    rhs = cross @ target
    return np.linalg.solve(gram, rhs)

s = S[0,1]
manual = (b-s*b[::-1])/(1-s**2)
a = project_basis(S,B,c)
print("by elimination",manual," by solve",a)
print("residual overlaps",b-S@a)
np.testing.assert_allclose(manual,a)
np.testing.assert_allclose(b-S@a,0,atol=1e-13)
```

```text
by elimination [0.5481106 0.5481106]  by solve [0.5481106 0.5481106]
residual overlaps [ 0. -0.]
```

## 4 · How much did we lose?

The full squared error contains a cross term. At the optimum substitute $Sa=Bc$ and use the normalization of the target. Define the retained squared norm $q$.

```math
\begin{aligned}
L(a)&=c^\dagger T c-2\mathrm{Re}(a^\dagger Bc)+a^\dagger Sa,\\[0pt]
q&=a_*^\dagger Sa_*,\qquad L(a_*)=1-q.
\end{aligned}
```

The residual **length** is $`\sqrt{1-q}`$. If we want an orbital carrying one electron we must renormalize $`a_*`$ by $`\sqrt q`$ when $q$ is positive. That unit vector has target overlap $`\sqrt q`$, giving squared distance $`2-2\sqrt q`$. The projection and the nearest unit vector solve different minimization problems.

```python
def loss(x):
    return (np.vdot(c,T@c)-2*np.vdot(x,b).real+np.vdot(x,S@x)).real

q = np.vdot(a,S@a).real
unit = a/np.sqrt(q)
for name,x in [("raw overlaps",b),("projection",a),("unit vector",unit)]:
    print(f"{name:14s} norm² {np.vdot(x,S@x):.9f}   squared error {loss(x):.9f}")
print("residual length",np.sqrt(1-q))
assert 0 < q < 1 and loss(a) < loss(b)
np.testing.assert_allclose(loss(a),1-q,atol=1e-13)
np.testing.assert_allclose(loss(unit),2-2*np.sqrt(q),atol=1e-13)
```

```text
raw overlaps   norm² 2.747838055   squared error 0.436936735
projection     norm² 0.997335663   squared error 0.002664337
unit vector    norm² 1.000000000   squared error 0.002666114
residual length 0.05161721775566932
```

## 5 · Change the coordinates without changing the space

Replace the second AO by $`\chi_1+\lambda\chi_2`$. The new basis is $X'=XU$ with columns giving each new function in the old basis. At $`\lambda=0`$ the second column duplicates the first. For any nonzero $`\lambda`$ the spans coincide.

```math
U=\begin{pmatrix}1&1\\0&\lambda\end{pmatrix},\qquad
S'=U^\dagger S U,\quad B'=U^\dagger B,\quad Ua'=a.
```

To see the last equality, substitute into the new normal equations and cancel the invertible factor $`U^\dagger`$. Small $`\lambda`$ requires large compensating coefficients. A condition number measures the potential amplification of numerical errors by the solve. For this experiment we compare the reconstructed coefficients in the original well-behaved frame.

```python
for lam in [1.,0.1,1e-3,1e-5,1e-7]:
    U = np.array([[1.,1.],[0.,lam]])
    Sp = U.T@S@U
    ap = project_basis(Sp,U.T@B,c)
    err = np.linalg.norm(U@ap-a)
    print(f"λ {lam:8.1e}   condition {np.linalg.cond(Sp):9.2e}   |a′| {np.linalg.norm(ap):9.2e}   error {err:.2e}")
    if lam >= 1e-3:
        assert err < 1e-7
```

```text
λ  1.0e+00   condition  3.10e+01   |a′|  5.48e-01   error 6.28e-16
λ  1.0e-01   condition  8.11e+02   |a′|  7.37e+00   error 3.08e-15
λ  1.0e-03   condition  7.09e+06   |a′|  7.75e+02   error 1.18e-10
λ  1.0e-05   condition  7.09e+10   |a′|  7.75e+04   error 1.29e-07
λ  1.0e-07   condition  6.90e+14   |a′|  7.80e+06   error 3.80e-03
```

Rounding in forming the Gram matrix can erase the small direction entirely. Expect platform dependence in the last digits. Avoid constructing an explicit matrix inverse. When the basis is nearly redundant, a solve alone may still fail. M06–M07 on the roadmap develop truncation and orthogonalization. P01 already demonstrates redundancy in a molecular calculation.

## 6 · Look for missing radial flexibility

Compute three independent objects on the same axis. The first two are the target and projection. The third uses the raw overlaps as coefficients. The right panel shows the small residual in detail. The overlap and error labels use analytical three-dimensional integrals. Integrating the plotted samples would answer a different question.

Try the lowest occupied and first virtual orbitals. The latter is defined by its energy ordering at each distance. If that ordering changes, the slider follows the index rather than tracking a continuous electronic state.

```python
def compare(distance, orbital):
    x = hydrogen(distance,"sto-3g")
    y = hydrogen(distance,"cc-pvdz")
    active = scf.RHF(y).run(conv_tol=1e-11)
    assert active.converged
    v = active.mo_coeff[:,orbital].copy()
    sm = x.intor("int1e_ovlp")
    cross = gto.intor_cross("int1e_ovlp",x,y)
    if (cross@v)[0] < 0:
        v *= -1
    fit = project_basis(sm,cross,v)
    keep = fit @ sm @ fit
    assert -1e-12 <= keep <= 1+1e-10
    z = np.linspace(-4.5,4.5,601)
    points = np.zeros((len(z),3))
    points[:,2] = z
    X = x.eval_gto("GTOval_sph",points)
    exact = y.eval_gto("GTOval_sph",points)@v
    approx = X@fit
    fig,(ax,bx)=plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax.plot(z,exact,color=blue,label="cc-pVDZ")
    ax.plot(z,approx,"--",color=red,label="Projection")
    ax.plot(z,X@(cross@v),":",color=gold,label="Raw overlaps")
    ax.set(title=f"H₂   ·   {distance:.2f} Å",ylabel="Amplitude / bohr⁻³ᐟ²")
    ax.legend(frameon=False,fontsize=8)
    bx.plot(z,exact-approx,color=blue)
    bx.fill_between(z,exact-approx,alpha=.13,color=blue)
    bx.set(title=f"Residual   ·   retained norm² {keep:.5f}",ylabel="Target − projection")
    for panel in [ax,bx]:
        panel.set_xlabel("z / bohr")
        panel.axhline(0,color=".7",lw=.8)
        for pos in x.atom_coords()[:,2]:
            panel.axvline(pos,color=".7",ls=":",lw=.8)
    plt.show()

compare(.74,0)
```

![Small-basis projections and residuals for the hydrogen molecule](figures/M03-vector-spaces-and-bases-1.png)

```python
display(widgets.interactive(compare,
    distance=widgets.FloatSlider(value=.74,min=.5,max=2.4,step=.02,
                                 description="R / Å",continuous_update=False),
    orbital=widgets.Dropdown(options={"Occupied":0,"First virtual":1})))
```

## 7 · Two independent checks

**Compare a fresh small-basis calculation.** In this symmetric two-function problem the bonding subspace is one dimensional. Even though we minimized a distance rather than an energy, the normalized projected orbital and the occupied minimal-basis orbital must agree up to sign. Use the absolute overlap so the solver can choose either sign.

```python
minimal = scf.RHF(small).run()
assert minimal.converged
v0 = minimal.mo_coeff[:,0]
agreement = abs(np.vdot(v0,S@unit))
print("overlap magnitude",agreement)
np.testing.assert_allclose(agreement,1,atol=1e-10,rtol=0)
```

```text
overlap magnitude 0.9999999999999999
```

**Verify the missing norm on a grid.** Subtract the functions at each integration point and integrate the squared residual directly. This calculation never forms the difference of two nearly equal norms. Compare with the algebraic prediction.

```python
from pyscf import dft
grid = dft.gen_grid.Grids(large)
grid.level = 3
grid.build()
diff = large.eval_gto("GTOval_sph",grid.coords) @ c - small.eval_gto("GTOval_sph",grid.coords) @ a
print("direct grid, algebra",grid.weights @ abs(diff)**2,1-q)
np.testing.assert_allclose(grid.weights @ abs(diff)**2,1-q,atol=2e-6)
```

```text
direct grid, algebra 0.0026643367426726445 0.002664337168836184
```

**Extension.** Replace the large target by a complex combination of two orthonormal columns with coefficients $`1/\sqrt{2},i/\sqrt{2}`$. Linearity gives the same combination of the two projections. Recheck $B c-Sa=0$ with complex arrays. Agreement with the occupied STO-3G orbital is no longer required.

For the underlying projection theorem see [MIT 18.06, lecture 16](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/). Inspect [PySCF's projection routine](https://pyscf.org/_modules/pyscf/scf/addons.html#project_mo_nr2nr) and identify the destination basis in its solve. Look up the hydrogen contractions in the [Basis Set Exchange](https://www.basissetexchange.org/) and its [methods paper](https://doi.org/10.1021/acs.jcim.9b00725).

M04 distinguishes changing the coordinates of a single orbital from changing a whole list of occupied orbitals.

[← M02](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M02-complex-numbers.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M04 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M04-matrices-and-operators.md)
