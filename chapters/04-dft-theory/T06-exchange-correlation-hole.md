# T06 · The exchange–correlation hole in helium and molecular hydrogen

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T06-exchange-correlation-hole.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T06-exchange-correlation-hole.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T06-exchange-correlation-hole.ipynb)

[← T05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T05-kohn-sham-equations.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T07 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T07-adiabatic-connection.md)

**Where is the other electron once we have found one?** Compute a conditional density for helium and H₂ from a full configuration interaction (FCI) state. Separate the missing charge into exchange and correlation contributions. Then ask why integrating a correlation hole to zero still gives a nonzero interaction energy.

Q08 introduced the determinant exchange hole. Q10 defined ordered pairs. Here we use a correlated singlet and compare with a doubly occupied reference having the **same density**. All lengths are in bohr and energies in hartree.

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

## 1 · From a coincidence count to a conditional density

Let $x$ include position and spin and normalize the many-electron wavefunction to one. With the first two positions fixed, sum their spins and integrate all other coordinates. The ordered pair density is

```math
P(\mathbf r,\mathbf r')=N(N-1)\sum_{\sigma\sigma'}\int
|\Psi(\mathbf r\sigma,\mathbf r'\sigma',x_3,\ldots,x_N)|^2\,dx_3\cdots dx_N .
```

The first electron can be chosen in $N$ ways and the second in $N-1$ ways. Integrating over the second position returns $`(N-1)n(\mathbf r)`$. At an anchor $`\mathbf r`$ with positive density define

```math
n_{\rm cond}(\mathbf r'|\mathbf r)=P(\mathbf r,\mathbf r')/n(\mathbf r),\qquad
h_{xc}(\mathbf r,\mathbf r')=n_{\rm cond}(\mathbf r'|\mathbf r)-n(\mathbf r').
```

For two electrons the conditional density integrates to one. In general it integrates to $N-1$. Subtracting the unconditioned density leaves $-1$ at **each** anchor. The pair density is symmetric in its arguments. The conditional density generally is not, because its denominator singles out one position. The symmetry to test is $`n(\mathbf r)h_{xc}(\mathbf r,\mathbf r')=n(\mathbf r')h_{xc}(\mathbf r',\mathbf r)`$.

## 2 · Build the singlet from molecular integrals

Choose real orthonormal molecular orbitals $`\phi_p`$. In the one-alpha, one-beta sector use the CI table $`C_{pq}`$. Its symmetric part describes the singlet. For a normalized singlet $C=C^T$ and $`\sum|C_{pq}|^2=1`$. Factoring off the normalized singlet spin function leaves a spatial amplitude

```math
\Phi(\mathbf r,\mathbf r')=\sum_{pq}\phi_p(\mathbf r)C_{pq}\phi_q(\mathbf r').
```

In this chapter $C$ contains CI amplitudes and $U$ contains AO-to-MO coefficients. Use RHF only to choose the orbital frame. The FCI solver diagonalizes the interacting Hamiltonian in the complete finite orbital space. Compare the contraction $`D=2CC^\dagger`$ from tracing one coordinate with PySCF's spin-summed one-particle matrix.

```python
from pyscf import ao2mo, dft, fci

def singlet(R=None):
    atom = "He 0 0 0" if R is None else f"H 0 0 {-R/2}; H 0 0 {R/2}"
    m = gto.M(atom=atom,unit="Bohr",basis="cc-pvdz",verbose=0)
    mf = scf.RHF(m).run(conv_tol=1e-12)
    assert mf.converged
    U = mf.mo_coeff
    h = U.T@mf.get_hcore()@U
    eri = ao2mo.restore(1,ao2mo.kernel(m,U),len(U))
    e,C = fci.direct_spin1.kernel(h,eri,len(U),(1,1),tol=1e-12,pspace_size=400)
    np.testing.assert_allclose(C,C.T,atol=1e-10)
    D = 2*C@C.T
    np.testing.assert_allclose(D,fci.direct_spin1.make_rdm1(C,len(U),(1,1)),atol=1e-11)
    return m,U,C,D,h,eri,e

he = singlet()
bonds = {R:singlet(R) for R in (1.4,2.6,4.,6.)}
for label,(m,U,C,D,h,eri,e) in [("He",he),*bonds.items()]:
    print(label,"CI shape",C.shape,"total energy",e+m.energy_nuc(),"trace",np.trace(D))
```

```text
He CI shape (5, 5) total energy -2.8875948310909356 trace 1.9999999999999998
1.4 CI shape (10, 10) total energy -1.1633987319971437 trace 2.0000000000000004
2.6 CI shape (10, 10) total energy -1.0788189737924134 trace 1.9999999999999998
4.0 CI shape (10, 10) total energy -1.012404075729683 trace 2.0
6.0 CI shape (10, 10) total energy -0.9991355189967107 trace 1.9999999999999993
```

## 3 · Condition first, then evaluate the partner

At a fixed anchor set $`b_q=\sum_p\phi_p(\mathbf r)C_{pq}`$. Orthonormality removes the second orbital sum on integration. Thus

```math
P=2|\Phi|^2,\qquad n(\mathbf r)=2\sum_q |b_q|^2,\qquad
n_{\rm cond}(\mathbf r'|\mathbf r)=
\frac{|\sum_q\phi_q(\mathbf r')b_q|^2}{\sum_q|b_q|^2}.
```

A full grid-pair array would grow quadratically with grid size. Conditioning first leaves a single orbital vector for each selected anchor. At a density node the quotient is undefined. Do not stabilize it by adding arbitrary charge to the denominator.

For any two-electron singlet density, a spin-restricted reference can use $`\varphi=\sqrt{n/2}`$. This real-space orbital need not belong to the Gaussian basis. The partner density in its doubly occupied determinant is $`|\varphi|^2=n/2`$. The exchange and physical correlation holes therefore satisfy

```math
h_x=-n(\mathbf r')/2,\qquad h_c=n_{\rm cond}-n(\mathbf r')/2,
\qquad \int h_x=-1,\quad \int h_c=0 .
```

The reference is defined by the correlated density. Using a separately optimized RHF density would also include changes in the one-particle distribution.

```python
def singlet_hole(ci, anchor, orbitals):
    """Conditional density, KS exchange and physical correlation holes, two electrons."""
    C,phi,X = map(np.asarray,(ci,anchor,orbitals))
    if C.ndim != 2 or C.shape != (phi.size,phi.size) or phi.ndim != 1:
        raise ValueError("Match the CI matrix to one vector of orbital values")
    if not np.allclose(C,C.T,atol=1e-9,rtol=0) or abs(np.vdot(C,C)-1) > 1e-9:
        raise ValueError("Use normalized symmetric singlet coefficients")
    b = phi@C
    norm = np.vdot(b,b).real
    if not norm > 1e-20:
        raise ValueError("Choose a reference electron inside the density")
    n = 2*np.sum(abs(X@C)**2,axis=1)
    conditional = abs(X@b)**2/norm
    hx = -.5*n
    return conditional,hx,conditional-.5*n

def values(system,z):
    m,U = system[:2]
    z = np.atleast_1d(z)
    return m.eval_gto("GTOval_sph",np.column_stack((0*z,0*z,z)))@U

z = np.array([-.7,0.,.7])
A = values(bonds[1.4],z)
C = bonds[1.4][2]
n = 2*np.sum(abs(A@C)**2,axis=1)
p = 2*abs(A@C@A.T)**2
cond = np.array([singlet_hole(C,row,A)[0] for row in A])
print("conditional density, anchor rows and partner columns",cond,sep="\n")
np.testing.assert_allclose(n[:,None]*cond,p,atol=1e-13)
np.testing.assert_allclose(p,p.T,atol=1e-13)
```

```text
conditional density, anchor rows and partner columns
[[0.0805639 0.1126629 0.2491874]
 [0.1542301 0.1073944 0.1542301]
 [0.2491874 0.1126629 0.0805639]]
```

## 4 · Test a three-dimensional sum rule

Integrate over the partner position on atom-centred quadrature grids. The grid weights have units of volume. The distribution along a line through the nuclei has units of inverse volume and cannot be integrated as a radial probability without additional geometry. For an off-centre anchor even the helium conditional density can depend on angle.

Check the normalization in two ways. In the continuous AO metric the partner norm is exactly $`b^\dagger b`$ before normalization. The grid approximation replaces the identity in the MO frame by $`X^\dagger\mathrm{diag}(w)X`$. An error there can survive an exact algebraic normalization.

```python
def counts(system,anchors,level):
    m,U,C = system[:3]
    grid = dft.gen_grid.Grids(m)
    grid.level = level
    grid.build()
    X = m.eval_gto("GTOval_sph",grid.coords)@U
    result = []
    for anchor in values(system,anchors):
        c,x,k = singlet_hole(C,anchor,X)
        result.append([grid.weights@v for v in (c,x,k,x+k)])
    return np.array(result)

for system,anchors in [(he,[0.,.5,1.]),(bonds[4.],[-2.,-1.,0.])]:
    for level in (0,2,3):
        rows = counts(system,anchors,level)
        error = np.max(abs(rows-[1,-1,0,-1]))
        print(system[0].natm,"centres, grid",level,"largest error",error)
    print("conditional, exchange, correlation, total hole",rows,sep="\n")
    assert error < 3e-5
```

```text
1 centres, grid 0 largest error 0.0012142894492308542
1 centres, grid 2 largest error 3.0953017926549364e-13
1 centres, grid 3 largest error 9.547918011776346e-15
conditional, exchange, correlation, total hole
[[ 1. -1.  0. -1.]
 [ 1. -1.  0. -1.]
 [ 1. -1. -0. -1.]]
2 centres, grid 0 largest error 0.0008099789939088886
2 centres, grid 2 largest error 5.433571526047842e-07
2 centres, grid 3 largest error 8.086483133107336e-07
conditional, exchange, correlation, total hole
[[ 0.9999993 -0.9999993 -0.        -0.9999993]
 [ 0.9999993 -0.9999993  0.        -0.9999992]
 [ 0.9999994 -0.9999993  0.0000001 -0.9999992]]
```

## 5 · Recover the interaction energy

Coulomb repulsion counts unordered pairs. Replacing $P$ by its conditional form gives

```math
\langle W\rangle=E_H+
\frac12\int n(\mathbf r)\int\frac{h_x+h_c}{|\mathbf r-\mathbf r'|}\,d^3r'\,d^3r .
```

The exchange part integrates to $`-E_H/2`$. The remaining interaction correlation $`U_c=\langle W\rangle-E_H/2`$ can be negative because the Coulomb kernel weights nearby deficits more than distant surpluses. It excludes kinetic correlation. T07 derives the coupling integral needed to obtain the energy functional.

Compute the same quantity directly from orbital integrals. With real coefficients the bra pair indices are $p,q$ and the ket pair $r,s$. The integral pairs $p,r$ on the first electron and $q,s$ on the second. Test this permutation against the eigenvalue minus the one-electron energy.

```python
def interaction(system):
    m,U,C,D,h,g,e = system
    W = np.einsum("pq,rs,prqs->",C,C,g)
    EH = .5*np.einsum("pq,rs,pqrs->",D,D,g)
    np.testing.assert_allclose(W,e-np.trace(D@h),atol=2e-11,rtol=0)
    return W,EH,-EH/2,W-EH/2

print("system        W            Hartree       exchange        Uc")
for label,system in [("He",he),*bonds.items()]:
    print(label,np.round(interaction(system),7))
```

```text
system        W            Hartree       exchange        Uc
He [ 0.9612496  2.0482759 -1.0241379 -0.0628883]
1.4 [ 0.5953814  1.3201501 -0.6600751 -0.0646937]
2.6 [ 0.4118822  1.0160714 -0.5080357 -0.0961535]
4.0 [ 0.2643746  0.8670786 -0.4335393 -0.1691647]
6.0 [ 0.1675804  0.7907171 -0.3953585 -0.2277781]
```

### Read the normalization and energy checks together

For helium the saved calculation gives $`\langle W\rangle=0.96125`$ and $`E_H/2=1.02414`$ hartree. Their difference is about $-0.06289$ hartree, although the correlation hole integrates to zero. In H₂ at 6 bohr the corresponding difference grows in magnitude to about $-0.22778$ hartree. The interacting repulsion is then close to $1/6$ hartree, as expected for one electron near each centre.

The coarse grid misses the partner normalization by about $10^{-3}$ in He. In H₂ the last grid refinement does not decrease every error monotonically. The atom-centred angular and radial rules change together. Check a sequence of grids against the known sum before interpreting the last decimal place.

## 6 · Move the reference electron

The left plot compares the partner density with the same-density determinant. On the right, check where the correlation hole compensates exchange. The dashed vertical line follows the first electron. Its fractional coordinate runs from the left nucleus through the midpoint to the right nucleus.

```python
def hole_view(distance,position):
    system = bonds[distance]
    z0 = position*distance/2
    z = np.linspace(-distance/2-2,distance/2+2,451)
    c,x,k = singlet_hole(system[2],values(system,z0)[0],values(system,z))
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    l.plot(z,-x,"--",color=gold,label="Same-density orbital")
    l.plot(z,c,color=blue,label="FCI partner")
    l.set(title=f"H₂ · R = {distance:.1f} bohr",ylabel="Density / bohr⁻³")
    r.plot(z,x,color=gold,label="Exchange")
    r.plot(z,k,color=red,label="Correlation")
    r.plot(z,x+k,color=blue,label="Total")
    r.set(title=f"Anchor at {z0:.2f} bohr",ylabel="Hole / bohr⁻³")
    for ax in (l,r):
        ax.axvline(z0,color=".4",ls=":")
        ax.axhline(0,color=".6",lw=.6)
        ax.set_xlabel("Partner z / bohr")
        ax.legend(fontsize=8)
    plt.show()

hole_view(4.,-1.)
```

![Conditional electron density and exchange and correlation holes along the H₂ bond](figures/T06-exchange-correlation-hole-1.png)

```python
display(widgets.interactive(hole_view,
    distance=widgets.SelectionSlider(options=list(bonds),value=4.,description="R / bohr"),
    position=widgets.FloatSlider(min=-1.,max=1.,step=.1,value=-1.,description="2z₀ / R",continuous_update=False)))
```

## 7 · Work through dissociation

**Pin the first electron on the left at 6 bohr.** In the separated-fragment limit $`n\approx n_L+n_R`$ with one electron per atom. The partner approaches $`n_R`$. Subtract the determinant partner $`(n_L+n_R)/2`$ to get $`h_c\approx(n_R-n_L)/2`$. Adding $`h_x`$ leaves $`h_{xc}\approx-n_L`$. The missing electron is localized even though the exchange hole alone spans both centres. The integral of the correlation part is still zero.

**Move to the midpoint.** Inversion symmetry restores equal left and right conditional probabilities. The event becomes rare as the bond length increases. The normalized curve alone hides this small probability. Evaluate the anchor density before interpreting it.

**Check the short-range limit.** A finite Gaussian expansion cannot reproduce the exact electron–electron cusp. Good normalization tests the total missing charge. It cannot establish that the on-top value or slope is converged.

**Reading and source tour.** Compare [The Pair Density in Approximate Density Functionals](https://dft.uci.edu/pubs/MB00.pdf) with [the exact dissociated H₂ analysis](https://doi.org/10.1103/PhysRevLett.87.133004). Inspect [PySCF's FCI density ordering](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html#make_rdm1) and [AO evaluation](https://pyscf.org/_modules/pyscf/dft/numint.html#eval_ao) before changing the spin or orbital convention.

[← T05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T05-kohn-sham-equations.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T07 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T07-adiabatic-connection.md)
