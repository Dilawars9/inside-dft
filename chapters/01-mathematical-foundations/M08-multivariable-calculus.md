# M08 · Integrals and spatial derivatives from hydrogen to H₂

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M08-multivariable-calculus.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M08-multivariable-calculus.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M08-multivariable-calculus.ipynb)

[← M07](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M09 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M09-gradients-and-hessians.md)

**The hydrogen density is largest at the proton. Why is the most probable radius one bohr away?** Build the integral that answers this question. Then differentiate a real H₂ density in three dimensions, including a term that a plot along the bond alone cannot recover.

M01 supplies coordinates and M02 the squared amplitude. We derive the integration weights, code the product rule for atomic orbitals and compare the result with PySCF's numerical integration module. Use bohr for lengths throughout.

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

## 1 · A derivative is a local measurement

Take a scalar function $f(x,y,z)$. To measure its x slope, keep y and z fixed and divide the change by a small displacement. The limit gives $`\partial_x f`$. Collect all three slopes into the gradient. The leading change along a vector $u$ follows by adding the three coordinate changes.

```math
f(\mathbf r+h u)-f(\mathbf r)=h\sum_k u_k\partial_k f+O(h^2),
\qquad D_u f=u\cdot\nabla f.
```

For a unit vector the dot product is largest when $u$ points along the gradient. If the gradient vanishes, inspect curvature. The Laplacian $`\nabla^2 f=\partial_{xx}f+\partial_{yy}f+\partial_{zz}f`$ sums three curvatures. On a bond axis there can be nonzero transverse curvature even where both transverse slopes vanish.

## 2 · Convert a spatial integral into a radial integral

Let $r$ be distance from the nucleus, $`\theta`$ the angle from the positive z axis and $`\phi`$ the azimuth. A small spherical box has edge lengths $dr$, $`r\,d\theta`$ and $`r\sin\theta\,d\phi`$. Their product gives the local volume. Integrating over direction gives $`\int_0^\pi\sin\theta\,d\theta=2`$ and $`\int_0^{2\pi}d\phi=2\pi`$.

```math
d^3r=r^2\sin\theta\,dr\,d\theta\,d\phi,\qquad
\int f(r)\,d^3r=4\pi\int_0^\infty r^2 f(r)\,dr.
```

The reduced expression applies directly to a spherically symmetric function. A molecular density usually depends on direction too. We will use a full atom-centred integration grid for H₂.

Take $`\psi(r)=A e^{-\zeta r}`$ with positive inverse length $`\zeta`$. Squaring doubles the exponent. To normalize it, define $`I_n(a)=\int_0^\infty r^n e^{-ar}dr`$. Integration by parts gives $`I_0=1/a`$ and $`I_n=n I_{n-1}/a`$ for positive integer $n$, since the boundary term vanishes. Hence $`I_2=2/a^3`$.

```math
1=4\pi A^2\frac{2}{(2\zeta)^3},\quad
A=\sqrt{\zeta^3/\pi},\quad
P(r)=4\pi r^2|\psi(r)|^2=4\zeta^3r^2e^{-2\zeta r}.
```

$P(r)dr$ is the probability of a thin shell. It has one power of inverse length in $P$, versus three in $`\rho`$. Differentiating gives $`P'(r)=8\zeta^3r(1-\zeta r)e^{-2\zeta r}`$. The positive maximum is at $`1/\zeta`$, while the mean is $`4\zeta^3 I_3(2\zeta)=3/(2\zeta)`$. Hydrogen's exact nonrelativistic 1s orbital for a fixed proton has $`\zeta=1`$ in atomic units. Other slider settings describe scaled trial functions.

```python
def radial(r,zeta):
    density = zeta**3/np.pi*np.exp(-2*zeta*r)
    return density,4*np.pi*r**2*density

r = np.linspace(0,20,2001)
rho,P = radial(r,1.)
print("maximum density at",r[rho.argmax()],"bohr")
print("maximum shell probability per unit radius at",r[P.argmax()],"bohr")
np.testing.assert_allclose(r[P.argmax()],1.)
```

```text
maximum density at 0.0 bohr
maximum shell probability per unit radius at 1.0 bohr
```

## 3 · Derive a quadrature rule from three samples

Approximate the integrand over two equal intervals by a parabola. About the centre let $p(t)=a+bt+ct^2$. At $-h,0,h$ we know $`p_-,p_0,p_+`$. Adding the outer two values eliminates $b$ and gives $`c=(p_-+p_+-2p_0)/(2h^2)`$. The odd term integrates to zero.

```math
\int_{-h}^h p(t)\,dt=2ha+\frac{2h^3}{3}c
=\frac h3(p_-+4p_0+p_+).
```

Join consecutive pairs of panels. Shared endpoints receive weight two, midpoints weight four and the two global endpoints weight one. Test this implementation first with a cubic, whose odd contribution about each centre also cancels.

```python
def simpson(values, h):
    """Integrate equally spaced samples over an even number of panels."""
    y = np.asarray(values)
    if y.ndim != 1 or y.size < 3 or y.size % 2 == 0 or h <= 0:
        raise ValueError("Need an odd sample count ≥ 3 and positive spacing")
    return h*(y[0]+y[-1]+4*y[1:-1:2].sum()+2*y[2:-1:2].sum())/3

u = np.linspace(0,2,11)
np.testing.assert_allclose(simpson(u**3,.2),4)
print("integral, mean radius",simpson(P,.01),simpson(r*P,.01))
np.testing.assert_allclose(simpson(P,.01),1,atol=1e-8,rtol=0)
np.testing.assert_allclose(simpson(r*P,.01),1.5,atol=1e-8,rtol=0)
```

```text
integral, mean radius 1.00000000266624 1.4999999986672279
```

### Separate the tail error from the panel error

No finite grid reaches infinity. Integrate by parts twice from the last point $R$ to infinity. With $`x=2\zeta R`$ the missing probability is $e^{-x}(1+x+x^2/2)$. This exact tail lets us compare a numerical integral with the correct finite-domain value. A smaller step cannot restore a missing tail.

```python
def tail(R,zeta):
    x = 2*zeta*R
    return np.exp(-x)*(1+x+x*x/2)

print("R   panels   |quadrature error|    omitted mass")
for R in [4,12]:
    for n in [40,80,160,320,640]:
        rr = np.linspace(0,R,n+1)
        estimate = simpson(radial(rr,1)[1],R/n)
        missing = tail(R,1)
        print(f"{R:2d} {n:6d}       {abs(estimate-(1-missing)):.3e}      {missing:.3e}")
```

```text
R   panels   |quadrature error|    omitted mass
 4     40       2.621e-05      1.375e-02
 4     80       1.658e-06      1.375e-02
 4    160       1.039e-07      1.375e-02
 4    320       6.501e-09      1.375e-02
 4    640       4.064e-10      1.375e-02
12     40       1.874e-03      1.182e-08
12     80       1.303e-04      1.182e-08
12    160       8.363e-06      1.182e-08
12    320       5.262e-07      1.182e-08
12    640       3.294e-08      1.182e-08
```

For a smooth function the leading composite Simpson error is proportional to $h^4$, so halving the step eventually reduces it by roughly sixteen until roundoff matters. At fixed $n$, lengthening the domain also coarsens the resolution.

## 4 · Differentiate a molecular density

Build neutral H₂ at 1.4 bohr with a cc-pVDZ restricted Hartree–Fock calculation. Hold the nuclei and the resulting spin-summed density matrix fixed. We differentiate with respect to the position of an observation point. Nuclear motion in M09 will require a different derivative.

For real basis functions and a symmetric $D$, let $f$ be the column of AO values at a point, $`f_k=\partial_k f`$ and $`f_{kk}=\partial_k^2 f`$. Expand the derivative of $f^T D f$. The two terms are equal by symmetry.

```math
\begin{aligned}
\rho&=f^T D f,\\[0pt]
\partial_k\rho &= f_k^T D f+f^T D f_k=2 f_k^T D f,\\[0pt]
\partial_{kk}\rho &=2 f_{kk}^T D f + 2 f_k^T D f_k,\\[0pt]
\nabla^2\rho&=2(\nabla^2 f)^T D f+2\sum_k f_k^T D f_k.
\end{aligned}
```

The last term survives even when the orbital Laplacians are small. In the usual positive kinetic energy density convention $`\tau=\tfrac12\sum_k f_k^T D f_k`$, this term equals $`4\tau`$. The factor of two from the product rule is separate from the occupation already stored in $D$.

```python
from pyscf import dft
mol = gto.M(atom="H 0 0 -.7; H 0 0 .7",unit="Bohr",basis="cc-pvdz",verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-12)
assert mf.converged
D = (mf.mo_coeff*mf.mo_occ)@mf.mo_coeff.T
points = np.array([[0.,0.,0.],[.32,-.21,.49],[.15,.23,1.36]])
ao = dft.numint.eval_ao(mol,points,deriv=2)
print("derivative channels, points, AOs",ao.shape)
print("electrons",np.trace(D@mol.intor("int1e_ovlp")))
```

```text
derivative channels, points, AOs (10, 3, 10)
electrons 2.000000000000001
```

The first tensor axis is ordered as value, x, y, z, xx, xy, xz, yy, yz, zz. The Laplacian takes channels 4, 7 and 9. Index $g$ is a grid point and $i,j$ are AO labels. In `weighted` each row already contains the product of the value row and $D$. The contraction over $i$ leaves either one number or three slopes per point.

```python
def density_derivatives(ao, D):
    """Density, Cartesian gradient and Laplacian for real AOs and symmetric D."""
    f,df = ao[0],ao[1:4]
    lap = ao[4]+ao[7]+ao[9]
    weighted = f@D
    rho = (weighted*f).sum(axis=1)
    grad = 2*np.einsum("gi,kgi->kg",weighted,df)
    cross = np.einsum("kgi,ij,kgj->g",df,D,df)
    return rho,grad,2*((weighted*lap).sum(axis=1)+cross)

rho_m,grad,lap = density_derivatives(ao,D)
ref = dft.numint.eval_rho(mol,ao,D,xctype="MGGA",hermi=1,with_lapl=True)
print("columns are ρ, ∂x, ∂y, ∂z, Laplacian, τ\n",ref.T)
np.testing.assert_allclose(np.vstack([rho_m,grad,lap]),ref[:5],atol=1e-12)
only_ao = 2*((ao[0]@D)*(ao[4]+ao[7]+ao[9])).sum(axis=1)
np.testing.assert_allclose(lap-only_ao,4*ref[5],atol=1e-12)
```

```text
columns are ρ, ∂x, ∂y, ∂z, Laplacian, τ
 [[ 0.2593664 -0.        -0.        -0.        -1.3505688  0.       ]
 [ 0.2135582 -0.2744638  0.1801169 -0.0076369 -0.8083607  0.0631156]
 [ 0.0742495 -0.0310413 -0.0475967 -0.172308  -0.0186872  0.0554197]]
```

## 5 · Test the derivatives without derivative integrals

Rebuild only the AO **values** at displaced points and form the orbital density directly. Taylor expansions at opposite displacements give $`(f_+-f_-)/(2h)`$ for the first derivative and $`(f_+-2f_0+f_-)/h^2`$ for the second. Both have a leading $h^2$ truncation error. The second difference amplifies noise more strongly.

```python
def density_at(coords):
    C = mf.mo_coeff[:,mf.mo_occ>0]
    return 2*((mol.eval_gto("GTOval_sph",coords)@C)**2).sum(axis=1)

def differences(h):
    center = density_at(points)
    plus = np.array([density_at(points+u) for u in h*np.eye(3)])
    minus = np.array([density_at(points-u) for u in h*np.eye(3)])
    return (plus-minus)/(2*h),(plus-2*center+minus)/h**2

for h in 10.**np.arange(-1,-7,-1):
    g,d2 = differences(h)
    print(f"h={h:.0e}   max gradient error {abs(g-grad).max():.2e}   Laplacian error {abs(d2.sum(0)-lap).max():.2e}")
g,d2 = differences(1e-4)
print("midpoint curvatures xx, yy, zz",d2[:,0],"sum",d2[:,0].sum())
np.testing.assert_allclose(d2.sum(0),lap,atol=3e-6)
np.testing.assert_allclose(g,grad,atol=2e-7)
```

```text
h=1e-01   max gradient error 6.08e-03   Laplacian error 4.13e-02
h=1e-02   max gradient error 6.22e-05   Laplacian error 4.33e-04
h=1e-03   max gradient error 6.22e-07   Laplacian error 4.33e-06
h=1e-04   max gradient error 6.22e-09   Laplacian error 2.74e-08
h=1e-05   max gradient error 6.36e-11   Laplacian error 3.03e-06
h=1e-06   max gradient error 5.55e-11   Laplacian error 2.05e-04
midpoint curvatures xx, yy, zz [-0.8160217 -0.8160217  0.2814746] sum -1.350568823443865
```

At the midpoint inversion symmetry cancels the slope. Compare the sign of the axial curvature with the two transverse curvatures. The three-dimensional shape cannot be classified from a single line. The next test integrates the molecular density over space using each grid weight once. The atom-centred weights already include the relevant volume and partition factors.

```python
for level in [0,1,3]:
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    number = grid.weights@density_at(grid.coords)
    print("level, points, electrons",level,len(grid.weights),number)
np.testing.assert_allclose(number,2,atol=2e-6,rtol=0)
```

```text
level, points, electrons 0 1240 1.9975097606367205
level, points, electrons 1 4944 1.9999987514517736
level, points, electrons 3 19616 1.999999997234411
```

## 6 · Two scales to explore

The first two controls change the trial exponent and radial cutoff for **atomic hydrogen**. The vertical dotted line is the most probable radius. Shading is the included mass. The final control selects a quantity for the separate **H₂** calculation. Its horizontal coordinate is signed distance along z. It extends through both nuclei.

```python
z = np.linspace(-3,3,401)
xyz = np.column_stack([z*0,z*0,z])
di = dft.numint.eval_ao(mol,xyz,deriv=2)
molecular,g_mol,l_mol = density_derivatives(di,D)
profiles = {"Density":(molecular,"bohr⁻³"),"Slope":(g_mol[2],"bohr⁻⁴"),
            "Laplacian":(l_mol,"bohr⁻⁵")}

def calculus_view(zeta,limit,quantity):
    rr = np.linspace(0,10,801)
    radial_prob = radial(rr,zeta)[1]
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax.plot(rr,radial_prob,color=blue)
    ax.fill_between(rr,radial_prob,where=rr<=limit,color=blue,alpha=.22)
    ax.axvline(1/zeta,color=gold,ls=":")
    ax.axvline(limit,color=red,ls="--")
    ax.set(xlabel="Radius / bohr",ylabel="Shell probability / bohr",
           title=f"H  ·  included mass {1-tail(limit,zeta):.5f}")
    profile,unit = profiles[quantity]
    bx.plot(z,profile,color=blue)
    bx.axhline(0,color=".7",lw=.8)
    for c in [-.7,.7]:
        bx.axvline(c,color=gold,ls=":")
    bx.set(xlabel="z / bohr",ylabel=unit,title="H₂  ·  "+quantity)
    plt.show()

calculus_view(1.,2.5,"Laplacian")
```

![Hydrogen radial distribution and bond-axis density derivatives for H₂](figures/M08-multivariable-calculus-1.png)

```python
display(widgets.interactive(calculus_view,
    zeta=widgets.FloatSlider(min=.5,max=2.,step=.1,value=1.,description="Exponent",continuous_update=False),
    limit=widgets.FloatSlider(min=.5,max=10,step=.1,value=2.5,description="Cutoff",continuous_update=False),
    quantity=widgets.Dropdown(options=list(profiles),value="Laplacian")))
```

## 7 · Worked checks and sources

**Double the exponent.** The peak radius halves and the density at zero increases eightfold. The factor $`\zeta^3`$ compensates for the shrinking volume. Compare with uniform coordinate scaling in P05.

**Why avoid a finite difference exactly at the proton in the analytic atom?** The function $`e^{-\zeta|x|}`$ has unequal one-sided slopes at zero. Symmetric differences return zero there even though a Cartesian derivative does not exist. The finite Gaussian expansion used for H₂ is smooth at a nucleus. It cannot reproduce that cusp exactly.

Review the volume element in [OpenStax, Calculus III](https://openstax.org/books/calculus-volume-3/pages/5-5-triple-integrals-in-cylindrical-and-spherical-coordinates), the hydrogen radial distribution in [MIT 5.111 lecture 6](https://ocw.mit.edu/courses/5-111-principles-of-chemical-science-fall-2008/8a0da0346f1d611fbbd5c31a54865c2d_lecnotes06.pdf) and [Becke's multicentre integration paper](https://doi.org/10.1063/1.454033). Open [PySCF numerical integration](https://pyscf.org/_modules/pyscf/dft/numint.html) and locate the second-derivative channels in `eval_ao` and the MGGA branch of `eval_rho`. Chapter 04 uses the kinetic density built from those same first derivatives.

[← M07](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M09 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M09-gradients-and-hessians.md)
