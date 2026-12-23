# 22 · Building BLYP and solving for formaldehyde

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/22-blyp.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb)

[← 21](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [23 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/23-pw91.md)

**Can two short NumPy formulas replace the BLYP evaluator in a molecular calculation?** Derive the closed-shell Becke 1988 exchange and Lee–Yang–Parr correlation expressions, differentiate both and install a Python callback in PySCF. Use it for formaldehyde, then vary the carbonyl bond to examine the individual energy changes.

Chapter 02 explains how B3LYP mixes several terms. Here BLYP contains one complete exchange functional and one correlation functional. There is no Fock exchange. T02 supplies the weak-form GGA matrix derivation. Work in atomic units except for the input geometry.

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
from pyscf import gto, scf, lib, dft
np.set_printoptions(precision=7, suppress=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
blue, red, gold = "#125576", "#c34934", "#ba7b0c"
print("PySCF", version("pyscf"), "Libxc", dft.libxc.__version__, "NumPy", np.__version__)
```

```text
PySCF 2.15.0 Libxc 7.1.2 NumPy 2.5.5
```

## 1 · Resolve the names first

Ask the parser which numerical identifiers it uses. B88 (106) already contains local exchange. Adding `LDA_X` again double counts that contribution. The LYP correlation component (131) has its own local limit. Adding VWN to it would change the recipe.

```python
for code in ("BLYP","GGA_X_B88,GGA_C_LYP","B3LYP"):
    hybrid,parts = dft.libxc.parse_xc(code)
    print(code,"hybrid parameters",hybrid,"components",[(int(i),w) for i,w in parts])
assert [(int(i),w) for i,w in dft.libxc.parse_xc("BLYP")[1]] == [(106,1.),(131,1.)]
```

```text
BLYP hybrid parameters (0, 0, 0) components [(106, 1), (131, 1)]
GGA_X_B88,GGA_C_LYP hybrid parameters (0, 0, 0) components [(106, 1), (131, 1)]
B3LYP hybrid parameters (0, 0, 0) components [(402, 1)]
```

## 2 · Reduce B88 to two scalar inputs

Let $n$ be total electron density, $`\sigma=\nabla n\cdot\nabla n`$ and $`y=\sigma n^{-8/3}`$. The B88 correction to exchange per volume uses a separate dimensionless gradient $`x_s=|\nabla n_s|/n_s^{4/3}`$ for each spin. In the conventional notation $`\beta=0.0042`$,

```math
\Delta f_x=-\beta\sum_{s=\alpha,\beta} n_s^{4/3}
\frac{x_s^2}{1+6\beta x_s\operatorname{asinh}(x_s)} .
```

In a closed shell $`n_s=n/2`$ and $`\nabla n_s=\nabla n/2`$, so $`x_s^2=2^{2/3}y`$. The two equal contributions divided by $n$ yield

```math
\epsilon_x^{\rm B88}=-\frac34(3n/\pi)^{1/3}
-\beta(n/2)^{1/3}\frac{x^2}{1+6\beta x\operatorname{asinh}(x)}.
```

For small $x$, $`x\operatorname{asinh}x=x^2+O(x^4)`$, making the leading correction proportional to the squared gradient. In an exponential tail, $`\operatorname{asinh}x\sim\ln(2x)`$ softens the growth of the numerator. This concerns the energy density. A claim about the functional derivative would need an additional variation.

## 3 · Collect the terms of LYP

Use the gradient representation obtained after integration by parts for decaying densities. Here $r=n^{-1/3}$ differs from the uniform-gas radius by a constant factor. Define

```math
L=1+dr,\quad \delta=r(c+d/L),\quad
C_F=\frac3{10}(3\pi^2)^{2/3}.
```

The exponential weight has $`-r\,d\ln[\exp(-cr)/L]/dr=\delta`$. In the spin expression, set $`\zeta=0`$ and both squared spin gradients to $2^{2/3}y$. The local contribution is $-1/L$ inside the prefactor $a$. The kinetic-like term inside the exponential weight is $`-C_F`$. The four remaining gradient coefficients, in the order of the gradient terms in the Libxc expression, combine as

```math
\frac{1+7\delta}{72}
+\frac{5/2-\delta/18}{8}
+\frac{\delta-11}{144}
-\frac5{24}
=\frac{3+7\delta}{72}.
```

In the last term the equal-spin products and the cross-density products combine to $-(2/3-1/4)/2$. Thus the closed-shell correlation energy per particle is

```math
\epsilon_c^{\rm LYP}=\frac aL\left[-1+
b e^{-cr}\left(-C_F+\frac{3+7\delta}{72}y\right)\right].
```

The constants are $a=0.04918$, $b=0.132$, $c=0.2533$ and $d=0.349$. At fixed density LYP is affine in $`\sigma`$. Its second partial with respect to $`\sigma`$ vanishes. Other second derivatives need not vanish.

```python
def blyp_parts(n, sigma):
    """Closed-shell B88 and LYP per electron. n > 0 and sigma = |grad n|²."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n.real > 0) & (sigma.real >= 0) & np.isfinite(n) & np.isfinite(sigma)):
        raise ValueError("Require positive density and nonnegative gradient square")
    beta = .0042
    y = sigma/n**(8/3)
    x = np.sqrt(2**(2/3)*y)
    ex = -.75*(3*n/np.pi)**(1/3)-beta*(n/2)**(1/3)*x**2/(1+6*beta*x*np.arcsinh(x))
    a,b,c,d = .04918,.132,.2533,.349
    r = n**(-1/3)
    L = 1+d*r
    delta = r*(c+d/L)
    cf = .3*(3*np.pi**2)**(2/3)
    ec = a*(-1+b*np.exp(-c*r)*(-cf+(3+7*delta)*y/72))/L
    return ex,ec

n = np.array([.003,.08,1.])
s = .8*n**(8/3)
x0,c0 = blyp_parts(n,0.)
x1,c1 = blyp_parts(n,s)
x2,c2 = blyp_parts(n,2*s)
np.testing.assert_allclose(c2-2*c1+c0,0.,atol=1e-15)
np.testing.assert_allclose(x0,-.75*(3*n/np.pi)**(1/3))
print("second differences for B88 and LYP",x2-2*x1+x0,c2-2*c1+c0)
```

```text
second differences for B88 and LYP [0.0000255 0.0000762 0.0001768] [-0.  0.  0.]
```

## 4 · Differentiate the volume energy

Libxc returns $`\epsilon=f/n`$ but its `vrho` and `vsigma` differentiate $f$. For $`\epsilon=\epsilon_x+\epsilon_c`$ the required arrays are

```math
f_n=\epsilon+n\,\partial_n\epsilon,\qquad
f_\sigma=n\,\partial_\sigma\epsilon .
```

Differentiate the explicit NumPy formulas with a complex step. Taylor expansion leaves $`\mathrm{Im}\,\epsilon(x+ih)/h=\epsilon'(x)+O(h^2)`$. No perturbed values are sent to Libxc. The B88 combination $`x\operatorname{asinh}x`$ has a regular series in $x^2$ at zero. Verify the zero-gradient limit **and** a spread of finite gradients. A direct check of LYP alone follows from $`\partial_\sigma y=n^{-8/3}`$.

```python
def gga_partials(recipe,n,sigma):
    """Return energy per electron and volume partials for an analytic GGA recipe."""
    h = 1e-24
    e = sum(recipe(n,sigma))
    dn = np.imag(sum(recipe(n+1j*h,sigma)))/h
    ds = np.imag(sum(recipe(n,sigma+1j*h)))/h
    return e,e+n*dn,n*ds

n = np.geomspace(1e-5,10.,61)
sigma = n**(8/3)*np.linspace(0,8,len(n))**2
fields = np.array([n,np.sqrt(sigma),0*n,0*n])
for part,code in enumerate(("GGA_X_B88","GGA_C_LYP")):
    custom = lambda n,s: (blyp_parts(n,s)[part],)
    our = gga_partials(custom,n,sigma)
    eps,v,_,_ = dft.libxc.eval_xc(code,fields,deriv=1)
    for name,val,ref in zip(("exc","vrho","vsigma"),our,(eps,*v)):
        print(code,name,"max scaled difference",np.max(abs(val-ref)/(1+abs(ref))))
        np.testing.assert_allclose(val,ref,rtol=2e-10,atol=2e-11)

r = n**(-1/3)
L = 1+.349*r
delta = r*(.2533+.349/L)
analytic = .04918*.132*np.exp(-.2533*r)*(3+7*delta)*n**(-5/3)/(72*L)
np.testing.assert_allclose(our[2],analytic,rtol=2e-12)
```

```text
GGA_X_B88 exc max scaled difference 2.723175470496596e-16
GGA_X_B88 vrho max scaled difference 3.708245100517349e-16
GGA_X_B88 vsigma max scaled difference 1.651155581120636e-15
GGA_C_LYP exc max scaled difference 1.342988831230134e-17
GGA_C_LYP vrho max scaled difference 6.332731078511204e-17
GGA_C_LYP vsigma max scaled difference 1.6470697737732428e-15
```

## 5 · Install a restricted GGA callback

The driver delivers rows $`(n,n_x,n_y,n_z)`$ in blocks. Form $`\sigma`$ by summing the last three squares at each point. Return the energy per electron and two **unweighted** partials. PySCF contracts these with the AO products and gradients. If we passed the weights too, quadrature would be applied twice.

Exclude densities below $10^{-14}$ to keep negative powers away from vacuum. This explicit convention has negligible effect here and must be reconsidered for diffuse systems. Reject unsupported spin and derivative orders. Response theory would need second derivatives.

```python
def python_blyp(xc_code,rho,spin=0,relativity=0,deriv=1,omega=None,verbose=None):
    if spin or deriv > 1:
        raise NotImplementedError("Closed-shell BLYP through first derivatives")
    n = rho[0]
    keep = n > 1e-14
    sigma = (rho[1:4,keep]**2).sum(axis=0)
    e,dn,ds = np.zeros((3,len(n)))
    e[keep],dn[keep],ds[keep] = gga_partials(blyp_parts,n[keep],sigma)
    return e,((dn,ds) if deriv else None),None,None

def carbonyl(R,custom=True):
    # Chosen planar geometry. Only the oxygen coordinate varies.
    atom = f"C 0 0 0; O {R} 0 0; H -.58 .94 0; H -.58 -.94 0"
    m = gto.M(atom=atom,unit="Angstrom",basis="6-31g",verbose=0)
    mf = dft.RKS(m)
    mf.xc = "BLYP"
    mf.grids.level = 1
    mf.small_rho_cutoff = 0.
    mf.conv_tol = 1e-11
    if custom:
        mf.define_xc_(python_blyp,"GGA",hyb=0.)
    mf.kernel()
    assert mf.converged
    return mf

ref = carbonyl(1.20,False)
mine = carbonyl(1.20)
D = mine.make_rdm1()
print("built-in and custom totals",ref.e_tot,mine.e_tot)
print("maximum density difference",abs(D-ref.make_rdm1()).max())
np.testing.assert_allclose(mine.e_tot,ref.e_tot,atol=2e-8,rtol=0)
np.testing.assert_allclose(D,ref.make_rdm1(),atol=2e-6,rtol=0)
```

```text
built-in and custom totals -114.43429270277005 -114.43429270277
maximum density difference 5.458689056325738e-13
```

## 6 · Reconstruct the converged energy by component

From each converged density build the one-electron term, Hartree half, B88, LYP and nuclear repulsion. Summing the first four gives the electronic energy. There is no nonlocal exchange contribution. Always evaluate the components for the same density and grid.

```math
E_{\rm tot}=\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}(DJ)+
\sum_g w_g n_g(\epsilon_{x,g}+\epsilon_{c,g})+E_{NN}.
```

The label BLYP on the object tells PySCF the intended functional. The callback provides the pointwise recipe. Test the converged result again by integrating the explicit functions outside the driver.

```python
def components(mf):
    m,D = mf.mol,mf.make_rdm1()
    ao = dft.numint.eval_ao(m,mf.grids.coords,deriv=1)
    rho = dft.numint.eval_rho(m,ao,D,xctype="GGA")
    use = rho[0]>1e-14
    n = rho[0,use]
    ex,ec = blyp_parts(n,(rho[1:,use]**2).sum(axis=0))
    mass = mf.grids.weights[use]*n
    terms = [np.trace(D@mf.get_hcore()),.5*np.trace(D@mf.get_j(dm=D)),
             mass@ex,mass@ec,m.energy_nuc()]
    np.testing.assert_allclose(sum(terms),mf.e_tot,atol=2e-8,rtol=0)
    return np.array(terms)

print("one-body, Hartree, B88, LYP, nuclei / Eh",components(mine))
lengths = np.round(np.linspace(1.08,1.44,10),2)
scan = np.array([components(mine if R==1.20 else carbonyl(R)) for R in lengths])
total = scan.sum(axis=1)
print("lowest sampled C–O distance / Å",lengths[total.argmin()])
print("distance and energy above sampled minimum / mEh")
print(np.column_stack([lengths,1000*(total-total.min())]))
```

```text
one-body, Hartree, B88, LYP, nuclei / Eh [-217.5181189   86.3685852  -14.148223    -0.540402    31.403866 ]
```

```text
lowest sampled C–O distance / Å 1.24
distance and energy above sampled minimum / mEh
[[ 1.08      51.2468318]
 [ 1.12      26.7139589]
 [ 1.16      11.2474881]
 [ 1.2        2.8678094]
 [ 1.24       0.       ]
 [ 1.28       1.4007848]
 [ 1.32       6.0784808]
 [ 1.36      13.2352681]
 [ 1.4       22.2378847]
 [ 1.44      32.5894216]]
```

### Read a cancellation in formaldehyde

At the reference geometry the B88 exchange term is about $-14.14822$ hartree and LYP correlation about $-0.54040$ hartree. Summing them with the one-electron, Hartree and nuclear terms gives about $-114.43429$ hartree. In the saved run the independently converged densities agree to better than $10^{-10}$ in the largest matrix entry.

The lowest sampled total occurs at 1.24 Å. The neighboring energies at 1.20 and 1.28 Å are respectively 2.868 and 1.401 millihartree above it. A three-point estimate of the curvature is $`(0.002868+0.001401)/(0.04)^2\approx2.67`$ hartree per square ångström. The unequal heights also suggest the fitted minimum would lie a little beyond 1.24 Å. Before interpreting that displacement, refine both the scan spacing and the quadrature.

## 7 · Explore a carbonyl stretch

The total energy uses the lowest sampled geometry as its zero. The right panel uses 1.20 Å as its reference and shows individual component changes. Compare the signs. The individual terms need not be stationary at the minimum of their sum.

```python
def blyp_view(distance):
    j = np.argmin(abs(lengths-distance))
    changes = 1000*(scan-scan[np.argmin(abs(lengths-1.20))])
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    y = 1000*(total-total.min())
    l.plot(lengths,y,"o-",color=blue,ms=4)
    l.scatter(distance,y[j],color=red,s=70,zorder=3)
    l.set(title=f"Formaldehyde · {distance:.2f} Å",ylabel="Above sampled minimum / mEh")
    for i,color,name in [(2,blue,"B88"),(3,red,"LYP")]:
        r.plot(lengths,changes[:,i],color=color,label=name)
        r.scatter(distance,changes[j,i],color=color)
    r.axhline(0,color=".5",ls=":")
    r.set(title="Components relative to 1.20 Å",ylabel="Energy change / mEh")
    for ax in (l,r): ax.set_xlabel("C–O distance / Å")
    r.legend()
    plt.show()

blyp_view(1.32)
```

![B88 and LYP contributions to a formaldehyde carbonyl stretch and the BLYP energy curve](figures/22-blyp-1.png)

```python
display(widgets.interactive(blyp_view,distance=widgets.SelectionSlider(
    options=list(lengths),value=1.32,description="C–O / Å",continuous_update=False)))
```

## 8 · Diagnose and extend

**What if `vrho` lacks the energy-per-particle term?** A single energy evaluation can still agree exactly. The predicted derivative and the orbital optimization then use the wrong potential. The independent density comparison is more revealing than an energy test on a frozen density.

**What can the minimum tell us?** The hydrogen coordinates, basis and grid were fixed. The lowest sample is a point on a constrained scan. An equilibrium structure needs optimization of the remaining coordinates and a curvature check. A vibrational frequency also requires a mass convention.

**Reading and source tour.** Start with [Becke's exchange](https://doi.org/10.1103/PhysRevA.38.3098) and [Lee, Yang and Parr](https://doi.org/10.1103/PhysRevB.37.785). Compare the Libxc expressions for [B88](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_x_b88.mpl) and [LYP](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_c_lyp.mpl) with [PySCF's callback interface](https://pyscf.org/_modules/pyscf/dft/libxc.html#define_xc_) and the [complex-step method](https://doi.org/10.1145/838250.838251).

[← 21](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [23 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/23-pw91.md)
