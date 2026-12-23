# T02 · Functional derivatives and the exchange potential of water

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T02-functional-derivatives.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T02-functional-derivatives.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T02-functional-derivatives.ipynb)

[← T01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T01-wavefunction-to-density.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T03 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md)

**Which derivative does Libxc actually return?** Rotate an occupied water orbital towards an empty one. This moves charge while keeping ten electrons. Predict the change of PBE exchange three ways, then turn off one term and watch the numerical test fail.

Read M08 for spatial gradients, M09 for directional derivatives and P05 for the fixed-electron-number constraint. We use unpolarized PBE **exchange only** on a frozen RHF reference. Changing the orbitals is a probe of a functional. No self-consistency assumption enters the test.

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

## 1 · From one number to a field

A functional maps a density to a scalar. For an admissible path $`n_t`$ with $`n_0=n`$ and $`\dot n_0=\eta`$, assume the first variation has a local potential representation,

```math
\left.\frac{d E[n_t]}{dt}\right|_0
=\int v(\mathbf r)\eta(\mathbf r)\,d^3r,\qquad
v=\frac{\delta E}{\delta n}.
```

The variation $`\eta`$ is a field. By contrast $`\nabla n`$ measures how the **same** field changes as we move through ordinary space. At fixed electron number $`\int\eta=0`$. Adding any constant to $v$ leaves the derivative unchanged. A direction with nonzero integral tests a different extension of the problem.

Start with local exchange $`f=-C_x n^{4/3}`$ per unit volume. Taylor expansion gives $`v=-4C_x n^{1/3}/3`$. The energy per electron is only $`-C_x n^{1/3}`$. On a grid $`\partial E/\partial n_g=w_g v_g`$ for a local functional. The quadrature weight belongs to the discrete derivative. Libxc has no knowledge of our grid weights.

## 2 · Vary a gradient functional before discretizing

Write $`E=\int f(n,\sigma)`$ with $`\sigma=\nabla n\cdot\nabla n`$. The variation of a squared vector is twice its dot product with the vector variation. Assuming the spatial and path derivatives commute,

```math
\dot\sigma=2\nabla n\cdot\nabla\eta,\qquad
\dot E=\int [f_n\eta+2f_\sigma\nabla n\cdot\nabla\eta]\,d^3r.
```

Use $`\nabla\cdot(\eta\mathbf a)=\mathbf a\cdot\nabla\eta+\eta\nabla\cdot\mathbf a`$ with $`\mathbf a=2f_\sigma\nabla n`$. For decaying molecular densities and variations with vanishing surface flux, the divergence theorem removes the boundary term. This gives the multiplicative potential

```math
v=f_n-\nabla\cdot(2f_\sigma\nabla n).
```

The earlier integral is the weak form and directly accepts AO products as tests. It avoids a numerical divergence on an irregular grid. We will compare energies and derivatives on a fixed grid so that differentiation introduces no change of weights or point locations.

## 3 · Differentiate PBE exchange by hand

Define $u=s^2$ in terms of the local Fermi wave vector $`k_F=(3\pi^2 n)^{1/3}`$. Use $u$ directly to avoid taking a derivative of a square root at zero gradient.

```math
\begin{aligned}
u&=\frac{\sigma}{4k_F^2n^2}=b\sigma n^{-8/3},\quad
b=\frac{1}{4(3\pi^2)^{2/3}},\\[0pt]
F(u)&=1+\kappa-\frac{\kappa}{1+\mu u/\kappa},
\qquad F'(u)=\frac{\mu}{(1+\mu u/\kappa)^2},\\[0pt]
f&=-C_x n^{4/3}F(u),\qquad C_x=\tfrac34(3/\pi)^{1/3}.
\end{aligned}
```

At fixed $`\sigma`$, $`\partial_n u=-8u/(3n)`$. At fixed $n$, $`\partial_\sigma u=b n^{-8/3}`$. Apply the product rule before substituting numbers.

```math
f_n=-\frac{C_x n^{1/3}}{3}(4F-8uF'),\qquad
f_\sigma=-C_x b n^{-4/3} F'.
```

A zero gradient recovers local exchange and its local derivative. The partial $`f_\sigma`$ need not vanish there. The linear change of $`\sigma`$ vanishes instead.

```python
from pyscf import dft
def pbe_x_partials(rho, sigma):
    """Spin-unpolarized PBE exchange per volume and partials at positive density."""
    r,s = np.broadcast_arrays(np.asarray(rho,float),np.asarray(sigma,float))
    if not np.all((r > 0) & (s >= 0) & np.isfinite(r) & np.isfinite(s)):
        raise ValueError("Require positive density and nonnegative gradient square")
    cx = .75*(3/np.pi)**(1/3)
    mu,k = .2195149727645171,.804
    b = 1/(4*(3*np.pi**2)**(2/3))
    u = b*s/r**(8/3)
    t = 1+mu*u/k
    F = 1+k-k/t
    dF = mu/t**2
    f = -cx*r**(4/3)*F
    fr = -cx*r**(1/3)*(4*F-8*u*dF)/3
    fs = -cx*b*r**(-4/3)*dF
    return f,fr,fs

r0 = np.array([.001,.2,2.])
f0,v0,s0 = pbe_x_partials(r0,0.)
np.testing.assert_allclose(v0,4*f0/(3*r0))
print("columns n, f/n, f_n, f_sigma at zero gradient")
print(np.column_stack((r0,f0/r0,v0,s0)))
```

```text
columns n, f/n, f_n, f_sigma at zero gradient
[[  0.001      -0.0738559  -0.0984745 -42.3488753]
 [  0.2        -0.4319118  -0.5758824  -0.0362078]
 [  2.         -0.9305257  -1.240701   -0.0016806]]
```

## 4 · Build an admissible direction in water

Use the rounded equilibrium geometry with the bisector along $x$. Select the occupied–virtual pair with largest absolute $x$ transition integral. Fix the phase for a reproducible direction. Replace just one doubly occupied orbital $i$ by $`\phi_i(t)=\phi_i\cos t+\phi_a\sin t`$. Orthogonality to the other occupied orbitals is preserved. For real orbitals,

```math
n_t=n+4\sin t\cos t\,\phi_i\phi_a
+2\sin^2t(\phi_a^2-\phi_i^2),\qquad
\eta=4\phi_i\phi_a.
```

Thus $`\int\eta=4\langle i|a\rangle=0`$. The exact path remains nonnegative even where a linear extrapolation $`n+t\eta`$ would go negative. The same formula holds for each spatial derivative after applying the product rule to the orbital products.

```python
m = gto.M(atom="O 0 0 0; H .586527095487 .757209882569 0; H .586527095487 -.757209882569 0",
          unit="Angstrom",basis="6-31g",verbose=0)
mf = scf.RHF(m).run(conv_tol=1e-12)
assert mf.converged
C = mf.mo_coeff.copy()
occ,vir = C[:,:5],C[:,5:]
tx = occ.T@m.intor("int1e_r",comp=3)[0]@vir
i,a = np.unravel_index(abs(tx).argmax(),tx.shape)
u = occ[:,i]
v = vir[:,a]*np.sign(tx[i,a])
dP = 2*(np.outer(u,v)+np.outer(v,u))
print("MO indices from zero",i,5+a,"charge derivative",np.trace(mf.get_ovlp()@dP))
grid = dft.gen_grid.Grids(m)
grid.level = 2
grid.build()
X = dft.numint.eval_ao(m,grid.coords,deriv=1)
w = grid.weights
print("AO array (value,x,y,z) × grid × AO",X.shape)
```

```text
MO indices from zero 2 7 charge derivative -1.7763568394002505e-15
AO array (value,x,y,z) × grid × AO (4, 21952, 13)
```

Index 0 stores the value and indices 1 through 3 store the spatial derivatives. For any pair of such arrays compute a product with its three derivatives. The following arrays each hold four rows. We remove reference points in the far tail once to avoid underflow in negative powers. Every method below uses that same fixed subset.

```python
def product(x,y):
    return np.vstack((x[0]*y[0],x[1:]*y[0]+x[0]*y[1:]))

base = 2*sum(product(X@c,X@c) for c in occ.T)
delta = 4*product(X@u,X@v)
quad = 2*(product(X@v,X@v)-product(X@u,X@u))
mask = base[0] > 1e-10
X,w = X[:,mask,:],w[mask]
base,delta,quad = [f[:,mask] for f in (base,delta,quad)]
def path(t):
    return base+np.sin(t)*np.cos(t)*delta+np.sin(t)**2*quad

print("grid N and directional charge",w@base[0],w@delta[0])
np.testing.assert_allclose(w@delta[0],0.,atol=2e-5)
np.testing.assert_allclose(base,dft.numint.eval_rho(m,X,mf.make_rdm1(),xctype="GGA"),atol=1e-10)
```

```text
grid N and directional charge 9.999998837209166 7.023526461640006e-08
```

## 5 · Test the array interface and assemble the AO derivative

For an arbitrary real symmetric $`\delta P`$, insert $`\eta=\sum_{\mu\nu}\chi_\mu\chi_\nu\delta P_{\mu\nu}`$ into the weak form. Collect coefficients of the independent matrix entries before enforcing symmetry.

```math
V_{\mu\nu}=\sum_g w_g\left[
f_n X_\mu X_\nu+
2 f_\sigma\sum_k n_k(X_{\mu,k}X_\nu+X_\mu X_{\nu,k})\right]_g .
```

The second term contains two AO contributions. Build one and add its transpose. The local term appears once. Libxc's `exc` is $f/n$ and the first two `vxc` arrays are $`f_n`$ and $`f_\sigma`$. Neither array alone is the strong-form potential.

```python
def parts(fields):
    return pbe_x_partials(fields[0],(fields[1:]**2).sum(axis=0))

f,fr,fs = parts(base)
exc,vxc,_,_ = dft.libxc.eval_xc("GGA_X_PBE",base,spin=0,deriv=1)
for ours,ref in zip((f/base[0],fr,fs),(exc,vxc[0],vxc[1])):
    np.testing.assert_allclose(ours,ref,rtol=2e-9,atol=1e-11)

local = w@(fr*delta[0])
gradient = w@(2*fs*(base[1:]*delta[1:]).sum(axis=0))
slope = local+gradient
A = X[0]
V0 = A.T@((w*fr)[:,None]*A)
B = sum(X[k].T@((2*w*fs*base[k])[:,None]*A) for k in (1,2,3))
V = V0+B+B.T
print("exchange / Eh",w@f)
print("local, gradient, total / Eh per radian",local,gradient,slope)
np.testing.assert_allclose(np.trace(V@dP),slope,atol=1e-11,rtol=0)
np.testing.assert_allclose(4*u@V@v,slope,atol=1e-11,rtol=0)
print("constant shift test",np.trace((V+3*mf.get_ovlp())@dP)-slope)
```

```text
exchange / Eh -8.934634794438102
local, gradient, total / Eh per radian -0.12818151087151003 -0.09175909480901362 -0.21994060568052365
constant shift test 0.0
```

## 6 · Measure the error that survives step refinement

Taylor-expand $E(t)$ around zero. The constant and second-order terms cancel in $[E(h)-E(-h)]/(2h)$. The first neglected term is $h^2 E'''(0)/6$. Very small steps amplify floating-point cancellation. A missing gradient contribution gives an entirely different pattern. Its error tends to $`|\mathrm{gradient}|`$ before roundoff dominates.

```python
def energy(t):
    return w@parts(path(t))[0]

steps = 10.**(-np.arange(1,11))
fd = np.array([(energy(h)-energy(-h))/(2*h) for h in steps])
print("h, central derivative, absolute error")
for h,d in zip(steps,fd):
    print(f"{h:.0e}  {d: .10f}  {abs(d-slope):.3e}")
assert np.min(abs(fd-slope)) < 1e-7 and abs(gradient) > 1e-5
angles = np.linspace(-.14,.14,71)
curve = np.array([energy(t) for t in angles])-energy(0.)
```

```text
h, central derivative, absolute error
1e-01  -0.2193263416  6.143e-04
1e-02  -0.2199344126  6.193e-06
1e-03  -0.2199405437  6.194e-08
1e-04  -0.2199406051  6.187e-10
1e-05  -0.2199406056  4.140e-11
1e-06  -0.2199406044  1.285e-09
1e-07  -0.2199405991  6.614e-09
1e-08  -0.2199405991  6.614e-09
1e-09  -0.2199405102  9.543e-08
1e-10  -0.2199307403  9.865e-06
```

```python
def derivative_view(power,include_gradient):
    pred = slope if include_gradient else local
    j = power-1
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    a.plot(angles,1000*curve,color=blue,label="Energy change")
    a.plot(angles,1000*angles*pred,color=red,ls="--",label="Linear prediction")
    a.set(title="Water · PBE exchange",xlabel="Rotation / rad",ylabel="ΔE / mEh")
    a.legend()
    err = abs(fd-pred)
    b.loglog(steps,err,"o-",color=blue)
    b.scatter(steps[j],err[j],color=red,s=85,zorder=3)
    b.set(title=f"h = {steps[j]:.0e} · error {err[j]:.2e}",xlabel="Step / rad",ylabel="Slope error / Eh rad⁻¹")
    b.invert_xaxis()
    plt.show()

derivative_view(5,True)
```

![Water exchange energy along an orbital rotation and finite difference errors with both terms or just the local term](figures/T02-functional-derivatives-1.png)

```python
display(widgets.interactive(derivative_view,
    power=widgets.IntSlider(min=1,max=10,value=5,description="−log₁₀ h",continuous_update=False),
    include_gradient=widgets.Checkbox(value=True,description="Include gradient term")))
```

### Read the discrepancy in physical units

The saved run gives about $-0.12818$ from the local partial and $-0.09176$ from the gradient term, both in hartree per radian. At a rotation of $10^{-3}$ radians the first-order change is about $-0.220$ millihartree. Omitting the gradient loses roughly 42 percent of this response. At the same step the full central slope misses its target by only about $`6.2\times10^{-8}`$ hartree per radian. These two errors differ by six orders of magnitude.

**Why does the grid integral of the directional charge differ slightly from zero?** In the AO metric the constraint follows algebraically. The grid replaces $S$ by $`S_{\rm grid}=X^T\mathrm{diag}(w)X`$ on a truncated set of points. The residual is $`\mathrm{Tr}[(S_{\rm grid}-S)\dot P]`$. Increasing the integration level and varying the tail cutoff test this error independently of the rotation step.

## 7 · Two diagnostic exercises

**Why can the tangent look plausible when it is wrong?** At the origin both lines pass through the same energy. Use the error panel to resolve the slopes. Switch off the gradient term and decrease the step. The plateau estimates the missing contribution directly.

**Why does a converged RHF state have a nonzero exchange slope?** RHF makes its own total energy stationary against these rotations. A single PBE ingredient has no such condition. T05 derives the stationarity of a complete Kohn–Sham energy.

**Reading and source tour.** See [Perdew, Burke and Ernzerhof](https://doi.org/10.1103/PhysRevLett.77.3865) for the enhancement factor. Read [Libxc's interface in PySCF](https://pyscf.org/_modules/pyscf/dft/libxc.html#eval_xc) alongside [`eval_rho`, `eval_mat` and `nr_rks`](https://pyscf.org/_modules/pyscf/dft/numint.html). Follow the same factors through the full exchange and correlation calculation in [chapter 01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md).

[← T01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T01-wavefunction-to-density.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T03 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md)
