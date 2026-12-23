# 25 · TPSS and the kinetic energy density in water

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/25-tpss.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb)

[← 24](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/metahybrid/__init__.py) · [26 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md)

**Can two points with the same density and gradient require different exchange energies?** TPSS adds a measure of how occupied orbitals share the density. Build its exchange, correlation and orbital matrix for bent H₂O. Then delete one contribution and see which derivative check fails.

Start with the real, closed-shell conventions of 04 and 23. The molecule is deliberately distorted. A single RHF/cc-pVDZ determinant supplies orbitals throughout. The task is to differentiate TPSS at a known state, so there is no feedback from orbital relaxation. All fields use atomic units.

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

## 1 · From occupied columns to three invariants

For $`\psi_i=\sum_\mu C_{\mu i}\chi_\mu`$, expand the occupied sum, including both electrons in every spatial orbital. On a grid write $`v_{g\mu}=\chi_\mu(\mathbf r_g)`$ and $`G_{kg\mu}=\partial_k\chi_\mu(\mathbf r_g)`$. The density matrix is $`D=2C_o C_o^T`$. Suppress the point index to get

```math
n=vDv^T,\quad n_k=2G_kDv^T,\quad \sigma=\sum_k n_k^2,\quad
\tau=\frac12\sum_k G_kDG_k^T.
```

The factor two in the gradient comes from the product rule. The half in the positive kinetic density comes from the kinetic operator after integration by parts. Thus integrating $`\tau`$ must recover the AO kinetic trace. This catches a missing spin factor even if the density integrates correctly.

```python
def fields(ao, dm):
    """Return n, gradient (3, points), squared gradient and positive kinetic density."""
    v, g = ao[0], ao[1:4]
    u = v @ dm
    n = (v*u).sum(axis=1)
    grad = 2*np.einsum("kgi,gi->kg", g, u)
    sigma = (grad**2).sum(axis=0)
    tau = .5*((g @ dm)*g).sum(axis=(0,2))
    return n, grad, sigma, tau

mol = gto.M(atom="O 0 0 0; H .591029569182 .927730590394 0; H .591029569182 -.927730590394 0",
            basis="cc-pvdz", unit="Angstrom", verbose=0)
hf = scf.RHF(mol).run(conv_tol=1e-12)
assert hf.converged
C = hf.mo_coeff[:,hf.mo_occ>0]
D = 2*C@C.T
grid = dft.gen_grid.Grids(mol)
grid.level = 2
grid.build()
ao = dft.numint.eval_ao(mol,grid.coords,deriv=1)
n,grad,sigma,tau = fields(ao,D)
w = grid.weights
T = np.sum(D*mol.intor("int1e_kin"))
print("AO shape",ao.shape,"electrons",w@n,"T grid / AO",w@tau,T)
np.testing.assert_allclose([w@n,w@tau],[10,T],atol=2e-4,rtol=0)
keep = (n>1e-11) & (w!=0)
n,grad,sigma,tau,ao,w = n[keep],grad[:,keep],sigma[keep],tau[keep],ao[:,keep],w[keep]
```

```text
AO shape (4, 21952, 24) electrons 10.000003725599553 T grid / AO 75.54754144683557 75.54754144583987
```

## 2 · Measure orbital overlap without choosing localized orbitals

Cauchy–Schwarz applied to $`\nabla n=2\sum_i f_i\psi_i\nabla\psi_i`$ gives $`\sigma\le 8n\tau`$. Equality holds for a single real occupied orbital wherever $`n\gt 0`$. Introduce

```math
k_F=(3\pi^2 n)^{1/3},\quad p=\frac{\sigma}{4 k_F^2 n^2},\quad
\tau_W=\frac{\sigma}{8n},\quad \tau_U=\frac{3}{10}k_F^2 n,
```

```math
z=\frac{\tau_W}{\tau},\qquad \alpha=\frac{\tau-\tau_W}{\tau_U},
\qquad z=\frac{5p/3}{\alpha+5p/3}.
```

For the last equality divide by $`\tau_U`$. It lets us vary $`\alpha`$ holding $p$ fixed without inventing an inconsistent $z$. In a uniform gas $`(p,z,\alpha)=(0,0,1)`$. One spatial orbital gives $`\alpha=0`$ and $z=1$ away from stationary points. The local toy variation below probes the formula. A whole molecule cannot generally realize arbitrary independent fields.

```python
tw = sigma/(8*n)
tu = .3*(3*np.pi**2*n)**(2/3)*n
alpha = (tau-tw)/tu
assert np.min(tau-tw)>-1e-11
for low,high in [(0,.25),(.25,1),(1,np.inf)]:
    mask = (alpha>=low)&(alpha<high)
    print(low,high,"electrons",w[mask]@n[mask])
```

```text
0 0.25 electrons 1.943185508726383
0.25 1 electrons 6.318538489405752
1 inf electrons 1.738279722956483
```

## 3 · The exchange construction

Use the slowly varying expansion as a guide. Replace the reduced Laplacian by a kinetic indicator with a damped denominator,

```math
q_b=\frac{9(\alpha-1)}{20\sqrt{1+0.4\alpha(\alpha-1)}}+\frac23p,
\qquad R=\sqrt{\frac{9z^2/25+p^2}{2}}.
```

With $m=10/81$, $`\kappa=0.804`$, $e=1.537$, $c=1.59096$ and $`\mu=0.21951`$, group the terms of the TPSS numerator by their role,

```math
\begin{aligned}
N_1&=\left(m+\frac{cz^2}{(1+z^2)^2}\right)p,\\[0pt]
N_2&=\frac{146}{2025}q_b^2-\frac{73}{405}q_b R+\frac{m^2}{\kappa}p^2,\\[0pt]
N_3&=\frac{18}{25}\sqrt e\,m z^2+e\mu p^3,\\[0pt]
X&=\frac{N_1+N_2+N_3}{(1+\sqrt e\,p)^2},\qquad
F_x=1+\frac{\kappa X}{\kappa+X}.
\end{aligned}
```

Multiply by $`-3k_F/(4\pi)`$ to get exchange per electron. At the uniform point $X=0$. In the slowly varying limit $`q_b,z=O(p)`$, so $X=mp+O(p^2)$. Expanding the last rational function gives $`1+X-X^2/\kappa+\cdots`$. This explains the compensating $`m^2p^2/\kappa`$ term. At large $p$ the cubic term divided by the quadratic denominator gives $`\mu p`$ asymptotically.

## 4 · Why correlation needs a polarized calculation

At zero spin polarization the spin-gradient term disappears and $C=0.53$. Each equal spin channel carries half the density, half the gradient and weight $1/2$. The two weighted terms therefore collapse to **one** fully polarized PBE calculation at $`n/2,\sigma/4`$. Denote these PBE correlations by $u$ (total) and $v$ (single channel). Then

```math
B=(1+Cz^2)u-(1+C)z^2\max(u,v),\qquad
\epsilon_c=B(1+2.8 B z^3).
```

For clarity, the PBE helper uses $`\phi=1`$ or $2^{-1/3}$ respectively. Set $`g=(1-\ln 2)\phi^3/\pi^2`$, $`t^2=\pi\sigma/(16 k_F n^2\phi^2)`$, $`U=\beta\phi^3t^2/g`$ and $`Y=U/[\exp(-\epsilon_{\rm PW}/g)-1]`$. The correction to the modified PW92 endpoint is $`g\ln[1+U(1+Y)/(1+Y+Y^2)]`$. Recompute every variable for the supplied spin density. The coefficients below implement the two PW92 endpoints from 21.

```python
def pw_end(n, polarized):
    """Modified PW92 at full or zero polarization, per electron."""
    x = (3/(4*np.pi*n))**(1/6)
    if polarized:
        A,a,b,c,d,e = .01554535,.20548,14.1189,6.1977,3.3662,.62517
    else:
        A,a,b,c,d,e = .0310907,.21370,7.5957,3.5876,1.6382,.49294
    return -2*A*(1+a*x*x)*np.log1p(1/(2*A*x*(b+x*(c+x*(d+x*e)))))

def pbe_c(n, sigma, polarized=False):
    """PBE correlation at a spin endpoint, with sigma for the supplied density."""
    k = (3*np.pi**2*n)**(1/3)
    phi = 2**(-1/3) if polarized else 1.
    t2 = np.pi*sigma/(16*k*n*n*phi**2)
    g = (1-np.log(2))/np.pi**2*phi**3
    u = .06672455060314922*phi**3*t2/g
    e = pw_end(n,polarized)
    y = u/np.expm1(-e/g)
    return e+g*np.log1p(u*(1+y)/(1+y+y*y))

def tpss(n, sigma, tau):
    """TPSS exchange and correlation per electron, unpolarized physical inputs."""
    k = (3*np.pi**2*n)**(1/3)
    p = sigma/(4*k*k*n*n)
    z = sigma/(8*n*tau)
    a = (tau-sigma/(8*n))/(.3*k*k*n)
    q = .45*(a-1)/np.sqrt(1+.4*a*(a-1))+2*p/3
    m,b,h = 10/81,.804,1.537
    X = ((m+1.59096*z*z/(1+z*z)**2)*p + 146/2025*q*q
         -73/405*q*np.sqrt((.36*z*z+p*p)/2)+m*m*p*p/b
         +.72*np.sqrt(h)*m*z*z+h*.21951*p**3)/(1+np.sqrt(h)*p)**2
    ex = -3*k/(4*np.pi)*(1+b*X/(b+X))
    full = pbe_c(n,sigma)
    one = pbe_c(n/2,sigma/4,True)
    parallel = np.where(one.real > full.real, one, full)
    e = (1+.53*z*z)*full-1.53*z*z*parallel
    return ex, e*(1+2.8*e*z**3)

ex,ec = tpss(n,sigma,tau)
print("Exchange, correlation / Eh",w@(n*ex),w@(n*ec))
uniform = tpss(n,0*n,tu)
np.testing.assert_allclose(uniform[1],pw_end(n,False))
np.testing.assert_allclose(uniform[0],-.75*(3*n/np.pi)**(1/3))
```

```text
Exchange, correlation / Eh -8.919112899145368 -0.3280302688307418
```

## 5 · Differentiate before integrating

For $`f=n(\epsilon_x+\epsilon_c)`$ the density partial contains an extra $`\epsilon_x+\epsilon_c`$. The other two partials simply acquire a factor $n$. For example $`\partial_\tau z=-z/\tau`$ and $`\partial_\tau\alpha=1/\tau_U`$. The chain rule gives $`f_\tau=n(-z\epsilon_z/\tau+\epsilon_\alpha/\tau_U)`$ at fixed $`n,\sigma`$ when $`z,\alpha`$ are treated as separate arguments.

Propagate an imaginary perturbation through the active branch to evaluate this chain rule. Since $`\operatorname{Im}g(x+ih)=h g'(x)+O(h^3)`$ for a real analytic function, there is no subtraction of nearly equal energies. At a tie of two branches this prescription only follows the selected side. Test interior points against Libxc. Its MGGA interface reserves slot 2 of the derivative tuple for the Laplacian.

```python
def partials(recipe, n, sigma, tau):
    """Per-electron energy and three volume partials away from branch boundaries."""
    args = [n,sigma,tau]
    eps = sum(recipe(*args))
    v = []
    for j in range(3):
        step = args.copy()
        step[j] = args[j]+1j*1e-25
        v.append(n*np.imag(sum(recipe(*step)))/1e-25)
    return eps,eps+v[0],v[1],v[2]

eps,vn,vs,vt = partials(tpss,n,sigma,tau)
ix = np.flatnonzero((n>.02)&(alpha>.02))[::17]
ref,v,*_ = dft.libxc.eval_xc("TPSS",np.vstack([n[ix],grad[:,ix],tau[ix]]),deriv=1)
for a,b in zip((eps,vn,vs,vt),(ref,v[0],v[1],v[3])):
    np.testing.assert_allclose(a[ix],b,rtol=1e-7,atol=2e-9)
```

## 6 · A matrix test that can fail even when energies agree

Differentiate each field with respect to $`D_{\mu\nu}`$. For a real symmetric perturbation the product rule yields

```math
\begin{aligned}
V_{\mu\nu}&=\sum_g w_g\left[
f_n v_\mu v_\nu+
2 f_\sigma\sum_k n_k(G_{k\mu}v_\nu+v_\mu G_{k\nu})
\right]_g+V^\tau_{\mu\nu},\\[0pt]
V^\tau_{\mu\nu}&=\frac12\sum_{gk}w_g f_\tau G_{k\mu}G_{k\nu}.
\end{aligned}
```

The last term corresponds to the differential operator $`-\nabla\cdot(f_\tau\nabla)/2`$ in weak form. Its matrix can be tested directly by comparing to PySCF's integration on the original grid. The tiny difference includes the density cutoff in our code.

```python
def matrix(ao, w, grad, vn, vs, vt):
    """Separate density, squared-gradient and kinetic parts of the real AO matrix."""
    v, g = ao[0], ao[1:4]
    local = v.T @ ((w*vn)[:,None]*v)
    q = np.einsum("kg,kgi->gi", 2*w*vs*grad, g)
    cross = v.T @ q
    kinetic = sum(t.T @ ((.5*w*vt)[:,None]*t) for t in g)
    return local, cross+cross.T, kinetic

local,cross,kinetic = matrix(ao,w,grad,vn,vs,vt)
V = local+cross+kinetic
_,eref,Vref = dft.numint.NumInt().nr_rks(mol,grid,"TPSS",D)
print("XC grid, PySCF",w@(n*eps),eref)
print("max error with / without kinetic term",abs(V-Vref).max(),abs(V-kinetic-Vref).max())
np.testing.assert_allclose(V,Vref,atol=2e-7,rtol=0)
assert abs(w@(n*eps)-eref)<1e-8
```

```text
XC grid, PySCF -9.247143167976109 -9.24714316798024
max error with / without kinetic term 1.7230827875636123e-11 0.13932295618011814
```

## 7 · Rotate one occupied orbital into a virtual orbital

A first-order orbital rotation preserves normalization. Replacing $`c_i`$ by $`c_i\cos\theta+c_a\sin\theta`$ gives $`D'(0)=2(c_ic_a^T+c_ac_i^T)`$. The predicted derivative of the XC contribution is $`4c_i^TVc_a`$. Choose the pair most sensitive to the missing kinetic term. This avoids a symmetry-forbidden transition.

```python
A = hf.mo_coeff[:,hf.mo_occ==0]
coupling = C.T@kinetic@A
i,j = np.unravel_index(abs(coupling).argmax(),coupling.shape)
ci,ca = C[:,i],A[:,j]
def rotated(theta):
    c = ci*np.cos(theta)+ca*np.sin(theta)
    d = D+2*(np.outer(c,c)-np.outer(ci,ci))
    r,_,s,t = fields(ao,d)
    return w@(r*sum(tpss(r,s,t)))

pred = 4*ci@V@ca
print("pair",i,j+C.shape[1],"full / incomplete",pred,4*ci@(V-kinetic)@ca)
for h in [1e-2,1e-3,1e-4]:
    slope = (rotated(h)-rotated(-h))/(2*h)
    print(h,slope,abs(slope-pred))
assert abs(slope-pred)<2e-6
```

```text
pair 4 10 full / incomplete -1.2210250394852211 -1.3145590726327898
0.01 -1.2209332458832378 9.179360198330322e-05
0.001 -1.221024121528913 9.1795630807745e-07
0.0001 -1.2210250302935322 9.191688965515254e-09
```

## 8 · Explore the kinetic coordinate

Hold the local density at 0.1 and move along a line of fixed reduced gradient. The right panel bins the actual water electrons by $`\alpha`$. Its weights count charge, so adding empty tail points cannot dominate the histogram. The marker is a reference for both plots.

```python
def tpss_view(s=.6,a=1.):
    u = np.linspace(0,4,401)
    k = (3*np.pi**2*.1)**(1/3)
    S = (2*k*.1*s)**2
    fx = tpss(.1,S,S/.8+.03*k*k*u)[0]/(-3*k/(4*np.pi))
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
    l.plot(u,fx,color=blue,lw=2)
    l.scatter(a,np.interp(a,u,fx),color=red,zorder=3)
    l.set(title=f"TPSS exchange at s = {s:.2f}",ylabel="Enhancement",xlabel="α")
    r.hist(alpha,bins=np.linspace(0,4,51),weights=w*n,color=blue)
    r.set(title="Distorted H₂O · 0 ≤ α ≤ 4",ylabel="Electrons per bin",xlabel="α")
    for ax in (l,r): ax.axvline(a,color=red,ls="--")
    plt.show()

tpss_view()
```

![TPSS exchange versus iso-orbital indicator and the distribution of electrons in bent water](figures/25-tpss-1.png)

```python
display(widgets.interactive(tpss_view,s=widgets.FloatSlider(value=.6,min=.1,max=2,step=.1),
                            a=widgets.FloatSlider(description="α",value=1,min=0,max=4,step=.05)))
```

## 9 · Interpret the residual

About 6.32 of the ten electrons lie in the interval $`0.25\le\alpha\lt1`$. A single value for the whole molecule would conceal this distribution. Exchange and correlation sum to $-9.24714317$ hartree. Dropping the kinetic derivative leaves that energy untouched but changes one matrix element by 0.1393 hartree. For occupied column 4 and virtual column 10 (zero-based full MO indices), the predicted angular derivative moves from about $-1.2210$ to $-1.3146$ hartree per radian. Orbital phases can reverse both signs.

The centered error shrinks about a hundredfold per tenfold decrease in step. Expand the two perturbed energies to third order to see why the first surviving error after dividing by twice the step is proportional to its square.

**Try a stricter check.** Rotate the occupied subspace internally and recompute all three fields. Prove the result first by substituting $`C_o U`$ into $D$ with $UU^T=I$. For a different test change the basis while holding the geometry fixed. Now both occupied space and quadrature error may change.

**Reading and code.** Compare Eq. 10 of [Tao et al.](https://doi.org/10.1103/PhysRevLett.91.146401) and Eqs. 24–25 of [Perdew et al.](https://doi.org/10.1063/1.1665298). Trace [TPSS exchange](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/tpss_x.mpl), [correlation](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/tpss_c.mpl) and [PySCF nr_rks](https://pyscf.org/_modules/pyscf/dft/numint.html#nr_rks). Look for the factor of one half in the kinetic contraction.

[← 24](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/metahybrid/__init__.py) · [26 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md)
