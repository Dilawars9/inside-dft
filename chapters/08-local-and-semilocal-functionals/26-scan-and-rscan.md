# 26 · SCAN, rSCAN and the rotational invariance of acetylene

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/26-scan-and-rscan.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb)

[← 25](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/25-tpss.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/metahybrid/__init__.py) · [27 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md)

**Can a rigid rotation change a molecule's computed energy?** The exact integral is invariant. A finite atom-centered quadrature samples specific directions. Build SCAN and its first regularization, rSCAN, then rotate acetylene relative to the angular grids. Measure how much variation survives and where it comes from.

Use chapter 25 for the kinetic density and 04 for the subsequent r²SCAN design. Here the two targets are SCAN and rSCAN. All numerical recipes below are restricted to real, spin-unpolarized densities in atomic units.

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

## 1 · Resolve two distinct changes of variable

Let $`k_F=(3\pi^2 n)^{1/3}`$, $`p=s^2=\sigma/(4k_F^2 n^2)`$ with $`\sigma=|\nabla n|^2`$, $`\tau_W=\sigma/(8n)`$ and $`\tau_U=3k_F^2 n/10`$. For positive kinetic density $`\tau=\sum_i f_i|\nabla\psi_i|^2/2`$, SCAN uses $`\alpha=(\tau-\tau_W)/\tau_U`$. Its partial derivative at fixed $`n,\sigma`$ is $`1/\tau_U`$. The factor $n^{-5/3}$ can amplify noise in a dilute region.

The first regularization changes the denominator by a dimensionful constant. The second rounds the approach to zero,

```math
u=\frac{\tau-\tau_W}{\tau_U+10^{-4}},\qquad
a=\frac{u^3}{u^2+\eta},\quad \eta=10^{-3},
\qquad \frac{\partial a}{\partial \tau}
=\frac{u^2(u^2+3\eta)}{(u^2+\eta)^2(\tau_U+10^{-4})}.
```

The derivative follows by differentiating numerator and denominator separately. It vanishes at $u=0$. At $`u^2\gg\eta`$, $`a=u-\eta/u+\cdots`$. In a uniform gas $u$ is below one even though $`\alpha=1`$. The additive constant also changes coordinate scaling, since both physical kinetic fields scale as $`\gamma^5`$ under $`n_\gamma(\mathbf r)=\gamma^3n(\gamma\mathbf r)`$. This is one cost of regularization.

```python
def indicators(n):
    U = .3*(3*np.pi**2)**(2/3)*n**(5/3)
    u = U/(U+1e-4)
    return u,u**3/(u**2+.001)

for density in (1.,.01,.0001):
    print("uniform gas n, SCAN, intermediate, rSCAN",density,1.,*indicators(density))
```

```text
uniform gas n, SCAN, intermediate, rSCAN 1.0 1.0 0.9999651729823164 0.9989661372593991
uniform gas n, SCAN, intermediate, rSCAN 0.01 1.0 0.930202144165186 0.929128350001415
uniform gas n, SCAN, intermediate, rSCAN 0.0001 1.0 0.006147856194819975 0.00022390255615364888
```

## 2 · Interpolate or extrapolate

Both exchange and correlation blend two reference expressions using $`B=B_1+f(a)(B_0-B_1)`$. SCAN takes $`a=\alpha`$ and

```math
f(a)=\begin{cases}
\exp[-c_1a/(1-a)] & a\lt1,\\[0pt]
0 & a=1,\\[0pt]
-d\exp[c_2/(1-a)] & a\gt1.
\end{cases}
```

Exchange uses $`(c_1,c_2,d)=(0.667,0.8,1.24)`$ and correlation uses $(0.64,1.5,0.7)$. The exponent tends to minus infinity from either side. At one the limiting function has vanishing derivatives of every finite order, yet it varies sharply nearby. For $`a\gt 1`$ the negative weight extrapolates past $`B_1`$.

rSCAN replaces the section through 2.5 by a seventh-degree polynomial. The coefficients below are in ascending powers, reversing the order used in the Maple lists. For example expanding the left exponential through second order gives $`1-c_1a+(c_1^2/2-c_1)a^2`$. This explains the first three numbers. Evaluate only the selected branch to avoid a spurious division by zero.

```python
def switch(a, correlation=False, regular=False):
    """SCAN or rSCAN interpolation. Branch on the real part for complex steps."""
    a = np.asarray(a)
    if correlation:
        l,r,d = .64,1.5,.7
        coef = [1,-.64,-.4352,-1.535685604549,3.061560252175,
                -1.915710236206,.516884468372,-.051848879792]
    else:
        l,r,d = .667,.8,1.24
        coef = [1,-.667,-.4445555,-.663086601049,1.451297044490,
                -.887998041597,.234528941479,-.023185843322]
    out = np.zeros_like(a, dtype=np.result_type(a,1.))
    left = a.real <= 2.5 if regular else a.real < 1
    right = a.real > (2.5 if regular else 1)
    x = a[left]
    out[left] = np.polynomial.polynomial.polyval(x,coef) if regular else np.exp(-l*x/(1-x))
    out[right] = -d*np.exp(r/(1-a[right]))
    return out

for corr in (False,True):
    for reg in (False,True):
        a = np.array([0.,.9,1.,1.1,2.5,2.50000001])
        f = switch(a,corr,reg)
        print("correlation",corr,"regularized",reg,f)
        assert abs(f[-2]-f[-1])<1e-7 and f[0]==1
```

```text
correlation False regularized False [ 1.         0.0024713  0.        -0.000416  -0.7274413 -0.7274413]
correlation False regularized True [ 1.         0.0976105  0.        -0.0891665 -0.7274413 -0.7274413]
correlation True regularized False [ 1.         0.0031511  0.        -0.0000002 -0.2575156 -0.2575156]
correlation True regularized True [ 1.         0.0793496  0.        -0.0627761 -0.2575156 -0.2575156]
```

## 3 · Assemble exchange

The slowly varying branch is a bounded rational enhancement $`h_1=1+k_1 y/(k_1+y)`$, where $m=10/81$ and $`k_1=0.065`$. Write the fourth-order terms as a damped power plus a square,

```math
\begin{aligned}
b_2&=\sqrt{5913/405000},\quad b_1=511/(27000b_2),\\[0pt]
b_4&=m^2/k_1-1606/18225-b_1^2,\\[0pt]
y&=mp+b_4p^2 e^{-b_4p/m}
+[b_1p+b_2(1-a)e^{-(1-a)^2/2}]^2.
\end{aligned}
```

At $a=1$, expand $`h_1`$ to find the coefficient of $p^2$ is $`b_4+b_1^2-m^2/k_1=-1606/18225`$. The one-orbital endpoint is $`h_0=1.174`$. Finally

```math
\epsilon_x=-\frac{3k_F}{4\pi}
\left[h_1+f_x(a)(h_0-h_1)\right]\left[1-\exp(-4.9479/p^{1/4})\right].
```

The last factor tends to one at zero gradient. It decays as $p^{-1/4}$ at large gradients. The code substitutes a tiny positive argument only at zero when evaluating that exponential.

## 4 · Build both correlation endpoints

Define $`r_s=(3/4\pi n)^{1/3}`$, $`t^2=\pi\sigma/(16 k_F n^2)`$ and a shared transformation

```math
L(E,g,U)=E+g\ln\left[1+(e^{-E/g}-1)
\left(1-(1+4U)^{-1/4}\right)\right].
```

It returns $E$ at zero and tends to zero for large $U$. Use `expm1` and `log1p` for small arguments. The unpolarized one-orbital reference uses $c=0.0285764$,

```math
e_0=L\left(\frac{-c}{1+0.0889\sqrt{r_s}+0.125541r_s},c,0.12802585262625815p\right).
```

For the second branch take modified PW92 correlation $E$, $`g=(1-\ln 2)/\pi^2`$ and $`\beta(r_s)=0.06672455060314922(1+0.1r_s)/(1+0.1778r_s)`$. Then

```math
e_1=L\left(E,g,\frac{\beta t^2}{g(e^{-E/g}-1)}\right),
\quad \epsilon_c=e_1+f_c(a)(e_0-e_1).
```

Expanding $1-(1+4U)^{-1/4}=U+O(U^2)$ gives $`e_1=E+\beta t^2+O(t^4)`$. This check separates the role of the gradient expansion from that of the switch.

```python
def pw_end(n, polarized):
    """Modified PW92 at full or zero polarization, per electron."""
    x = (3/(4*np.pi*n))**(1/6)
    if polarized:
        A,a,b,c,d,e = .01554535,.20548,14.1189,6.1977,3.3662,.62517
    else:
        A,a,b,c,d,e = .0310907,.21370,7.5957,3.5876,1.6382,.49294
    return -2*A*(1+a*x*x)*np.log1p(1/(2*A*x*(b+x*(c+x*(d+x*e)))))

def scan(n, sigma, tau, regular=False):
    """Closed-shell SCAN or rSCAN, per electron. Assumes tau >= tau_W."""
    k = (3*np.pi**2*n)**(1/3)
    p = sigma/(4*k*k*n*n)
    a = (tau-sigma/(8*n))/(.3*k*k*n+(1e-4 if regular else 0))
    if regular:
        a = a**3/(a*a+.001)
    m,b = 10/81,.065
    b2 = np.sqrt(5913/405000)
    b1 = 511/(27000*b2)
    b4 = m*m/b-1606/18225-b1*b1
    y = m*p+b4*p*p*np.exp(-b4*p/m)+(b1*p+b2*(1-a)*np.exp(-.5*(1-a)**2))**2
    h = 1+b*y/(b+y)
    gx = -np.expm1(-4.9479/np.where(p.real==0,1e-60,p)**.25)
    ex = -3*k/(4*np.pi)*gx*(h+switch(a,False,regular)*(1.174-h))
    r = (3/(4*np.pi*n))**(1/3)
    def endpoint(e, g, u):
        return e+g*np.log1p(np.expm1(-e/g)*(-np.expm1(-.25*np.log1p(4*u))))
    c = .0285764
    e0 = endpoint(-c/(1+.0889*np.sqrt(r)+.125541*r), c, .12802585262625815*p)
    e = pw_end(n,False)
    g = (1-np.log(2))/np.pi**2
    beta = .06672455060314922*(1+.1*r)/(1+.1778*r)
    t2 = np.pi*sigma/(16*k*n*n)
    e1 = endpoint(e,g,beta*t2/(g*np.expm1(-e/g)))
    return ex, e1+switch(a,True,regular)*(e0-e1)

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

def rscan(n,s,t):
    return scan(n,s,t,True)

recipes = {"SCAN":scan,"RSCAN":rscan}
n = np.geomspace(.0002,2,70)
sig = .8*n**(8/3)
tau = sig/(8*n)+.3*(3*np.pi**2)**(2/3)*n**(5/3)*np.linspace(.01,3,70)
rho = np.array([n,np.sqrt(sig),0*n,0*n,tau])
for name,fn in recipes.items():
    E,V,*_ = dft.libxc.eval_xc(name,rho,deriv=1)
    custom = partials(fn,n,sig,tau)
    for x,y in zip(custom,(E,V[0],V[1],V[3])):
        np.testing.assert_allclose(x,y,rtol=1e-7,atol=2e-8)
    print(name,"max errors in eps and vtau",abs(E-custom[0]).max(),abs(V[3]-custom[3]).max())
```

```text
SCAN max errors in eps and vtau 3.3306690738754696e-16 1.0824674490095276e-15
RSCAN max errors in eps and vtau 8.881784197001252e-16 3.4937330806172895e-15
```

## 5 · A rotation experiment with a control

Use a linear H–C≡C–H geometry, C–C 1.203 Å and C–H 1.060 Å. For direction $`\mathbf u=(\sin\theta,0,\cos\theta)`$ place each atom at $`z_A\mathbf u`$. Recompute RHF/6-31G* at each orientation so the AO representation of the occupied orbitals rotates consistently. Record the RHF energy spread to bound changes of the electronic state.

With all nuclei and orbitals rotated by $R$, $`n'(\mathbf r)=n(R^T\mathbf r)`$ and $`\nabla n'=R\nabla n(R^T\mathbf r)`$. Orthogonality preserves the scalar gradient norm and $`\tau`$. Changing variables in the integral has Jacobian one. A finite sum over fixed angular directions does not generally admit the same change of variables. Avoid angular pruning here so every radial shell carries exactly the requested angular rule.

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

angles = np.arange(0,46,5)
rules = [(35,50),(35,110),(35,302),(65,302),(65,590)]
def orient(degrees):
    r = np.deg2rad(degrees)
    axis = np.array([np.sin(r),0.,np.cos(r)])
    atoms = [(e,z*axis) for e,z in zip("HCCH",[-1.6615,-.6015,.6015,1.6615])]
    mol = gto.M(atom=atoms,basis="6-31g*",unit="Angstrom",verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    assert hf.converged
    occ = hf.mo_coeff[:,hf.mo_occ>0]
    return mol,hf.e_tot,2*occ@occ.T

states = [orient(a) for a in angles]
spread = np.ptp([x[1] for x in states])
print("RHF spread / Eh",spread)
assert spread<1e-9
```

```text
RHF spread / Eh 1.7053025658242404e-13
```

## 6 · Integrate the same density with two formulas

Evaluate $`n=\chi D\chi^T`$, $`\nabla n=2(\nabla\chi)D\chi^T`$ and $`\tau=\sum_k(\partial_k\chi)D(\partial_k\chi)^T/2`$. The mask is common to both methods. Check an entire orientation against independent PySCF quadrature. The experiment measures the XC contribution at frozen RHF states. Orbital feedback would complicate the diagnosis.

```python
def sample(state,rule,check=False):
    mol,_,D = state
    grid = dft.gen_grid.Grids(mol)
    grid.atom_grid = rule
    grid.prune = None
    grid.build()
    ao = dft.numint.eval_ao(mol,grid.coords,deriv=1)
    n,grad,s,t = fields(ao,D)
    mask = (n>1e-11)&(grid.weights!=0)
    n,s,t,w = n[mask],s[mask],t[mask],grid.weights[mask]
    result = []
    for name,fn in recipes.items():
        value = (w*n)@sum(fn(n,s,t))
        if check:
            _,ref,_ = dft.numint.NumInt().nr_rks(mol,grid,name,D)
            print(name,"custom and reference",value,ref)
            assert abs(value-ref)<2e-8
        result.append(value)
    return result

energy = np.array([[sample(state,rule,i==0 and j==1) for i,state in enumerate(states)]
                   for j,rule in enumerate(rules)])
width = 1e6*np.ptp(energy,axis=1)
print("radial, angular, SCAN and rSCAN range in microhartree")
for rule,row in zip(rules,width):
    print(rule,row)
```

```text
SCAN custom and reference -11.443423087934223 -11.443423087934223
RSCAN custom and reference -11.466245449871597 -11.4662454498716
```

```text
radial, angular, SCAN and rSCAN range in microhartree
(35, 50) [901.2917205 505.8145013]
(35, 110) [63.6977347 31.1489676]
(35, 302) [82.2652827  3.3170274]
(65, 302) [19.9040752  4.7026156]
(65, 590) [13.2199039  1.6176693]
```

## 7 · Separate scatter from bias

For each method and grid compute $`W=\max_\theta E-\min_\theta E`$ and the difference of the angular mean from the finest sampled mean. A constant quadrature bias can survive even when $W$ vanishes. Compare the third and fourth rows at 302 directions to isolate a radial change. The last two rows keep the radial rule fixed.

```python
means = energy.mean(axis=1)
print("Mean deviations from last grid / microhartree")
print((means-means[-1])*1e6)
print("Mean rSCAN minus SCAN / millihartree",1e3*np.diff(means[-1])[0])
```

```text
Mean deviations from last grid / microhartree
[[4084.2089407  199.4667056]
 [4115.1216558  217.7636445]
 [4101.6158423  217.6993348]
 [   2.3201699    0.0399136]
 [   0.           0.       ]]
Mean rSCAN minus SCAN / millihartree -18.898709197637586
```

## 8 · Compare the switches and orientation errors

Switch between the exchange and correlation interpolation curves. The right panel always shows the **combined** XC integral. Change the angular grid to see whether the effect of regularization is uniform across rules.

```python
def scan_view(grid_id=1,correlation=False):
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    a = np.linspace(0,3,601)
    for i,(label,color) in enumerate(zip(recipes,[blue,red])):
        l.plot(a,switch(a,correlation,bool(i)),label=label,color=color,lw=2)
        v = energy[grid_id,:,i]
        r.plot(angles,(v-v.mean())*1e6,"o-",color=color,label=label)
    l.axvline(1,color=".6",ls=":")
    l.set(title=("Correlation" if correlation else "Exchange")+" switch",xlabel="Switch argument",ylabel="f")
    l.legend(frameon=False)
    r.set(title=f"Acetylene · {rules[grid_id]} grid",xlabel="Rotation / degrees",ylabel="XC minus own mean / μEh")
    r.axhline(0,color=".7",ls=":")
    plt.show()

scan_view()
```

![SCAN and rSCAN interpolation weights and acetylene orientation errors on a fixed grid](figures/26-scan-and-rscan-1.png)

```python
display(widgets.interactive(scan_view,grid_id=widgets.Dropdown(options=[(str(x),i) for i,x in enumerate(rules)],
        value=1,description="Grid"),correlation=False))
```

## 9 · What a smaller spread would establish

At 35 radial shells, increasing angular resolution from 110 to 302 points drops the rSCAN range from about 31 to 3 microhartree. SCAN moves in the other direction, from 64 to 82. Convergence need not be monotonic. At 302 angles the jump from 35 to 65 shells moves the SCAN mean by roughly 4.10 millihartree even though the initial orientation range is only 0.082 millihartree. A small angular spread can coexist with a much larger radial error.

On the final rule the means still differ by about 18.9 millihartree. Changing the regularization changes the functional itself. Angular stability alone cannot tell us which energy is closer to the exact one. These observations apply to this geometry, basis, determinant and set of angles.

**Further experiment.** Repeat the third rule with 90 radial shells. Predict whether a radially biased integral can still have nearly the same angular spread. For a harder test compare potential matrices only after transforming the AO axes consistently.

**Reading and code.** Start with [Sun, Ruzsinszky and Perdew](https://doi.org/10.1103/PhysRevLett.115.036402), [Bartók and Yates](https://doi.org/10.1063/1.5094646) and the [r²SCAN analysis](https://doi.org/10.1021/acs.jpclett.0c02405). Trace Libxc's [exchange](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/mgga_exc/mgga_x_scan.mpl), [correlation](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/mgga_exc/mgga_c_scan.mpl), [rSCAN exchange](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/mgga_exc/mgga_x_rscan.mpl) and [rSCAN correlation](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/mgga_exc/mgga_c_rscan.mpl). Inspect [PySCF's grid generator](https://pyscf.org/_modules/pyscf/dft/gen_grid.html) for radial and angular defaults.

[← 25](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/25-tpss.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/metahybrid/__init__.py) · [27 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md)
