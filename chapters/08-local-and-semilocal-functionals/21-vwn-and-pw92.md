# 21 · VWN and PW92 spin correlation in triplet oxygen

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb)

[← 20](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [22 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/22-blyp.md)

**How does a table of uniform-gas energies become two spin potentials in a molecule?** Implement VWN and PW92 correlation, differentiate the spin interpolation and assemble both AO matrices for triplet O₂. We will also check the small numerical distinction between `LDA_C_PW` and `LDA_C_PW_MOD` that matters when reproducing a GGA.

Use chapter 20 for spin bookkeeping and Q05 for the open shells of O₂. This chapter isolates correlation on one fixed ROHF state. The grid densities are in inverse bohr cubed and energies in hartree.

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

## 1 · Trade two densities for a length and a polarization

Let $`n=n_\alpha+n_\beta`$ and $`\zeta=(n_\alpha-n_\beta)/n`$. Solve $`(4\pi/3) r_s^3 n=1`$ for the electron-gas radius $`r_s`$. The inverse map is $`n_{\alpha,\beta}=n(1\pm\zeta)/2`$. The uniform gas has no distinguished spin direction, so $`\epsilon_c(r_s,\zeta)=\epsilon_c(r_s,-\zeta)`$.

A fit needs the unpolarized energy $`e_0`$, the fully polarized value $`e_1`$ and information about the cost of weak polarization. Define the stiffness $`\alpha_c=\partial_\zeta^2\epsilon_c|_0`$ at fixed density. For the exchange-inspired interpolation factor,

```math
F(z)=\frac{(1+z)^{4/3}+(1-z)^{4/3}-2}{2^{4/3}-2},\qquad
D=F''(0)=\frac{4}{9(2^{1/3}-1)}.
```

Binomial expansion cancels the linear terms and gives $F(z)=Dz^2/2+O(z^4)$. Both fits below have the structure

```math
\epsilon_c=e_0+F(\zeta)\left[
(1-\zeta^4)\frac{\alpha_c}{D}+\zeta^4(e_1-e_0)\right].
```

At zero polarization only $`e_0`$ remains. At either endpoint $F=1$ and the stiffness term disappears. The leading departure at small $`\zeta`$ is $`\alpha_c\zeta^2/2`$. Interpolating directly with $`F(e_1-e_0)`$ would impose a curvature determined entirely by the endpoints.

## 2 · Read the radial fits as three curves each

Set $`x=\sqrt{r_s}`$. VWN uses a quadratic $X(x)=x^2+bx+c$. Completing the square yields $4X=(2x+b)^2+Q^2$ with $`Q=\sqrt{4c-b^2}`$. Define $`\theta=2\arctan[Q/(2x+b)]/Q`$. Differentiation gives $`d\theta/dx=-1/X`$. This explains why logarithms and an arctangent appear together in the integrated rational form.

```math
G_{\rm VWN}=A\left[
\ln\frac{x^2}{X(x)}+b\theta-
\frac{b x_0}{X(x_0)}
\left(\ln\frac{(x-x_0)^2}{X(x)}+(2x_0+b)\theta\right)
\right].
```

Evaluate it three times with distinct parameters. The stiffness fit has a negative prefactor in hartree units. Here VWN means the standard `LDA_C_VWN` (ID 7). The RPA parameter set used in some hybrid definitions is a different choice.

PW92 instead uses a polynomial $P(x)=b x+c x^2+d x^3+e x^4$,

```math
G_{\rm PW}=-2A(1+a r_s)\ln\left(1+\frac{1}{2A P(x)}\right).
```

As $`r_s`$ tends to zero, $P$ behaves as $`b\sqrt{r_s}`$, producing a leading $`A\ln r_s`$ term. At large $`r_s`$ the logarithm is small and $G$ decays as $`-a/(e r_s)`$. The third PW fit represents **minus** the stiffness. The implementation converts both families to a common convention. PW92 uses the rounded denominator 1.709921 from Libxc. PW_MOD retains extra digits here and changes the three leading constants.

```python
def local_correlation(n, z, model):
    """Per electron for n > 0 and |z| <= 1. Complex perturbations are allowed."""
    n,z = np.broadcast_arrays(n,z)
    if not np.all((n.real > 0) & (abs(z.real) <= 1) & np.isfinite(n) & np.isfinite(z)):
        raise ValueError("Positive density and physical spin polarization required")
    r = (3/(4*np.pi*n))**(1/3)
    x = np.sqrt(r)
    D = 4/(9*(2**(1/3)-1))
    if model == "VWN":
        def curve(A,b,c,x0):
            den = r+b*x+c
            Q = np.sqrt(4*c-b*b)
            theta = 2*np.arctan(Q/(2*x+b))/Q
            h = b*x0/(x0*x0+b*x0+c)
            return A*(np.log(r/den)+b*theta
                      -h*(np.log((x-x0)**2/den)+(2*x0+b)*theta))
        e0 = curve(.0310907,3.72744,12.9352,-.10498)
        e1 = curve(.01554535,7.06042,18.0578,-.325)
        stiffness = curve(-1/(6*np.pi**2),1.13107,13.0045,-.0047584)
    elif model in ("PW92","PW_MOD"):
        def curve(A,a,b,c,d,e):
            P = x*(b+x*(c+x*(d+x*e)))
            return -2*A*(1+a*r)*np.log1p(1/(2*A*P))
        if model == "PW92":
            A,B,C,D = .031091,.015545,.016887,1.709921
        else:
            A,B,C = .0310907,.01554535,.0168869
        e0 = curve(A,.21370,7.5957,3.5876,1.6382,.49294)
        e1 = curve(B,.20548,14.1189,6.1977,3.3662,.62517)
        stiffness = -curve(C,.11125,10.357,3.6231,.88026,.49671)
    else:
        raise ValueError("Choose VWN, PW92 or PW_MOD")
    f = ((1+z)**(4/3)+(1-z)**(4/3)-2)/(2**(4/3)-2)
    return e0+f*((1-z**4)*stiffness/D+z**4*(e1-e0))

models = {"VWN":"LDA_C_VWN","PW92":"LDA_C_PW","PW_MOD":"LDA_C_PW_MOD"}
for model,code in models.items():
    n = 3/(4*np.pi*2**3)
    z = np.array([0.,.001,.5,1.])
    e = local_correlation(n,z,model)
    print(model,code,"energies at rs=2",e,"stiffness estimate",2*(e[1]-e[0])/z[1]**2)
    np.testing.assert_allclose(e,local_correlation(n,-z,model),atol=1e-14)
```

```text
VWN LDA_C_VWN energies at rs=2 [-0.0447828 -0.0447828 -0.0408856 -0.0238572] stiffness estimate 0.030050255020452887
PW92 LDA_C_PW energies at rs=2 [-0.0447596 -0.0447596 -0.0407397 -0.0239094] stiffness estimate 0.03107991718154235
PW_MOD LDA_C_PW_MOD energies at rs=2 [-0.0447595 -0.0447595 -0.0407396 -0.0239095] stiffness estimate 0.031079863654914774
```

## 3 · Derive the spin potentials and check them independently

For $`f_c=n\epsilon_c`$, the two partial derivatives with respect to the original spin densities are coupled. At fixed opposite spin, $`dr_s/dn_\sigma=-r_s/(3n)`$, $`d\zeta/dn_\alpha=(1-\zeta)/n`$ and $`d\zeta/dn_\beta=-(1+\zeta)/n`$. Therefore

```math
\begin{aligned}
v_\alpha&=\epsilon_c-\frac{r_s}{3}\epsilon_{c,r_s}+(1-\zeta)\epsilon_{c,\zeta},\\[0pt]
v_\beta&=\epsilon_c-\frac{r_s}{3}\epsilon_{c,r_s}-(1+\zeta)\epsilon_{c,\zeta}.
\end{aligned}
```

The difference is $`2\epsilon_{c,\zeta}`$. A spin swap must exchange the potentials. A common density displacement probes the radial derivative as well.

To avoid maintaining six long derivative expressions use a complex step on the radial and spin variables separately. For a real analytic function $g$, Taylor expansion gives $`\mathrm{Im}\,g(x+ih)/h=g'(x)+O(h^2)`$. There is no subtraction of nearly equal real values. The perturbation must propagate through every operation. Clipping or taking absolute values of a perturbed argument would invalidate the method. Here $`n\epsilon_{c,n}`$ equals $`-r_s\epsilon_{c,r_s}/3`$ at fixed spin polarization. Use interior spin points for the derivative comparison.

```python
def spin_parts(n,z,model):
    h = 1e-24
    e = local_correlation(n,z,model)
    radial = np.imag(local_correlation(n+1j*h*n,z,model))/h
    angular = np.imag(local_correlation(n,z+1j*h,model))/h
    return e,e+radial+(1-z)*angular,e+radial-(1+z)*angular

n = np.geomspace(.0001,8.,51)
z = np.linspace(-.94,.94,51)
dens = np.stack((n*(1+z)/2,n*(1-z)/2))
for model,code in models.items():
    e,va,vb = spin_parts(n,z,model)
    ex,vref,_,_ = dft.libxc.eval_xc(code,dens,spin=1,deriv=1)
    diff = np.column_stack((va,vb))-vref[0]
    print(model,"max energy and potential errors",abs(e-ex).max(),abs(diff).max())
    np.testing.assert_allclose(e,ex,atol=2e-12,rtol=0)
    np.testing.assert_allclose(diff,0.,atol=2e-11)
    np.testing.assert_allclose(va,spin_parts(n,-z,model)[2],atol=2e-13)
```

```text
VWN max energy and potential errors 1.0408340855860843e-16 1.3322676295501878e-15
PW92 max energy and potential errors 3.469446951953614e-17 2.7755575615628914e-16
PW_MOD max energy and potential errors 4.163336342344337e-17 1.6653345369377348e-16
```

## 4 · Obtain molecular spin densities

Use the 1.20752 Å bond length of triplet oxygen. PySCF uses `spin` equal to $`N_\alpha-N_\beta=2`$. Sixteen electrons give nine alpha and seven beta occupations. In ROHF the spatial orbitals are shared, so all occupied columns contribute to alpha and only the doubly occupied ones to beta. For each spin, $`P_\sigma=C_\sigma C_\sigma^T`$ and $`n_{\sigma g}=\sum_i |(X C_\sigma)_{gi}|^2`$.

An AO overlap trace tests the occupations. The molecular quadrature tests the sampling independently. Remove only negligible tails from the hand evaluation. Denote the remaining polarization by `pol`.

```python
m = gto.M(atom="O 0 0 0; O 0 0 1.20752",spin=2,basis="cc-pvdz",unit="Angstrom",verbose=0)
mf = scf.ROHF(m).run(conv_tol=1e-11)
assert mf.converged
C = mf.mo_coeff
ca,cb = C[:,mf.mo_occ>0],C[:,mf.mo_occ==2]
dm = np.stack([c@c.T for c in (ca,cb)])
np.testing.assert_allclose(dm,mf.make_rdm1(),atol=1e-11)
grid = dft.gen_grid.Grids(m)
grid.level = 2
grid.build()
ao = m.eval_gto("GTOval_sph",grid.coords)
up,dn = [np.sum((ao@c)**2,axis=1) for c in (ca,cb)]
keep = up+dn > 1e-12
X,w = ao[keep],grid.weights[keep]
rho = (up+dn)[keep]
pol = (up-dn)[keep]/rho
print("counts in AO metric",np.einsum("sij,ji->s",dm,mf.get_ovlp()))
print("counts on grid",grid.weights@up,grid.weights@dn)
np.testing.assert_allclose([grid.weights@up,grid.weights@dn],[9,7],atol=2e-4,rtol=0)
```

```text
counts in AO metric [9. 7.]
counts on grid 9.000000015098657 7.000000182840241
```

## 5 · Project both potentials and measure the polarization cost

A density change in one spin channel has a matrix derivative $`V_\sigma=X^T\mathrm{diag}(w v_\sigma)X`$. There is no factor of two. The two density matrices vary independently. For each model evaluate $`E_c[n,\zeta]-E_c[n,0]`$ using the same total density. The zero-polarization comparison is a diagnostic field and has no claim to be a self-consistent molecular singlet.

```python
for model,code in models.items():
    e,va,vb = spin_parts(rho,pol,model)
    energy = (w*rho)@e
    unpolarized = (w*rho)@local_correlation(rho,0.,model)
    V = np.stack([X.T@((w*v)[:,None]*X) for v in (va,vb)])
    counts,ref,Vref = dft.numint.NumInt().nr_uks(m,grid,code,dm)
    print(f"{model:6} Ec {energy:.10f} Eh  spin cost {1000*(energy-unpolarized):.6f} mEh",
          "matrix error",abs(V-Vref).max())
    np.testing.assert_allclose(energy,ref,atol=2e-9,rtol=0)
    np.testing.assert_allclose(V,Vref,atol=2e-8,rtol=0)
```

```text
VWN    Ec -1.1103682802 Eh  spin cost 7.870953 mEh matrix error 6.404599073306372e-15
PW92   Ec -1.1052300556 Eh  spin cost 7.989780 mEh matrix error 6.654399253847032e-15
PW_MOD Ec -1.1052260242 Eh  spin cost 7.989761 mEh matrix error 6.647460359943125e-15
```

## 6 · A fixed-charge magnetic variation

Vary the polarization field as $`\zeta_g(t)=(1+t)\zeta_g`$. This changes spin populations at constant total density. Differentiating gives $`\dot n_\alpha=n\zeta/2=-\dot n_\beta`$. A central difference must therefore reproduce $`\sum_g w_g n_g\zeta_g(v_{\alpha g}-v_{\beta g})/2`$. Restrict the test to points comfortably inside the interpolation domain.

```python
use = abs(pol)<.98
r,z,dv = rho[use],pol[use],w[use]
def magnetic(t):
    return (dv*r)@local_correlation(r,z*(1+t),"PW92")
_,va,vb = spin_parts(r,z,"PW92")
pred = (dv*r*z)@(va-vb)/2
fd = (magnetic(1e-4)-magnetic(-1e-4))/2e-4
print("magnetic slope and central difference",pred,fd)
np.testing.assert_allclose(pred,fd,atol=2e-9,rtol=0)
```

```text
magnetic slope and central difference 0.01607019909906975 0.0160701991014367
```

### Interpret the size of the differences

The saved O₂ calculation gives correlation energies of roughly $-1.11037$ hartree for VWN and $-1.10523$ hartree for PW92. Their difference is about 5.14 millihartree. The PW92 spin cost is about 7.99 millihartree, while changing only the PW92 constant convention changes the energy by about 0.004 millihartree.

The polarization slope near the physical field is approximately 16.07 millihartree. Why is it almost twice the cost? For a quadratic approximation $`\Delta E(\lambda)=A\lambda^2`$ with $`\zeta\mapsto\lambda\zeta`$, the difference between zero and unit polarization scale is $A$ while the slope at one is $2A$. Higher-order terms and the small mask difference in the slope test limit this estimate. A total energy splitting between two electronic states would additionally involve exchange and orbital relaxation.

## 7 · Explore the two fits

Change $`r_s`$ independently of $`\zeta`$. The first panel shows the even energy curve for both fits. The second panel follows two spin derivatives for one selected fit. Inspect where they cross and how they transform under reversal. The controls avoid differentiating exactly at a vanishing spin density.

```python
def correlation_view(radius,polarization,model):
    n = 3/(4*np.pi*radius**3)
    z = np.linspace(-.99,.99,199)
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    for name,color in (("VWN",blue),("PW92",gold)):
        l.plot(z,1000*local_correlation(n,z,name),label=name,color=color)
    _,va,vb = spin_parts(n,z,model)
    r.plot(z,1000*va,color=blue,label="Alpha")
    r.plot(z,1000*vb,color=red,label="Beta")
    l.set(title=f"Gas at rₛ = {radius:g} bohr",ylabel="Correlation / mEh per electron")
    r.set(title=model+" potentials",ylabel="Potential / mEh")
    for ax in (l,r):
        ax.axvline(polarization,ls=":",color=".4")
        ax.set_xlabel("Spin polarization ζ")
        ax.legend(fontsize=8)
    plt.show()

correlation_view(2.,.5,"PW92")
```

![Correlation per electron and spin potentials of VWN and PW92 at fixed density](figures/21-vwn-and-pw92-1.png)

```python
display(widgets.interactive(correlation_view,
    radius=widgets.FloatSlider(min=.25,max=8.,value=2.,step=.25,description="rₛ",continuous_update=False),
    polarization=widgets.FloatSlider(min=-.95,max=.95,value=.5,step=.05,description="ζ",continuous_update=False),
    model=widgets.Dropdown(options=list(models),value="PW92")))
```

## 8 · Reading the constants in context

**Why retain two PW versions?** A small systematic difference in the local term survives grid refinement. Check the unpolarized gas at one density before blaming the molecular grid. Chapter 23 uses the original rounded coefficients and chapter 24 uses the modified values. The examples compare against the exact component identifiers in each recipe.

**Why does a local correlation potential depend on the other spin?** Changing one population changes $`r_s`$ and $`\zeta`$ simultaneously. The two derivatives are coupled even though the energy uses no neighboring grid points.

**Reading and source tour.** See [Vosko, Wilk and Nusair](https://doi.org/10.1139/p80-159), [Perdew and Wang](https://doi.org/10.1103/PhysRevB.45.13244) and [NIST oxygen](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=1000). Compare the Libxc [VWN constants](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/vwn.mpl), [VWN interpolation](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/lda_exc/lda_c_vwn.mpl) and [PW expression](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/lda_exc/lda_c_pw.mpl) with [PySCF's unrestricted integrator](https://pyscf.org/_modules/pyscf/dft/numint.html#nr_uks).

[← 20](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [22 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/22-blyp.md)
