# 20 · From Fermi spheres to local exchange in H₂

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/20-lda-exchange.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb)

[← 19](https://github.com/Dilawars9/inside-dft/blob/main/chapters/19-soc-xas.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [21 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md)

**Where does the $4/3$ power in local exchange come from?** Count the occupied plane waves of a uniform gas, evaluate the exchange integral by intersecting two spheres and turn the result into a spin-dependent potential. Apply it to the molecular hydrogen bond. Check a matrix derivative and measure the residual self-interaction of H₂⁺.

Use Q08 for the exchange hole and T05 for the restricted Kohn–Sham matrix. All formulas use hartree and bohr. We isolate exchange throughout. The label `LDA_X` selects exchange alone in Libxc.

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

## 1 · Count states before counting pairs

Place the electrons in a periodic box of volume $`\Omega=L^3`$. A normalized spin orbital has spatial part $`\Omega^{-1/2}e^{i\mathbf k\cdot\mathbf r}`$ with allowed components $`2\pi m/L`$. One state of **one** spin occupies momentum volume $`(2\pi)^3/\Omega`$. Fill the lowest kinetic energies through the sphere of radius $`K_\sigma`$.

```math
n_\sigma=\frac{N_\sigma}{\Omega}=
\frac{1}{(2\pi)^3}\int_{|\mathbf k|\le K_\sigma}d^3k
=\frac{K_\sigma^3}{6\pi^2}.
```

For equal populations $`n_\sigma=n/2`$ and $`K_\sigma=k_F=(3\pi^2n)^{1/3}`$. The two spin populations enter separately in exchange because a spin overlap between opposite spins vanishes. We consider the thermodynamic limit with the neutralizing background understood. A single zero momentum transfer requires special handling in a finite periodic sum. The continuum integral below is locally integrable.

## 2 · Reduce six momentum dimensions to one

The Coulomb Fourier transform in atomic units is $`4\pi/q^2`$. Each exchange pair contributes a minus sign and a factor one half to avoid counting both orders. For one spin, with $`B_K`$ the occupied ball,

```math
\frac{E_{x\sigma}}{\Omega}=-\frac{1}{2(2\pi)^6}
\int_{B_K}\!d^3k\int_{B_K}\!d^3k'\,
\frac{4\pi}{|\mathbf k-\mathbf k'|^2}.
```

Change variables to $`\mathbf q=\mathbf k-\mathbf k'`$. The Jacobian is one. For fixed $`\mathbf q`$ the allowed $`\mathbf k`$ lie inside both the original ball and its translated copy. Their overlap is two spherical caps of height $h=K-q/2$ for $`q\le2K`$. Integrating disks in one cap gives

```math
V_{\rm cap}=\pi\int_{K-h}^K(K^2-z^2)\,dz
=\pi h^2(K-h/3),\qquad
V(q)=\frac{\pi}{12}(4K+q)(2K-q)^2.
```

For larger separation the overlap vanishes. The spherical volume factor $`4\pi q^2\,dq`$ cancels the Coulomb denominator. Integrating the overlap polynomial gives $`\int_0^{2K}V(q)dq=\pi K^4`$. We obtain

```math
\frac{E_{x\sigma}}{\Omega}=-\frac{16\pi^2}{2(2\pi)^6}\pi K^4
=-\frac{K^4}{8\pi^3}.
```

Numerically integrate the slice areas and then the one-dimensional overlap independently. Keep the spin factor outside both integrals.

```python
from scipy.integrate import quad

def overlap(q,K):
    return np.pi*(4*K+q)*np.maximum(2*K-q,0.)**2/12

def cap_integral(q,K):
    if q >= 2*K:
        return 0.
    return 2*quad(lambda z:np.pi*(K*K-z*z),q/2,K)[0]

for K in (.4,1.,2.5):
    for q in (0.,.7*K,1.9*K,2.3*K):
        np.testing.assert_allclose(cap_integral(q,K),overlap(q,K),atol=2e-14)
    integral = quad(lambda q:cap_integral(q,K),0,2*K)[0]
    value = -8*np.pi**2*integral/(2*np.pi)**6
    print("K, integral divided by πK⁴, exchange density",K,integral/(np.pi*K**4),value)
    np.testing.assert_allclose(value,-K**4/(8*np.pi**3))
```

```text
K, integral divided by πK⁴, exchange density 0.4 1.0000000000000002 -0.00010320491018623841
K, integral divided by πK⁴, exchange density 1.0 1.0 -0.004031441804149936
K, integral divided by πK⁴, exchange density 2.5 1.0 -0.1574781954746069
```

## 3 · Replace the constant density by a local field

Substitute $`K_\sigma=(6\pi^2n_\sigma)^{1/3}`$. The fourth power produces an energy **per volume** proportional to $`n_\sigma^{4/3}`$. The local spin density approximation uses this uniform-gas result independently at every position.

```math
\begin{aligned}
f_x&=-\frac34(6/\pi)^{1/3}(n_\alpha^{4/3}+n_\beta^{4/3}),\\[0pt]
v_{x\sigma}&=\partial f_x/\partial n_\sigma=-(6n_\sigma/\pi)^{1/3},\\[0pt]
\epsilon_x(n,0)&=-\frac34(3n/\pi)^{1/3}.
\end{aligned}
```

Here the second argument of $`\epsilon_x`$ is spin polarization. At fixed $n$ a fully polarized gas has an exchange magnitude larger by $2^{1/3}$. Differentiating the homogeneous energy gives the identity $`\sum_\sigma n_\sigma v_{x\sigma}=4f_x/3`$. A zero-density channel contributes zero potential without a division by its population.

```python
def dirac_exchange(up, down):
    """Exchange per volume and spin potentials for nonnegative spin densities."""
    a,b = np.broadcast_arrays(np.asarray(up,float),np.asarray(down,float))
    if not np.all((a >= 0) & (b >= 0) & np.isfinite(a) & np.isfinite(b)):
        raise ValueError("Use finite nonnegative spin densities")
    k = (6/np.pi)**(1/3)
    va,vb = -k*np.cbrt(a),-k*np.cbrt(b)
    return .75*(a*va+b*vb),va,vb

n = np.geomspace(1e-6,10.,17)
z = np.linspace(-1.,1.,len(n))
a,b = n*(1+z)/2,n*(1-z)/2
f,va,vb = dirac_exchange(a,b)
eps,vxc,_,_ = dft.libxc.eval_xc("LDA_X",np.stack((a,b)),spin=1,deriv=1)
np.testing.assert_allclose(f/n,eps,atol=2e-13)
# Some library versions floor an empty spin channel. Test interior potentials.
np.testing.assert_allclose(np.column_stack((va,vb))[1:-1],vxc[0][1:-1],atol=1e-11)
np.testing.assert_allclose(a*va+b*vb,4*f/3)
np.testing.assert_allclose(dirac_exchange(n,0.)[0]/dirac_exchange(n/2,n/2)[0],2**(1/3))
print("unpolarized and polarized at n=1",dirac_exchange(.5,.5)[0],dirac_exchange(1.,0.)[0])
```

```text
unpolarized and polarized at n=1 -0.7385587663820223 -0.9305257363491
```

## 4 · Use a molecular density without refitting the constant

For each H₂ geometry use the occupied RHF orbital $`\phi=\chi c`$ in cc-pVDZ. Its one-spin density is $`|\phi|^2`$ and the spin-summed AO matrix is $D=2cc^T$. We compare exchange expressions on the same state to isolate the functional error from orbital relaxation.

For a doubly occupied orbital define $`J_{11}=(11|11)`$. The Hartree term is $`2J_{11}`$. Fock exchange subtracts one $`J_{11}`$, leaving one opposite-spin repulsion. We evaluate this integral directly and compare with the local integral $`\sum_g w_g f_{x,g}`$.

```python
def hydrogen(R):
    m = gto.M(atom=f"H 0 0 {-R/2}; H 0 0 {R/2}",unit="Bohr",basis="cc-pvdz",verbose=0)
    mf = scf.RHF(m).run(conv_tol=1e-12)
    assert mf.converged
    c = mf.mo_coeff[:,0]
    D = 2*np.outer(c,c)
    grid = dft.gen_grid.Grids(m)
    grid.level = 2
    grid.build()
    X = m.eval_gto("GTOval_sph",grid.coords)
    w = grid.weights
    a = (X@c)**2
    f,v,_ = dirac_exchange(a,a)
    J11 = np.einsum("i,j,k,l,ijkl",c,c,c,c,m.intor("int2e"),optimize=True)
    return m,mf,grid,X,D,w@f,-J11

m,mf,grid,X,D,local,fock = hydrogen(1.4)
print("H₂ at 1.4 bohr, LDA and Fock exchange / Eh",local,fock)
np.testing.assert_allclose(fock,-.25*np.trace(D@mf.get_k(dm=D)),atol=2e-12)
```

```text
H₂ at 1.4 bohr, LDA and Fock exchange / Eh -0.56609005010921 -0.6586857660393064
```

## 5 · Turn the potential into an AO matrix

For a real closed shell a variation $`\delta D`$ changes each spin density by half the total variation. Since the spin potentials are identical, adding both channels cancels the half. Write $`X_{g\mu}=\chi_\mu(\mathbf r_g)`$. The chain rule gives

```math
\delta E_x=\mathrm{Tr}(V_x\delta D),\qquad
V_x=X^T\mathrm{diag}(w_g v_{x,g})X .
```

First compare the integrated result and each matrix entry against `nr_rks`. Next rotate the occupied MO towards a virtual MO in the direction with the largest exchange matrix coupling. A real rotation through angle $t$ has $`\dot D=2(c_a c_i^T+c_i c_a^T)`$ at zero. The predicted slope is $`4c_a^T V_x c_i`$.

```python
w = grid.weights
c = mf.mo_coeff[:,0]
a = (X@c)**2
f,v,_ = dirac_exchange(a,a)
V = X.T@((w*v)[:,None]*X)
count,energy,Vref = dft.numint.NumInt().nr_rks(m,grid,"LDA_X",D)
print("charge and largest matrix error",count,abs(V-Vref).max())
np.testing.assert_allclose(energy,local,atol=1e-10,rtol=0)
np.testing.assert_allclose(V,Vref,atol=1e-10,rtol=0)
np.testing.assert_allclose(np.trace(D@V),4*local/3,atol=1e-12)
vir = mf.mo_coeff[:,1:]
couplings = vir.T@V@c
j = np.argmax(abs(couplings))
u = vir[:,j]*np.sign(couplings[j])
def rotated(t):
    rho = (X@(c*np.cos(t)+u*np.sin(t)))**2
    return w@dirac_exchange(rho,rho)[0]

for step in (1e-2,1e-3,1e-4):
    slope = (rotated(step)-rotated(-step))/(2*step)
    print(step,"slope, error",slope,slope-4*u@V@c)
np.testing.assert_allclose(slope,4*u@V@c,atol=1e-7,rtol=0)
```

```text
charge and largest matrix error 1.9999999888037743 1.1102230246251565e-16
0.01 slope, error 0.549968985478072 -5.9549243561773935e-05
0.001 slope, error 0.5500279392103291 -5.955113047129146e-07
0.0001 slope, error 0.5500285287668438 -5.95478999443344e-09
```

## 6 · What remains for one electron?

Remove one electron while freezing the orbital as a controlled H₂⁺ trial state. Its Hartree energy is now $`J_{11}/2`$. Exact exchange cancels it for **any** normalized one-electron orbital. With LDA exchange, changing from two equally occupied spins to one occupied spin halves the exchange at every point. Thus the residual is $`(J_{11}+E_x^{\rm LDA}[\mathrm H_2])/2`$. This is a self-interaction test at a specified density. It does not predict a relaxed ionization energy.

```python
one = w@dirac_exchange(a,0.)[0]
print("one-electron Hartree, exchange and residual / Eh",-fock/2,one,one-fock/2)
np.testing.assert_allclose(one,local/2,atol=1e-12)
Rvals = np.round(np.linspace(.8,5.6,17),2)
Ex = np.array([hydrogen(R)[-2:] for R in Rvals])
```

```text
one-electron Hartree, exchange and residual / Eh 0.3293428830196532 -0.283045025054605 0.046297857965048206
```

### Read the molecular numbers

At 1.4 bohr the RHF orbital gives Fock exchange near $-0.65869$ hartree and local exchange near $-0.56609$ hartree. Half their difference, taking local minus Fock, is $+0.04630$ hartree. This is precisely the residual left after removing one spin occupation. The identity holds for any frozen doubly occupied orbital because both occupied spin channels contributed equal local terms.

Try the following prediction before moving the slider. At long separation the symmetry-restricted orbital remains delocalized across the two atoms. Even if the exchange curves become close, that cannot certify the total dissociation energy. The opposite-spin pair distribution is still missing the avoidance seen in T06. To diagnose the state itself use Q10's natural occupations rather than the difference between two exchange energies.

## 7 · Explore the geometry in momentum and real space

In the first panel move the two Fermi spheres apart. Their projected disks are a cross section. The shaded area under the curve in the middle panel uses the three-dimensional volume. Independently change the H₂ separation and compare the exchange contributions. The RHF reference becomes a poor description of dissociation, even when its exchange integral is evaluated exactly.

```python
def exchange_view(transfer,distance):
    from matplotlib.patches import Circle
    fig,(l,p,r) = plt.subplots(1,3,figsize=(11,3.55),layout="constrained")
    for x,color in ((-transfer/2,blue),(transfer/2,red)):
        l.add_patch(Circle((x,0),1,color=color,alpha=.42))
    l.set(xlim=(-2.25,2.25),ylim=(-1.2,1.2),aspect="equal",title="Fermi spheres · slice",
          xlabel="kₓ / K",ylabel="kᵧ / K")
    q = np.linspace(0,2.25,151)
    p.fill_between(q,overlap(q,1),color=blue,alpha=.16)
    p.plot(q,overlap(q,1),color=blue)
    p.scatter(transfer,overlap(transfer,1),color=red,zorder=4)
    p.set(title="Overlap at K = 1",xlabel="q / K",ylabel="Volume / K³")
    k = np.argmin(abs(Rvals-distance))
    for col,label,color in [(0,"Local",red),(1,"Fock",blue)]:
        r.plot(Rvals,Ex[:,col],color=color,label=label)
        r.scatter(distance,Ex[k,col],color=color)
    r.set(title=f"H₂ · {distance:.1f} bohr",xlabel="R / bohr",ylabel="Exchange / Eh")
    r.legend()
    plt.show()

exchange_view(1.,1.4)
```

![Overlap of Fermi spheres and local versus orbital exchange along the H₂ bond](figures/20-lda-exchange-1.png)

```python
display(widgets.interactive(exchange_view,
    transfer=widgets.FloatSlider(min=0.,max=2.2,value=1.,step=.05,description="q / K",continuous_update=False),
    distance=widgets.SelectionSlider(options=list(Rvals),value=1.4,description="R / bohr",continuous_update=False)))
```

## 8 · Two checks to carry forward

**What if you count both spins twice?** Using the total density in each spin channel changes the number of occupied states and makes the magnitude of exchange too large by $2^{4/3}$ for an unpolarized sample. A separate count of electrons on the molecular grid reveals the mistake.

**Can a spin swap alter the energy?** Exchanging alpha and beta leaves $`f_x`$ unchanged and swaps the two potentials. Chapter 21 tests this symmetry when each correlation potential depends on both densities.

**Reading and source tour.** Start with [Dirac on exchange](https://doi.org/10.1017/S0305004100016108), then follow [Libxc's LDA exchange expression](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/lda_exc/lda_x.mpl), [PySCF's Libxc wrapper](https://pyscf.org/_modules/pyscf/dft/libxc.html#eval_xc) and [the restricted numerical integrator](https://pyscf.org/_modules/pyscf/dft/numint.html#nr_rks). Compare T06's two-electron hole derivation with the direct $`J_{11}`$ calculation here.

[← 19](https://github.com/Dilawars9/inside-dft/blob/main/chapters/19-soc-xas.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [21 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/21-vwn-and-pw92.md)
