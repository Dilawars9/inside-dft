# Q07 · The molecular Hamiltonian and the H₂⁺ bond

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q07-molecular-hamiltonian.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q07-molecular-hamiltonian.ipynb)

[← Q06](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q06-variational-principle.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q08 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md)

**If the electronic energy drops as two nuclei approach, why does a molecule have a finite bond length?** Derive the fixed-nuclei problem from the molecular Hamiltonian, evaluate two-centre hydrogen integrals without an integral library and find the zero of the total force. Then repeat the force calculation in a Gaussian basis using PySCF.

Q06 varied trial functions at fixed geometry. Now the geometry itself changes. M07 supplies the generalized eigenproblem. Q04 explains how to use an electronic potential in a nuclear equation. Distances are in bohr, energies in hartree and forces in hartree per bohr.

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

## 1 · Account for every particle and pair

Let $i,j$ denote electrons, $A,B$ nuclei, and $`M_A`$ a nuclear mass in electron masses. Ignore external fields, relativity and spin-dependent interactions. Before separating any motion the laboratory-frame Hamiltonian is

```math
\begin{aligned}
\hat H&=\hat T_N+\hat H_e(\mathbf R)+V_{NN}(\mathbf R),\\[0pt]
\hat T_N&=-\sum_A \frac{1}{2M_A}\nabla_A^2,\qquad
V_{NN}=\sum_{A\lt B}\frac{Z_AZ_B}{R_{AB}},\\[0pt]
\hat H_e&=-\frac12\sum_i\nabla_i^2
-\sum_{iA}\frac{Z_A}{r_{iA}}+\sum_{i\lt j}\frac1{r_{ij}}.
\end{aligned}
```

Only pairs of identical particle types need an ordering restriction. The electron–nucleus term counts every cross pair once. H₂⁺ has two attractive terms, one nuclear repulsion and zero electron pairs. That makes a useful check on any purported correlation contribution.

## 2 · Where the Born–Oppenheimer approximation enters

For each nuclear configuration solve $`\hat H_e\phi_k=E_k^e\phi_k`$ and normalize over electronic variables. Expand the whole state as $`\Psi=\sum_k \chi_k(\mathbf R)\phi_k(\mathbf r;\mathbf R)`$. The nuclear gradients act on both factors.

```math
\nabla_A^2(\chi_k\phi_k)=
\phi_k\nabla_A^2\chi_k+2\nabla_A\chi_k\cdot\nabla_A\phi_k
+\chi_k\nabla_A^2\phi_k.
```

Project onto electronic state $j$ at fixed geometry. Define $`\mathbf d_{jk}^A=\langle\phi_j|\nabla_A\phi_k\rangle_e`$ and $`\tau_{jk}^A=\langle\phi_j|\nabla_A^2\phi_k\rangle_e`$. The resulting nuclear equations are coupled.

```math
(\hat T_N+E_j^e+V_{NN})\chi_j
-\sum_{Ak}\frac{2\mathbf d_{jk}^A\cdot\nabla_A\chi_k+\tau_{jk}^A\chi_k}{2M_A}
=E\chi_j.
```

In the single-surface approximation used here we omit these derivative terms and follow one electronic root. The potential is $`U_j=E_j^e+V_{NN}`$. Nuclear kinetic energy is still needed for vibrations. The inverse masses help suppress derivative terms but a small electronic gap can make state mixing important. This chapter computes the potential and its slope. Q04 solves a nuclear problem on such a curve.

## 3 · A two-function molecular Hamiltonian from atomic 1s orbitals

Use normalized atomic exponentials $`A=e^{-r_A}/\sqrt\pi`$ and $`B=e^{-r_B}/\sqrt\pi`$ at proton separation $R$. The isolated hydrogen equation for $A$ gives $`\hat h A=-A/2-A/r_B`$. By symmetry $`h_{AA}=h_{BB}=a`$ and $`h_{AB}=h_{BA}=b`$.

```math
S=\langle A|B\rangle,\qquad
J=\int\frac{A^2}{r_B}d^3r,\qquad K=\int\frac{AB}{r_A}d^3r,
\qquad a=-\tfrac12-J,\quad b=-\tfrac12 S-K.
```

We define $J,K$ as positive one-electron attraction magnitudes. Q09 uses the same letters for two-electron Coulomb and exchange integrals. There is only one electron here.

### Evaluate the diagonal attraction

About nucleus A a spherical shell of radius $r$ has probability $`4r^2e^{-2r}\,dr`$. The angular average of the inverse distance to B is $`1/\max(r,R)`$ from Q06. Split at the second nucleus.

```math
J(R)=\frac{4}{R}\int_0^R r^2e^{-2r}\,dr+
4\int_R^\infty r e^{-2r}\,dr
=\frac1R-\left(1+\frac1R\right)e^{-2R}.
```

### Evaluate overlap and the off-diagonal attraction

Use prolate spheroidal coordinates $`\xi=(r_A+r_B)/R`$, $`\eta=(r_A-r_B)/R`$ and azimuth $`\varphi`$. Then $`r_A=R(\xi+\eta)/2`$, $`r_B=R(\xi-\eta)/2`$. The triangle inequalities give $`\xi\ge1`$ and $`-1\le\eta\le1`$. In cylindrical coordinates $`z=R\xi\eta/2`$ and $`\rho^2=R^2(\xi^2-1)(1-\eta^2)/4`$. Taking the determinant for $`(\rho^2/2,z)`$ yields the volume element $`R^3(\xi^2-\eta^2)d\xi\,d\eta\,d\varphi/8`$.

The product $`AB=e^{-R\xi}/\pi`$ depends on only one coordinate. Integrating azimuth gives a factor $`2\pi`$. For $S$, integrate $`\xi^2-\eta^2`$ over $`\eta`$. For $K$, division by $`r_A`$ leaves a factor proportional to $`\xi-\eta`$ whose odd term vanishes.

```math
\begin{aligned}
S&=\frac{R^3}{2}\int_1^\infty e^{-R\xi}(\xi^2-1/3)d\xi
=e^{-R}(1+R+R^2/3),\\[0pt]
K&=R^2\int_1^\infty \xi e^{-R\xi}d\xi=e^{-R}(1+R).
\end{aligned}
```

```python
def h2plus_1s(distance):
    """Analytic H2+ overlap, diagonal and off-diagonal h in unscaled 1s functions."""
    R = np.asarray(distance,float)
    if not np.all(np.isfinite(R) & (R > 0)):
        raise ValueError("The internuclear distance must be positive and finite")
    S = np.exp(-R)*(1+R+R**2/3)
    J = 1/R-(1+1/R)*np.exp(-2*R)
    K = (1+R)*np.exp(-R)
    return S,-.5-J,-.5*S-K

from scipy.integrate import quad
def integrate(R):
    S = R**3/2*quad(lambda x: np.exp(-R*x)*(x*x-1/3),1,np.inf)[0]
    J = quad(lambda r: 4*r*r*np.exp(-2*r)/R,0,R)[0]
    J += quad(lambda r: 4*r*np.exp(-2*r),R,np.inf)[0]
    K = R**2*quad(lambda x: x*np.exp(-R*x),1,np.inf)[0]
    return S,-.5-J,-.5*S-K

for R in [1.,2.,4.]:
    print(R,"S, a, b",np.round(h2plus_1s(R),8))
    np.testing.assert_allclose(h2plus_1s(R),integrate(R),atol=2e-10,rtol=0)
```

```text
1.0 S, a, b [ 0.8583854 -1.2293294 -1.1649516]
2.0 S, a, b [ 0.5864529 -0.9725265 -0.6992323]
4.0 S, a, b [ 0.1892616 -0.7495807 -0.186209 ]
```

## 4 · Solve the secular equation and differentiate it

M07 gives the symmetric and antisymmetric roots $`(a\pm b)/(1\pm S)`$. Add $1/R$ once. The symmetric root is lower here. At large distance $`J\sim1/R`$ while $S,K$ decay exponentially. Thus the attraction to the distant proton cancels its nuclear repulsion at leading order. The limit is the hydrogen 1s energy.

For the symmetric branch $`\epsilon=(a+b)/(1+S)`$ differentiate the quotient.

```math
U'=\frac{a'+b'-\epsilon S'}{1+S}-\frac1{R^2},
\qquad S'=-\frac{R+R^2}{3}e^{-R},\qquad K'=-Re^{-R}.
```

With $J'=-1/R^2+(2+2/R+1/R^2)e^{-2R}$ the remaining terms follow by substitution. The generalized force towards increasing separation is $-U'$. Report the electronic and nuclear components separately to see the cancellation.

```python
def surfaces(R):
    S,a,b = h2plus_1s(R)
    return (a+b)/(1+S)+1/R,(a-b)/(1-S)+1/R

def forces(R):
    S,a,b = h2plus_1s(R)
    e = (a+b)/(1+S)
    ds = -(R+R**2)*np.exp(-R)/3
    dj = -1/R**2+(2+2/R+1/R**2)*np.exp(-2*R)
    dk = -R*np.exp(-R)
    electronic = -(-dj-.5*ds-dk-e*ds)/(1+S)
    return electronic,1/R**2

for R in [1.4,2.,3.2]:
    h = 1e-5
    fd = -(surfaces(R+h)[0]-surfaces(R-h)[0])/(2*h)
    print("R, electronic, nuclear, sum",R,*forces(R),sum(forces(R)))
    np.testing.assert_allclose(sum(forces(R)),fd,atol=1e-9,rtol=0)
```

```text
R, electronic, nuclear, sum 1.4 -0.24333884832086525 0.5102040816326532 0.2668652333117879
R, electronic, nuclear, sum 2.0 -0.1961956115573719 0.25 0.05380438844262811
R, electronic, nuclear, sum 3.2 -0.11940788364436769 0.09765624999999999 -0.021751633644367704
```

## 5 · Locate the minimum without a black-box optimizer

Bracket a change from outward force at short distance to inward force at longer distance. Bisection halves the interval each step. A force zero alone could be a maximum. Check the sign change and estimate the second derivative independently.

```python
lo,hi = 1.3,4.
assert sum(forces(lo))>0>sum(forces(hi))
for _ in range(48):
    mid = (lo+hi)/2
    if sum(forces(mid)) > 0:
        lo = mid
    else:
        hi = mid
Re = (lo+hi)/2
Umin = surfaces(Re)[0]
h = .001
curvature = (surfaces(Re+h)[0]-2*Umin+surfaces(Re-h)[0])/h**2
print("R minimum / bohr, U / Eh, curvature / Eh bohr⁻²",Re,Umin,curvature)
print("model depth / Eh",-.5-Umin)
assert curvature > 0 and abs(sum(forces(Re))) < 1e-12
```

```text
R minimum / bohr, U / Eh, curvature / Eh bohr⁻² 2.4928304103594385 -0.5648309923708077 0.06283308739973847
model depth / Eh 0.0648309923708077
```

## 6 · A separate force calculation in a moving Gaussian basis

Differentiate $`Hc=Sc\epsilon`$ and left-multiply by $`c^\dagger`$. Hermiticity cancels the terms involving $c'$, and $`c^\dagger S c=1`$ leaves

```math
\epsilon'=c^\dagger(H'-\epsilon S')c.
```

Here $H'$ differentiates the entire integral matrix, including the geometry dependence of its basis functions. The $S'$ contribution accounts for changing normalization. It is only one part of the moving-basis correction. Compute both derivatives with displaced **integrals**, leaving the central orbital fixed in these contractions. Compare with the PySCF analytic gradient and with differences of relaxed total energies.

```python
from scipy.linalg import eigh
def matrices(R):
    m = gto.M(atom=[("H",(0.,0.,-R/2)),("H",(0.,0.,R/2))],
              basis="cc-pvdz",unit="Bohr",charge=1,spin=1,verbose=0)
    return m,scf.hf.get_hcore(m),m.intor("int1e_ovlp")

def gaussian(R):
    m,H,S = matrices(R)
    return eigh(H,S,eigvals_only=True)[0]+m.energy_nuc()

R,h = 2.,1e-4
m,H,S = matrices(R)
e,C = eigh(H,S)
c = C[:,0]
_,Hp,Sp = matrices(R+h)
_,Hm,Sm = matrices(R-h)
dH,dS = (Hp-Hm)/(2*h),(Sp-Sm)/(2*h)
incomplete = c@dH@c-1/R**2
full = incomplete-e[0]*(c@dS@c)
finite = (gaussian(R+h)-gaussian(R-h))/(2*h)
mf = scf.RHF(m).run()
grad = mf.nuc_grad_method().kernel()
analytic = (grad[1,2]-grad[0,2])/2
print("slopes without metric, full, relaxed FD, PySCF",incomplete,full,finite,analytic)
np.testing.assert_allclose([full,finite],analytic,rtol=0,atol=2e-7)
assert abs(incomplete-full)>1e-3
```

```text
slopes without metric, full, relaxed FD, PySCF 0.2603495741332643 0.0022029669505101435 0.0022029661428391023 0.002202966629235137
```

The factor of one half in the analytic gradient contraction comes from moving the two nuclei by $`\mp dR/2`$. These Gaussian calculations and the unscaled Slater calculation use different trial spaces. Their minima need not agree.

## 7 · Explore the energy and force

Move the marker across the minimum. The dashed vertical line marks the force zero of the analytic model. The thin grey curve is the Gaussian ground result. Both force components belong to the analytic model. The plot starts at finite separation because the antisymmetric normalization becomes poorly conditioned as the centres coincide.

```python
radii = np.linspace(1.2,6.,101)
sampled = np.array([gaussian(r) for r in radii])
def bond_view(distance):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.8),layout="constrained")
    lower,upper = surfaces(radii)
    ax.plot(radii,lower,color=blue,label="1s symmetric")
    ax.plot(radii,upper,color=red,label="1s antisymmetric")
    ax.plot(radii,sampled,color=".45",ls="--",label="cc-pVDZ ground")
    ax.axhline(-.5,color=".7",ls=":")
    ax.scatter(distance,surfaces(distance)[0],color=gold,zorder=3)
    ax.set(title=f"H₂⁺ at {distance:.2f} bohr",ylabel="Total energy / Eh")
    fe,fn = forces(radii)
    for y,color,name in [(fe,blue,"Electronic"),(fn,red,"Nuclei"),(fe+fn,gold,"Total")]:
        bx.plot(radii,y,color=color,label=name)
    bx.axhline(0,color=".6",lw=.8)
    bx.scatter(distance,sum(forces(distance)),color=gold,zorder=3)
    bx.set(title=f"Force {sum(forces(distance)):+.4f}",ylabel="Force / Eh per bohr")
    for a in [ax,bx]:
        a.axvline(Re,color=".55",ls=":",lw=1)
        a.set_xlabel("R / bohr")
        a.legend(frameon=False,fontsize=8)
    plt.show()

bond_view(2.)
```

![H₂⁺ energy curves and nuclear and electronic contributions to the bond force](figures/Q07-molecular-hamiltonian-1.png)

```python
display(widgets.interactive(bond_view,distance=widgets.FloatSlider(
    min=1.2,max=6.,value=2.,step=.02,description="R / bohr",continuous_update=False)))
```

## 8 · Worked extensions and sources

**Why can an imperfect energy give an even worse force?** The variational argument in Q06 is pointwise in geometry. A small, positive, geometry-dependent energy error can have a slope of either sign. Compare the two curves at the Slater minimum and at two bohr before trusting a force from a small basis.

**Change isotope.** In this fixed-nuclei approximation H₂⁺ and D₂⁺ have the same $U(R)$ at a common geometry. The nuclear kinetic operator changes, shifting the vibrational levels. A finite-mass correction would require more terms than the clamped calculation.

Read [Born and Oppenheimer's original paper](https://doi.org/10.1002/andp.19273892002) for the separation problem. Compare the [two-centre integrals in the UC Davis notes](https://chem.libretexts.org/Courses/University_of_California_Davis/UCD_Chem_110A%3A_Physical_Chemistry__I/UCD_Chem_110A%3A_Physical_Chemistry_I_%28Larsen%29/Lectures/26%3A_Molecular_Orbitals_and_Diatomics) after accounting for sign conventions. Follow [PySCF molecular integrals](https://pyscf.org/_modules/pyscf/gto/mole.html) and the [gradient implementation](https://pyscf.org/_modules/pyscf/grad/rhf.html) to identify nuclear and electronic terms. Q08 introduces electron exchange by building a three-electron wavefunction.

[← Q06](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q06-variational-principle.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q08 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md)
