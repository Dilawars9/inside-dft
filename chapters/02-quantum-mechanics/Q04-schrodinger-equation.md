# Q04 · Boundary conditions, hydrogen and the H₂ vibrational ladder

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q04-schrodinger-equation.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q04-schrodinger-equation.ipynb)

[← Q03](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q03-operators-and-observables.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q05 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md)

**Which energies belong to the molecule, and which ones did we create by putting walls around it?** Build a radial Schrödinger solver, recover the hydrogen spectrum and diagnose the effects of finite spacing and a finite box separately. Then use the same kinetic operator to predict vibrational spacings for two isotopes on one molecular potential.

Use Q03's eigenstates and M09's central differences. We separate electronic and nuclear problems explicitly. The atom has a fixed point nucleus. The molecular potential comes from repeated restricted Hartree–Fock calculations. The nuclear motion is a one-dimensional, zero-rotation Born–Oppenheimer approximation.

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

## 1 · From a time equation to boundary conditions

For a time-independent Hamiltonian substitute $`\Psi(\mathbf r,t)=\psi(\mathbf r)T(t)`$ in $`i\partial_t\Psi=\hat H\Psi`$. Where division is possible the spatial and temporal sides must equal the same constant $E$. The time equation gives $T(t)=e^{-iEt}$ up to a prefactor. The spatial equation must still satisfy regularity, normalization and boundary conditions.

For a central potential write $`\psi=R_\ell(r)Y_{\ell m}(\theta,\phi)`$, with the angular function normalized over solid angle. Q05 develops the angular momentum eigenvalue $`\ell(\ell+1)`$. The radial part of the Laplacian contains $R''+2R'/r$. Put $u=rR$. Differentiating $u$ twice gives $u''=rR''+2R'$. After multiplication by $r$ the first derivative disappears.

```math
-\frac{1}{2\mu}u''(r)+
\left[V(r)+\frac{\ell(\ell+1)}{2\mu r^2}\right]u(r)=E u(r),
\qquad \int_0^\infty |u(r)|^2\,dr=1.
```

The radial Jacobian $r^2$ is now inside $|u|^2$. For regular hydrogenic solutions $u(0)=0$, even when the full 1s orbital is finite and nonzero there. At large radius a bound state decays. Replace infinity by a wall at $L$ and impose $u(L)=0$. We must move that wall to test its influence.

## 2 · Turn the differential equation into three diagonals

Partition $[0,L]$ into $N+1$ equal intervals of width $h$. Keep only interior radii $`r_i=ih`$ for $`i=1,\ldots,N`$. Adding Taylor expansions at $`r_i\pm h`$ cancels odd powers.

```math
\frac{u_{i+1}-2u_i+u_{i-1}}{h^2}
=u_i''+\frac{h^2}{12}u_i^{(4)}+O(h^4).
```

Multiply by $`-1/(2\mu)`$. Define $`k=1/(2\mu h^2)`$. The diagonal is $`2k+V_{\rm eff}(r_i)`$ and both adjacent entries are $-k$. The first and last rows each omit the known zero boundary value. No division by zero occurs because there is no matrix row at the nucleus.

```python
def radial_diagonals(r, potential, mass=1., ell=0):
    """Interior diagonals of a uniform-grid radial Hamiltonian in atomic units."""
    r = np.asarray(r,float)
    V = np.asarray(potential,float)
    if r.ndim != 1 or r.size < 2 or r.shape != V.shape or np.any(r <= 0):
        raise ValueError("Supply at least two positive interior radii and matching values")
    h = r[1]-r[0]
    if h <= 0 or not np.allclose(np.diff(r),h,rtol=1e-10,atol=1e-13):
        raise ValueError("Use a uniform increasing grid")
    if mass <= 0 or ell < 0 or int(ell) != ell:
        raise ValueError("Use positive mass and nonnegative integer angular momentum")
    k = 1/(2*mass*h*h)
    diagonal = 2*k + V + ell*(ell+1)/(2*mass*r*r)
    return diagonal, np.full(len(r)-1,-k)

# Inspect the four interior points of a five-interval box.
r = np.arange(1.,5.)
diag,off = radial_diagonals(r,-1/r)
matrix = np.diag(diag)+np.diag(off,1)+np.diag(off,-1)
print("H / Eh on a deliberately coarse grid\n",matrix)
trial = np.array([.2,.4,.1,.05])
curvature = np.diff(np.r_[0.,trial,0.],n=2)
np.testing.assert_allclose(matrix@trial,-.5*curvature-trial/r,atol=1e-14)
```

```text
H / Eh on a deliberately coarse grid
 [[ 0.        -0.5        0.         0.       ]
 [-0.5        0.5       -0.5        0.       ]
 [ 0.        -0.5        0.6666667 -0.5      ]
 [ 0.         0.        -0.5        0.75     ]]
```

A symmetric tridiagonal solver can return just the lowest eigenpairs. We construct the operator ourselves and use SciPy for that linear algebra step. The solver normalizes each discrete column to $`\sum_i |v_i|^2=1`$. To interpret a column as function values with $`h\sum_i|u_i|^2=1`$, divide by $`\sqrt h`$. This formula includes the endpoint trapezoidal rule since both omitted endpoints vanish.

```python
from scipy.linalg import eigh_tridiagonal
def solve_grid(r,V,mass=1.,ell=0,count=3):
    d,b = radial_diagonals(r,V,mass,ell)
    E,U = eigh_tridiagonal(d,b,select="i",select_range=(0,count-1))
    h = r[1]-r[0]
    U /= np.sqrt(h)
    np.testing.assert_allclose(h*U.T@U,np.eye(count),atol=1e-9)
    return E,U

def atom(L,h,ell=0,count=3):
    r = np.linspace(0,L,round(L/h)+1)[1:-1]
    E,U = solve_grid(r,-1/r,ell=ell,count=count)
    return r,E,U

r,energies,U = atom(60,.02)
print("1s, 2s, 3s / Eh",energies)
print("2p, 3p / Eh",atom(60,.02,ell=1,count=2)[1])
print("finite-grid 2s−2p splitting / Eh",energies[1]-atom(60,.02,ell=1)[1][0])
np.testing.assert_allclose(energies,-.5/np.arange(1,4)**2,atol=6e-5,rtol=0)
```

```text
1s, 2s, 3s / Eh [-0.49995   -0.1249969 -0.0555549]
2p, 3p / Eh [-0.125001 -0.055556]
finite-grid 2s−2p splitting / Eh 4.166574083738772e-06
```

## 3 · Check a wavefunction and a spectrum independently

For hydrogen $`\mu=1`$, $V=-1/r$. The exact ground radial function is $`u_{1s}=2r e^{-r}`$. Substitution gives $u''=2(r-2)e^{-r}$ and $-u''/2-u/r=-u/2$. This checks both sign and energy scale. The exact energy depends on the principal number $n$ as $-1/(2n^2)$. At fixed $`\ell`$, $n$ starts at $`\ell+1`$. A 2s state has one interior radial node. A 2p state has none.

Choose a global sign for each numerical column before plotting. Count sign changes only in a region with significant amplitude. Roundoff far into a decaying tail can create spurious nodes.

```python
h = r[1]-r[0]
exact = 2*r*np.exp(-r)
print("1s overlap magnitude",abs(h*exact@U[:,0]))
print("mean radius / bohr",h*r@U[:,0]**2)
def nodes(column):
    active = column[abs(column)>1e-6*abs(column).max()]
    return np.count_nonzero(active[1:]*active[:-1]<0)

counts = [nodes(u) for u in U.T]
print("s-state interior nodes",counts)
assert counts == [0,1,2]
np.testing.assert_allclose(h*r@U[:,0]**2,1.5,atol=2e-4,rtol=0)
```

```text
1s overlap magnitude 0.999999993001166
mean radius / bohr 1.5001000099939326
s-state interior nodes [np.int64(0), np.int64(1), np.int64(2)]
```

## 4 · Vary one numerical assumption at a time

First leave the wall far out and halve the spacing. A leading $h^2$ error predicts a ratio near four. Next hold the spacing fixed and move the wall. The diffuse 3s state is more sensitive than 1s. The wall confines the electron and can produce positive discrete eigenvalues that would belong to the continuum on an infinite domain.

```python
print("spacing, 1s error, successive ratio")
previous = None
for step in [.32,.16,.08,.04,.02]:
    error = abs(atom(48,step,count=1)[1][0]+.5)
    print(step,error,previous/error if previous is not None else "—")
    previous = error
print("wall, 1s and 3s energies")
for wall in [6,10,20,40,60]:
    print(wall,atom(wall,.025)[1][[0,2]])

fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.5),layout="constrained")
for j,color in enumerate([blue,red,gold]):
    u = U[:,j]*np.sign(U[0,j])
    ax.plot(r,u,color=color,label=f"{j+1}s")
    bx.plot(r,u*u,color=color,label=f"{j+1}s")
for panel in [ax,bx]:
    panel.axhline(0,color=".7",lw=.7)
    panel.set(xlim=(0,28),xlabel="r / bohr")
    panel.legend(frameon=False)
ax.set(title="Hydrogen radial functions",ylabel="u / bohr⁻¹ᐟ²")
bx.set(title="Radial probability density",ylabel="|u|² / bohr⁻¹")
plt.show()
```

```text
spacing, 1s error, successive ratio
0.32 0.012183790307274844 —
0.16 0.00315968383698928 3.8560156445539273
0.08 0.0007974501943494028 3.962233452795253
0.04 0.00019984015985430315 3.9904401344094067
0.02 4.9990002865041294e-05 3.9976024885178423
wall, 1s and 3s energies
6 [-0.4991986  0.6316501]
10 [-0.4999212  0.0914206]
20 [-0.4999219 -0.0499167]
40 [-0.4999219 -0.0555533]
60 [-0.4999219 -0.0555546]
```

![Hydrogen radial functions and their probability densities for the first three s states](figures/Q04-schrodinger-equation-1.png)

The physical 2s and 2p levels are degenerate in this nonrelativistic Coulomb problem. Their finite-grid splitting is a numerical diagnostic. A finite-difference energy is not guaranteed to obey a basis-set variational bound. Check convergence rather than interpreting tiny splittings as new physics.

## 5 · Replace the electron coordinate by a bond length

For two nuclei with masses $`m_A,m_B`$ let $`\mathbf R=\mathbf R_B-\mathbf R_A`$ and $`\mathbf X`$ be their centre of mass. Solving for the two positions and substituting their velocities in the kinetic energy separates translation and relative motion.

```math
\frac12m_A|\dot{\mathbf R}_A|^2+\frac12m_B|\dot{\mathbf R}_B|^2
=\frac12(m_A+m_B)|\dot{\mathbf X}|^2+\frac12\mu|\dot{\mathbf R}|^2,
\quad \mu=\frac{m_A m_B}{m_A+m_B}.
```

At zero rotational angular momentum the reduced nuclear radial equation has exactly our tridiagonal form. The potential is now a molecular **total** energy at each fixed bond length. It already includes nuclear repulsion. The kinetic prefactor uses the nuclear reduced mass in electron masses. For identical nuclei the reduced mass is half the individual mass.

Build a smooth RHF/cc-pVDZ curve over the region needed for low vibrations. Solve all electronic problems once. A cubic spline interpolates the results for both isotopes. This is a local teaching model. Restricted Hartree–Fock becomes unreliable for stretched H₂, and this finite window cannot establish a dissociation energy.

```python
from scipy.interpolate import CubicSpline
from scipy.constants import physical_constants as pc
def electronic(R):
    mol = gto.M(atom=[("H",(0,0,-R/2)),("H",(0,0,R/2))],unit="Bohr",
                basis="cc-pvdz",verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    if not mf.converged:
        raise ArithmeticError(f"SCF failed at {R} bohr")
    return mf.e_tot

knots = np.linspace(.5,3.7,81)
total = np.array([electronic(R) for R in knots])
surface = CubicSpline(knots,total,extrapolate=False)
from scipy.optimize import minimize_scalar
minimum = minimize_scalar(surface,bounds=(1.,2.),method="bounded")
assert minimum.success
Re,Emin = minimum.x,minimum.fun
masses = {label:pc[name+"-electron mass ratio"][0]/2
          for label,name in [("H₂","proton"),("D₂","deuteron")]}
wn = pc["hartree-inverse meter relationship"][0]/100
print("minimum / bohr, energy / Eh",Re,Emin)
print("reduced masses",masses)
print("off-knot error / Eh",surface(1.44)-electronic(1.44))
```

```text
minimum / bohr, energy / Eh 1.41342298467349 -1.1287461258949931
reduced masses {'H₂': 918.076336713, 'D₂': 1835.2414838275}
off-knot error / Eh -2.602870652346212e-08
```

## 6 · Separate isotope physics from model error

Near the minimum $`V(R)-V(R_e)\simeq k(R-R_e)^2/2`$, where $`k=V''(R_e)`$. The harmonic spacing in atomic units is $`\sqrt{k/\mu}`$. Thus the D₂ to H₂ harmonic ratio is $`\sqrt{\mu_H/\mu_D}`$. The actual first spacing from the asymmetric curve need not equal the harmonic one. Subtract the **same** electronic minimum before computing both ladders. Only differences between levels enter the vibrational transition.

Use a second wall position and a coarser potential to assess sensitivity. These checks vary different approximations. The table reports wavenumbers in inverse centimetres, using the energy conversion from SciPy's constants.

```python
def ladder(label,curve=surface,limits=(.5,3.7),panels=1600):
    R = np.linspace(*limits,panels+1)[1:-1]
    vals,states = solve_grid(R,curve(R)-Emin,mass=masses[label],count=4)
    return R,vals,states

levels = {key:ladder(key) for key in masses}
coarse = CubicSpline(knots[::2],total[::2],extrapolate=False)
def fundamental(result):
    return wn*np.diff(result[1])[0]

for key,mu in masses.items():
    harmonic = np.sqrt(surface(Re,2)/mu)*wn
    freq = fundamental(levels[key])
    print(key,"harmonic, first interval / cm⁻¹",harmonic,freq)
    print("changes from coarser grid, moved walls, coarser potential / cm⁻¹",
          fundamental(ladder(key,panels=800))-freq,
          fundamental(ladder(key,limits=(.6,3.5),panels=1450))-freq,
          fundamental(ladder(key,curve=coarse))-freq)
print("D₂/H₂ ratio",fundamental(levels["D₂"])/fundamental(levels["H₂"]))
assert 0 < fundamental(levels["D₂"]) < fundamental(levels["H₂"])
```

```text
H₂ harmonic, first interval / cm⁻¹ 4584.715969028082 4377.655923404702
changes from coarser grid, moved walls, coarser potential / cm⁻¹ -0.11649312657573319 0.00046810137064312585 -0.004289412198886566
D₂ harmonic, first interval / cm⁻¹ 3242.688442398688 3138.5779914409477
changes from coarser grid, moved walls, coarser potential / cm⁻¹ -0.1208562120696115 2.696760930120945e-07 -0.003200974325864081
D₂/H₂ ratio 0.7169540151981458
```

The [NIST hydrogen constants](https://webbook.nist.gov/cgi/cbook.cgi?ID=C1333740&Mask=1000) list a ground-state harmonic constant near 4401 cm⁻¹. Compare it with the harmonic output. The finite level spacing is a different observable. Refining the grid cannot remove errors in the electronic potential or recover neglected nonadiabatic effects.

## 7 · Inspect the nuclear wavefunctions

Switch isotope and vibrational index. The filled curve is a probability density on a separate axis. In the energy panel the horizontal lines mark the four levels above the common minimum. Look for the narrower ground distribution of the heavier isotope and count nodes as the vibrational number increases.

```python
def isotope_view(isotope,level):
    R,vals,states = levels[isotope]
    u = states[:,level]
    prob = u**2
    mean_R = (R[1]-R[0])*(R@prob)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    ax.plot(R,wn*(surface(R)-Emin),color=blue)
    for j,E in enumerate(vals):
        ax.axhline(wn*E,color=red if j==level else ".75",lw=2 if j==level else 1)
    ax.set(ylim=(-300,18000),ylabel="Energy above minimum / cm⁻¹",
           title=f"{isotope}  ·  v = {level}   ·   {wn*vals[level]:.0f} cm⁻¹")
    bx.fill_between(R,prob,color=blue,alpha=.18)
    bx.plot(R,prob,color=blue)
    bx.axvline(mean_R,color=red,ls="--")
    bx.set(ylabel="Probability density / bohr⁻¹",title=f"Mean bond length {mean_R:.3f} bohr")
    for panel in [ax,bx]:
        panel.set(xlim=(.6,2.8),xlabel="Internuclear distance / bohr")
    plt.show()

isotope_view("H₂",2)
```

![A vibrational state and its probability density on the shared H₂ and D₂ potential](figures/Q04-schrodinger-equation-2.png)

```python
display(widgets.interactive(isotope_view,
    isotope=widgets.RadioButtons(options=list(masses)),
    level=widgets.IntSlider(min=0,max=3,value=2,description="Level v",continuous_update=False)))
```

## 8 · Worked extensions and reading

**Check the zero of energy.** Adding a constant to every potential sample adds that constant to every diagonal element. Each eigenvalue shifts equally and no transition changes. The eigenvectors are unchanged up to phases or degeneracies.

```python
R,vals,states = levels["H₂"]
shifted,_ = solve_grid(R,surface(R)-Emin+.1,mass=masses["H₂"],count=4)
np.testing.assert_allclose(shifted-vals,.1,atol=1e-10,rtol=0)
print("nodes by vibrational level",[nodes(u) for u in states.T])
```

```text
nodes by vibrational level [np.int64(0), np.int64(1), np.int64(2), np.int64(3)]
```

**If the box wall moves inside a turning point**, the imposed zero truncates a physically important oscillatory region. Enlarging the basis of the electronic calculation cannot repair a misplaced nuclear boundary. Check both wall positions and the spacing before interpreting the spectrum.

Read [MIT 8.04 on the radial equation](https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/d1dbe77bd49b6a2eab52401dba351f64_MIT8_04S16_LecNotes20_21.pdf), [SciPy's tridiagonal solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh_tridiagonal.html) and the [NIST constants compilation](https://physics.nist.gov/cuu/Constants/). Trace the molecular energy to [PySCF's RHF driver](https://pyscf.org/_modules/pyscf/scf/hf.html) and check where nuclear repulsion enters. P04 explains the electronic self-consistency loop used for every point.

[← Q03](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q03-operators-and-observables.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q05 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md)
