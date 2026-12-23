# Q06 · The variational principle, screening and Rayleigh–Ritz

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q06-variational-principle.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q06-variational-principle.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q06-variational-principle.ipynb)

[← Q05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q07 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md)

**How can a wavefunction give an excellent energy while still having the wrong shape near a nucleus?** Prove that a trial energy bounds the ground energy from above, optimize a Gaussian on hydrogen and derive how one electron screens another in helium. Finally change the size of a molecular trial space for H₂⁺ without changing the Hamiltonian.

Use Q03 for expectations, Q04 for the hydrogen spectrum and M07 for nonorthogonal matrices. Throughout, energies are in hartree, lengths in bohr and nuclei are fixed. The electronic Hamiltonian is nonrelativistic.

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

## 1 · An upper bound and its assumptions

Let $`\hat H`$ be self-adjoint and bounded below with ground energy $`E_0`$. For a nonzero trial vector in its energy form domain define the Rayleigh quotient

```math
\mathcal E[\psi]=\frac{\langle\psi|\hat H|\psi\rangle}{\langle\psi|\psi\rangle}.
```

The energy numerator can also be defined by the quadratic form, for instance the integrated squared gradient for the kinetic energy. Suppose first that the eigenstates form a discrete orthonormal basis. Expand a normalized trial vector as $`\sum_n a_n|n\rangle`$. Insert this sum on both sides of $`\hat H`$. The eigenvalue equation and orthogonality remove the cross terms.

```math
\mathcal E-E_0=\sum_{n>0}|a_n|^2(E_n-E_0)\ge0.
```

The same argument integrates the spectral weight over a continuum. Equality requires all weight to lie in the ground eigenspace. For electrons we must use the correct antisymmetric space. If we restrict the symmetry further, the minimum targets the lowest energy allowed by that restriction.

Consider a mixture $`\cos t\,|1s\rangle+\sin t\,|2s\rangle`$ of hydrogen eigenstates. The excited amplitude changes linearly near zero, but the excess energy is $`3\sin^2 t/8`$. The first-order error vanishes. A general observable with a nonzero off-diagonal element can still have a first-order error.

```python
for t in [.2,.1,.05,.025]:
    a = np.array([np.cos(t),np.sin(t)])
    energy = (a*a)@np.array([-.5,-.125])
    print(f"angle {t:.3f}   excited amplitude {a[1]:.6f}   ΔE {energy+.5:.8f}")
    np.testing.assert_allclose(energy+.5,.375*np.sin(t)**2)
```

```text
angle 0.200   excited amplitude 0.198669   ΔE 0.01480106
angle 0.100   excited amplitude 0.099833   ΔE 0.00373752
angle 0.050   excited amplitude 0.049979   ΔE 0.00093672
angle 0.025   excited amplitude 0.024997   ΔE 0.00023433
```

## 2 · A single Gaussian, all integrals by hand

Choose $`\phi_a=N_a e^{-ar^2}`$ with $`a\gt 0`$. The one-dimensional Gaussian integral is $`\sqrt{\pi/p}`$, so the three-dimensional integral is $`(\pi/p)^{3/2}`$. Set $p=2a$ to get $`N_a=(2a/\pi)^{3/4}`$. Differentiating the integral with respect to $p$ supplies the second moment $`\langle r^2\rangle=3/(4a)`$.

For kinetic energy use $`\nabla\phi_a=-2a\mathbf r\phi_a`$ and integration by parts. For attraction to a nucleus of charge $Z$, integrate the angular directions first.

```math
\begin{aligned}
T &=\tfrac12\int|\nabla\phi_a|^2d^3r=2a^2\langle r^2\rangle=\tfrac32 a,\\[0pt]
V &=-4\pi Z N_a^2\int_0^\infty r e^{-2ar^2}dr
=-2Z\sqrt{2a/\pi},\\[0pt]
E'(a)&=\tfrac32-Z\sqrt{2/\pi}\,a^{-1/2}.
\end{aligned}
```

The positive stationary exponent is $`a_*=8Z^2/(9\pi)`$. Its second derivative is positive. Increasing $a$ contracts the orbital, which improves attraction but increases the kinetic penalty. The optimized energy is $`-4Z^2/(3\pi)`$. At the optimum the scale derivative gives $2T+V=0$, even though the Gaussian is approximate.

```python
from scipy.integrate import quad
def hydrogen(a):
    return 1.5*a-2*np.sqrt(2*a/np.pi)

a0 = 8/(9*np.pi)
N = (2*a0/np.pi)**.75
weight = lambda r: 4*np.pi*r**2*N**2*np.exp(-2*a0*r*r)
T = quad(lambda r: 2*a0**2*r*r*weight(r),0,np.inf)[0]
V = quad(lambda r: -weight(r)/r,0,np.inf)[0]
print("exponent, T, V, E, 2T+V",a0,T,V,T+V,2*T+V)
np.testing.assert_allclose([T+V,2*T+V],[hydrogen(a0),0],atol=1e-11)
print("density at proton, Gaussian and exact",N**2,1/np.pi)
```

```text
exponent, T, V, E, 2T+V 0.2829421210522584 0.4244131815783873 -0.848826363156775 -0.42441318157838764 -3.3306690738754696e-16
density at proton, Gaussian and exact 0.07644808161943585 0.3183098861837907
```

A smooth radial Gaussian has zero slope at the origin. The exact $`e^{-r}/\sqrt\pi`$ has logarithmic radial derivative $-1$ there. Even satisfying the virial relation cannot establish that the nuclear cusp is correct.

## 3 · Optimize the shape by expanding the linear space

Combine normalized Gaussians with fixed exponents $`a_i`$. For a pair set $`p=a_i+a_j`$. The product has radial factor $e^{-pr^2}$. The same Gaussian integral and its derivative yield

```math
S_{ij}=\left(\frac{2\sqrt{a_i a_j}}{p}\right)^{3/2},\quad
T_{ij}=S_{ij}\frac{3a_i a_j}{p},\quad
V_{ij}=-2ZS_{ij}\sqrt{\frac p\pi}.
```

The Rayleigh quotient is now $`c^\dagger Hc/(c^\dagger Sc)`$. Vary $`c^*`$ with the normalization enforced by a multiplier $E$. The coefficient of every independent variation must vanish, giving $Hc=ESc$. Diagonalize the positive overlap and build $`X=U\,\mathrm{diag}(s^{-1/2})`$ so $`X^\dagger S X=I`$. The normalized Ritz vectors are $X$ times the eigenvectors of the transformed Hamiltonian.

```python
def gaussian_hydrogen(exponents, charge=1.):
    """Overlap and Hamiltonian for normalized, concentric s Gaussians."""
    a = np.asarray(exponents,float)
    if a.ndim != 1 or not a.size or not np.all(np.isfinite(a) & (a > 0)):
        raise ValueError("Supply a list of positive finite exponents")
    p = a[:,None]+a[None,:]
    product = a[:,None]*a[None,:]
    S = (2*np.sqrt(product)/p)**1.5
    T = S*3*product/p
    V = -2*charge*S*np.sqrt(p/np.pi)
    return S,T+V

def ritz(H,S):
    s,U = np.linalg.eigh(S)
    if s[0] <= 1e-12*s[-1]:
        raise ValueError("Inspect the linear dependence before changing the space")
    X = U/np.sqrt(s)
    E,Y = np.linalg.eigh(X.T@H@X)
    return E,X@Y

exps = [a0,.075,1.1,4.,16.,64.]
bounds = []
for k in range(1,len(exps)+1):
    S,H = gaussian_hydrogen(exps[:k])
    E,C = ritz(H,S)
    bounds.append(E[0])
    contact = abs((2*np.array(exps[:k])/np.pi)**.75 @ C[:,0])**2
    print(f"{k} functions  E {E[0]: .9f}   ρ(0) {contact:.6f}   cond(S) {np.linalg.cond(S):.2f}")
assert min(bounds) >= -.5-1e-11
assert max(np.diff(bounds)) <= 1e-11
```

```text
1 functions  E -0.424413182   ρ(0) 0.076448   cond(S) 1.00
2 functions  E -0.439826018   ρ(0) 0.058956   cond(S) 6.53
3 functions  E -0.486817477   ρ(0) 0.150205   cond(S) 17.72
4 functions  E -0.497304722   ρ(0) 0.222787   cond(S) 33.24
5 functions  E -0.499374780   ρ(0) 0.270957   cond(S) 47.71
6 functions  E -0.499622731   ρ(0) 0.293918   cond(S) 58.80
```

The previous coefficient vector padded by zero is always an allowed trial in the next space. This proves non-increase for nested spaces. It does not guarantee monotonic improvement of the contact density. Each finite combination still has zero radial derivative at the nucleus.

Check the analytic matrices with uncontracted PySCF shells. PySCF orders exponents within the shell list. Build an explicit permutation from the actual exponents instead of assuming the input order.

```python
def basis(exponents):
    return {"H":[[0,[float(a),1.]] for a in exponents]}

atom = gto.M(atom="H 0 0 0",spin=1,basis=basis(exps),verbose=0)
order = [np.argmin(abs(np.array(exps)-atom.bas_exp(i)[0])) for i in range(atom.nbas)]
idx = np.ix_(order,order)
np.testing.assert_allclose(atom.intor("int1e_ovlp"),S[idx],atol=1e-12)
np.testing.assert_allclose(scf.hf.get_hcore(atom),H[idx],atol=1e-11)
print("largest Gaussian energy error against PySCF / Eh",
      abs(scf.RHF(atom).run().e_tot-bounds[-1]))
```

```text
largest Gaussian energy error against PySCF / Eh 1.7763568394002505e-15
```

## 4 · How helium changes the optimum

For helium use a normalized spatial product of two $1s$ Slater functions with the same exponent $`\zeta`$, paired with the normalized antisymmetric singlet spin function from Q05. Each spatial factor is $`\phi_\zeta=(\zeta^3/\pi)^{1/2}e^{-\zeta r}`$. Each contributes $`\zeta^2/2-Z\zeta`$.

The missing integral is the mutual repulsion. Average $`1/r_{12}`$ over the direction of electron 2 at fixed lengths. Put $`x=\cos\theta`$ and integrate the inverse square root.

```math
\frac12\int_{-1}^{1}\frac{dx}{\sqrt{r^2+s^2-2rsx}}
=\frac{r+s-|r-s|}{2rs}=\frac1{\max(r,s)}.
```

For the radial distribution $`p(r)=4\zeta^3r^2 e^{-2\zeta r}`$, split the square of positive radii into two equal triangles. In the triangle $`s\le r`$ the angular average is $1/r$. Substitute $`x=2\zeta r`$ and use the enclosed mass from Q01.

```math
\begin{aligned}
J&=2\int_0^\infty\frac{p(r)}r\int_0^r p(s)\,ds\,dr\\[0pt]
&=2\zeta\int_0^\infty x e^{-x}[1-e^{-x}(1+x+x^2/2)]\,dx\\[0pt]
&=2\zeta(1-1/4-1/4-3/16)=5\zeta/8.
\end{aligned}
```

Thus $`E_{\rm He}=\zeta^2-2Z\zeta+5\zeta/8`$. Completing the square gives $`\zeta_*=Z-5/16`$. Electron repulsion favours a more diffuse orbital. The product cannot adjust its shape to the instantaneous position of the other electron.

```python
def helium(zeta):
    return zeta**2-4*zeta+5*zeta/8

z0 = 2-5/16
def repulsion(zeta):
    def integrand(r):
        x = 2*zeta*r
        inside = 1-np.exp(-x)*(1+x+x*x/2)
        return 8*zeta**3*r*np.exp(-x)*inside
    return quad(integrand,0,np.inf)[0]

print("effective charge, J, optimized energy / Eh",z0,repulsion(z0),helium(z0))
print("energy gained from screening / Eh",helium(2.)-helium(z0))
np.testing.assert_allclose(repulsion(z0),5*z0/8,atol=1e-11)
```

```text
effective charge, J, optimized energy / Eh 1.6875 1.0546875000000002 -2.84765625
energy gained from screening / Eh 0.09765625
```

## 5 · Explore two variational families

Move each exponent through its own minimum. Hydrogen uses a Gaussian exponent in inverse squared bohr. Helium uses an exponential decay constant in inverse bohr. The gold lines mark the analytic stationary points. The two sliders use different dimensions.

```python
def trial_view(exponent,charge):
    fig,axes = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    for ax,f,grid,value,opt,label,name in [
        (axes[0],hydrogen,np.linspace(.03,1,300),exponent,a0,"a / bohr⁻²","Hydrogen Gaussian"),
        (axes[1],helium,np.linspace(1,2.5,300),charge,z0,"ζ / bohr⁻¹","Helium product")]:
        ax.plot(grid,f(grid),color=blue)
        ax.axvline(opt,color=gold,ls="--")
        ax.scatter(value,f(value),color=red,s=60,zorder=3)
        ax.set(xlabel=label,ylabel="Energy / Eh",title=f"{name}  ·  {f(value):.4f} Eh")
    plt.show()

trial_view(.45,2.)
```

![Variational hydrogen and helium energies as the trial orbitals change size](figures/Q06-variational-principle-1.png)

```python
display(widgets.interactive(trial_view,
    exponent=widgets.FloatSlider(min=.03,max=1.,step=.01,value=.45,description="H a",continuous_update=False),
    charge=widgets.FloatSlider(min=1.,max=2.5,step=.0125,value=2.,description="He ζ",continuous_update=False)))
```

## 6 · Molecular transfer and a worked diagnostic

Place a copy of the same growing Gaussian list on each proton of H₂⁺ at $R=2$. Here PySCF supplies multicentre integrals. Our Ritz solver optimizes the orbital, and the independent one-electron PySCF calculation checks the total energy. Since the distance is fixed, adding the common nuclear repulsion leaves the ordering of the variational estimates unchanged.

```python
molecular = []
for k in range(1,len(exps)+1):
    m = gto.M(atom="H 0 0 -1; H 0 0 1",unit="Bohr",charge=1,spin=1,
              basis=basis(exps[:k]),verbose=0)
    eps,coeff = ritz(scf.hf.get_hcore(m),m.intor("int1e_ovlp"))
    energy = eps[0]+m.energy_nuc()
    molecular.append(energy)
    np.testing.assert_allclose(energy,scf.RHF(m).run().e_tot,atol=1e-10,rtol=0)
    print(k,"functions per centre",round(energy,9),"Eh")
assert max(np.diff(molecular)) < 1e-10
```

```text
1 functions per centre -0.499426977 Eh
2 functions per centre -0.499805247 Eh
3 functions per centre -0.574470302 Eh
4 functions per centre -0.586241666 Eh
5 functions per centre -0.589443622 Eh
6 functions per centre -0.589710493 Eh
```

**Why does adding tight s functions eventually help very little?** The two-centre expansion can improve radial resolution around each nucleus but lacks explicit local angular polarization. Try an extra p shell on each centre. Keep all existing functions and compare the energy gain with the final s-only increment.

**When would the argument fail?** Changing the separation, the Hamiltonian or the integration approximation breaks the simple nested-space comparison. A finite-difference spectrum like Q04 needs its own convergence analysis. For excited Ritz roots, a bound requires the appropriate ordered subspace argument. Minimizing one arbitrary trial function returns a ground-state estimate.

For the hydrogen example see [Rioux's Gaussian trial calculation](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Quantum_Tutorials_%28Rioux%29/10%3A_Approximate_Quantum__Mechanical_Methods/10.20%3A_Gaussian_Trial_Wavefunction_for_the_Hydrogen_Atom). Compare the screening derivation with [MIT 5.61, helium](https://ocw.mit.edu/courses/5-61-physical-chemistry-fall-2017/a851bf63608742b9982e5866130276aa_DpNZ70Uam0M.pdf). Inspect [PySCF's basis and integral interface](https://pyscf.org/pyscf_api_docs/pyscf.gto.html) and [the core Hamiltonian](https://pyscf.org/_modules/pyscf/scf/hf.html). Q07 varies the separation and accounts for the moving basis explicitly.

[← Q05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q07 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q07-molecular-hamiltonian.md)
