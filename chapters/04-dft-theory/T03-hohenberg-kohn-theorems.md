# T03 · The Hohenberg–Kohn theorems in a polarizing potential

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T03-hohenberg-kohn-theorems.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T03-hohenberg-kohn-theorems.ipynb)

[← T02](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T02-functional-derivatives.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T04 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T04-levy-lieb-search.md)

**If two potentials produce the same density, how much can they differ?** Begin with two-electron H₂ at a fixed distance. Transfer a fraction of the attractive charge between its centres without changing the basis. Construct the interacting Hamiltonian, compare two ground states and measure the two variational inequalities behind the Hohenberg–Kohn argument.

The calculation uses a continuum molecular Hamiltonian projected onto a Gaussian basis. At zero bias it describes H₂. Finite biases are controlled model potentials on that geometry. The last experiment exhibits a nonconstant potential that the finite calculation cannot detect.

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

## 1 · Separate the universal part from the external potential

Fix the electron count, statistics, kinetic operator and electron interaction. For a scalar, local, spin-independent external potential write

```math
\hat H_v=\hat T+\hat W+\sum_i v(\mathbf r_i),\qquad
E[v]=\inf_{\|\Psi\|=1}\left(\langle\hat T+\hat W\rangle_\Psi+\int v n_\Psi\right).
```

The integral shorthand includes $d^3r$. We study **electronic** energies. A nuclear constant or a classical energy of the sources would depend on how we realized $v$. Including such a term here would change derivatives with respect to the source.

A shift $`v\mapsto v+c`$ adds $Nc$ to each eigenvalue. The ground eigenspace and its densities are unchanged. Any inverse mapping must therefore identify potentials modulo constants, up to equality almost everywhere.

## 2 · Prove the two steps of the first theorem

Suppose $v,w$ have ground states $`\Psi_v,\Psi_w`$ with densities $`n_v,n_w`$. Evaluate each Hamiltonian in the other state. The internal energies cancel within each comparison.

```math
\begin{aligned}
g_v&=E[w]+\int(v-w)n_w-E[v]\ge 0,\\[0pt]
g_w&=E[v]+\int(w-v)n_v-E[w]\ge 0,\\[0pt]
g_v+g_w&=\int(v-w)(n_w-n_v).
\end{aligned}
```

**Step one.** If the densities coincide, the nonnegative gaps must both vanish. Equality in the variational principle places each state in the other ground space. This argument survives degeneracy. Replacing both inequalities by strict inequalities without excluding common ground states would assume part of the result.

**Step two.** For a shared eigenstate subtract the two Schrödinger equations,

```math
\left[\sum_i(v-w)(\mathbf r_i)-(E[v]-E[w])\right]\Psi=0.
```

For the continuum problem assume a common wavefunction nonzero almost everywhere, as justified for the usual Coulomb class by unique continuation results. Divide away from its nodes. For almost every fixed set of the other coordinates the remaining function of $`\mathbf r_1`$ must be constant almost everywhere. Thus $v-w$ is constant. The step requires assumptions on the potentials and wavefunction. In a degenerate ground space a density need not select a unique state.

## 3 · The second theorem and a measurable response

Let $F[n]$ be the least internal energy compatible with $n$ over the chosen class of states. Each admissible trial density satisfies

```math
F[n]+\int vn\ge E[v].
```

A ground density attains equality when a ground state exists. T04 constructs such a functional explicitly in a small space. Here use a family $`v_\lambda=v_0+\lambda q`$. Every fixed trial state gives an affine function of $`\lambda`$. Their lower envelope $`E(\lambda)`$ is concave. In detail, at a convex combination of two arguments, each line is bounded below by the same combination of the two minima. Taking the infimum preserves that lower bound.

For an isolated differentiable ground branch, differentiate the normalized expectation. Both state-derivative terms sum to $`E\,d\langle\Psi|\Psi\rangle/d\lambda=0`$, leaving

```math
E'(\lambda)=\langle\hat Q\rangle_\lambda=\int q n_\lambda,\qquad
\hat Q=\sum_i q(\mathbf r_i).
```

For $`\lambda_b\gt\lambda_a`$, the gap sum implies $`E'(\lambda_b)\le E'(\lambda_a)`$. At a crossing individual minimizing states still give supporting lines even if there is no single derivative.

## 4 · Build a controlled molecular perturbation

Fix the nuclei on the $z$ axis at $`\pm0.7`$ bohr and define $`q=1/r_A-1/r_B`$. Positive $`\lambda`$ weakens attraction to the left centre and strengthens it on the right. The effective external charges are $`1-\lambda`$ and $`1+\lambda`$. Holding basis functions fixed keeps the trial spaces identical. The calculation omits changes in basis and source repulsion by design.

Use the symmetric inverse square root $X=S^{-1/2}$ to obtain orthonormal orbitals. Define $h$ and $Q$ in that frame. In PySCF `int1e_rinv` returns a positive inverse-distance operator at a chosen origin. No nuclear sign or charge is included.

```python
from pyscf import ao2mo, fci
m = gto.M(atom="H 0 0 -.7; H 0 0 .7",unit="Bohr",basis="cc-pvdz",verbose=0)
S = m.intor("int1e_ovlp")
s,U = np.linalg.eigh(S)
X = (U/np.sqrt(s))@U.T
np.testing.assert_allclose(X.T@S@X,np.eye(len(S)),atol=2e-13)
def rinv(center):
    with m.with_rinv_origin(center):
        return m.intor("int1e_rinv")
A,B = [rinv(center) for center in m.atom_coords()]
np.testing.assert_allclose(-A-B,m.intor("int1e_nuc"),atol=1e-12)
h = X.T@(m.intor("int1e_kin")-A-B)@X
Q = X.T@(A-B)@X
n = len(h)
eri = ao2mo.restore(1,ao2mo.kernel(m,X),n)
print("spatial functions",n,"smallest overlap eigenvalue",s[0])
```

```text
spatial functions 10 smallest overlap eigenvalue 0.04374697759186452
```

## 5 · Solve the two-electron problem from products

Take one alpha and one beta electron. In the determinant basis $`|i\alpha,j\beta\rangle`$ the beta label runs fastest. Opposite-spin exchange vanishes between the two assignments. For real orthonormal spatial orbitals,

```math
H_{ij,kl}=h_{ik}\delta_{jl}+\delta_{ik}h_{jl}+(ik|jl).
```

The first two terms are Kronecker products. Permuting the middle indices changes the chemists' integral tensor into the matrix row and column order. A normalized real coefficient table $`C_{ij}`$ gives $D=CC^T+C^TC$ by tracing beta and alpha respectively. Compare with the independent string-based FCI algorithm before scanning.

```python
def two_electron_matrix(h, eri):
    """One alpha and one beta in real orthonormal orbitals, chemists' ERIs."""
    h,eri = np.asarray(h),np.asarray(eri)
    n = len(h)
    if h.shape != (n,n) or eri.shape != (n,)*4:
        raise ValueError("Incompatible orbital dimensions")
    I = np.eye(n)
    return np.kron(h,I)+np.kron(I,h)+eri.transpose(0,2,1,3).reshape(n*n,n*n)

H = two_electron_matrix(h,eri)
W = np.kron(Q,np.eye(n))+np.kron(np.eye(n),Q)
def solve(lam):
    e,Y = np.linalg.eigh(H+lam*W)
    c = Y[:,0].reshape(n,n)
    D = c@c.T+c.T@c
    np.testing.assert_allclose(np.trace(D),2.)
    np.testing.assert_allclose(c,c.T,atol=1e-10)
    return e[0],np.trace(Q@D),D,Y[:,0]

for lam in (0.,.3):
    E,slope,D,y = solve(lam)
    e0,ci = fci.direct_spin1.kernel(h+lam*Q,eri,n,(1,1),tol=1e-12)
    print("bias, electronic E, derivative",lam,E,slope)
    np.testing.assert_allclose(E,e0,atol=2e-11,rtol=0)
    np.testing.assert_allclose(D,fci.direct_spin1.make_rdm1(ci,n,(1,1)),atol=2e-9)
```

```text
bias, electronic E, derivative 0.0 -1.8776844462828624 -3.816391647148976e-15
bias, electronic E, derivative 0.3 -1.9621343621884342 -0.5575938841178674
```

## 6 · Evaluate both gaps and the curvature

At $a=0$ and $b=0.3$, evaluate the two crossed expectation values directly. Then independently calculate the gap sum from density matrices. Exchanging the potential labels in only one expression reverses its sign.

```python
a,b = 0.,.3
Ea,qa,Da,ya = solve(a)
Eb,qb,Db,yb = solve(b)
ga = yb@(H+a*W)@yb-Ea
gb = ya@(H+b*W)@ya-Eb
print("variational gaps / Eh",ga,gb,"sum",ga+gb)
assert min(ga,gb) > 0
np.testing.assert_allclose(ga+gb,(b-a)*np.trace(Q@(Da-Db)),atol=1e-12)
step = 1e-4
np.testing.assert_allclose((solve(b+step)[0]-solve(b-step)[0])/(2*step),qb,atol=2e-7)
```

```text
variational gaps / Eh 0.08282824932979116 0.0844499159055716 sum 0.16727816523536276
```

For another check, differentiate the eigenvalue equation and project onto excited root $k$. Its contribution to the wavefunction derivative is $`\langle k|\hat Q|0\rangle/(E_0-E_k)`$. Differentiating the expectation of $`\hat Q`$ gives

```math
E''=2\sum_{k\ne0}\frac{|\langle k|\hat Q|0\rangle|^2}{E_0-E_k}\le0.
```

The negative denominators explain why charge flows toward the deeper well. A constant shift has no transition elements. It produces a linear energy shift without changing the density.

```python
e,Y = np.linalg.eigh(H)
curv = 2*np.sum((Y[:,1:].T@W@Y[:,0])**2/(e[0]-e[1:]))
finite = (solve(step)[1]-solve(-step)[1])/(2*step)
print("curvature from spectrum and slope differences",curv,finite)
np.testing.assert_allclose(curv,finite,rtol=1e-6)
shift = .17
shifted = two_electron_matrix(h+shift*np.eye(n),eri)
np.testing.assert_allclose(shifted,H+2*shift*np.eye(n*n),atol=2e-14)
```

```text
curvature from spectrum and slope differences -1.8946789665984147 -1.8946789625942824
```

### Read the inequalities as energy bounds

At zero bias symmetry gives $`q_a=\langle\hat Q\rangle_a=0`$. The frozen zero-bias state predicts no linear stabilization. Relaxing the state at $b=0.3$ lowers its energy by $0.08445$ hartree compared with that prediction. Now bring the polarized state back to the original potential without relaxing it. It costs $0.08283$ hartree above the original ground state. The sum is $0.16728$ hartree, also obtained from $0.3[0-(-0.55759)]$.

The curvature predicts $`E(0.3)-E(0)\approx\frac12(-1.89468)(0.3)^2=-0.08526`$ hartree. Odd orders vanish by reflection symmetry. Comparing the quadratic estimate with the actual stabilization measures the nonlinear response over this interval. A second-order expansion is local even when the energy remains concave globally.

## 7 · Move a supporting line across the energy curve

In the left panel each dashed line keeps a wavefunction fixed while the potential varies. Their vertical errors at the opposite anchor are the two gaps. The right panel is an axial slice through a three-dimensional density. Always compute $E'$ with the full spatial integral or the full matrix trace.

```python
biases = np.round(np.linspace(-.5,.5,41),3)
rows = [solve(l) for l in biases]
energies,moments = np.array([(r[0],r[1]) for r in rows]).T
np.testing.assert_allclose(energies,energies[::-1],atol=1e-12,rtol=0)
assert np.all(np.diff(moments) <= 1e-11)
z = np.linspace(-3,3,301)
phi = m.eval_gto("GTOval_sph",np.column_stack([0*z,0*z,z]))@X
def axial(D):
    return np.sum((phi@D)*phi,axis=1)

def hk_view(bias):
    E,q,D,_ = rows[np.argmin(abs(biases-bias))]
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    l.plot(biases,energies,color=blue,label="Ground energy")
    l.plot(biases,Ea+qa*biases,"--",color=gold,label="Fixed at 0")
    l.plot(biases,E+q*(biases-bias),"--",color=red,label="Fixed at selection")
    l.scatter(bias,E,color=red,zorder=4)
    l.set(title=f"Bias {bias:+.3f} · slope {q:+.3f}",xlabel="Charge transfer parameter λ",ylabel="Electronic E / Eh")
    l.legend(fontsize=8)
    r.plot(z,axial(Da),color=gold,label="H₂")
    r.plot(z,axial(D),color=blue,label="Selected")
    r.set(title="Density on the bond axis",xlabel="z / bohr",ylabel="n / bohr⁻³")
    r.legend()
    plt.show()

hk_view(.3)
```

![Electronic energy and variational upper bounds for H₂ under a charge bias, with the bond density](figures/T03-hohenberg-kohn-theorems-1.png)

```python
display(widgets.interactive(hk_view,bias=widgets.SelectionSlider(
    options=list(biases),value=.3,description="λ",continuous_update=False)))
```

## 8 · A blind direction in this basis

On the molecular axis the chosen basis contains only s and p shells. Their azimuthal orders have magnitude at most one, so products contain harmonics up to order two. In bohr coordinates consider $u=x(x^2-3y^2)e^{-r^2}$. Its angular dependence is $`\cos(3\varphi)`$ multiplied by a radial factor in the transverse plane. Every AO matrix element vanishes by azimuthal orthogonality. Verify the angular integral on one ring with a uniform periodic rule that resolves all harmonics in the product.

```python
assert max(m.bas_angular(i) for i in range(m.nbas)) == 1
angle = 2*np.pi*np.arange(32)/32
x,y = .8*np.cos(angle),.8*np.sin(angle)
ring = np.column_stack((x,y,np.full_like(x,.25)))
values = x*(x*x-3*y*y)*np.exp(-np.sum(ring**2,axis=1))
ao = m.eval_gto("GTOval_sph",ring)
projection = ao.T@(values[:,None]*ao)/len(x)
print("largest sampled perturbation and projected entry",abs(values).max(),abs(projection).max())
assert abs(values).max() > .1 and abs(projection).max() < 1e-14
```

```text
largest sampled perturbation and projected entry 0.25361684022713465 4.037819917197386e-18
```

**What changes with d functions?** A p–d product can have order three. That removes the angular protection for this example. A finite collection of AO products still cannot distinguish arbitrary functions. The projected eigenvalue equation holds inside that span and cannot be divided pointwise by a continuum eigenfunction. This is why the numerical gap experiment illustrates the variational argument and cannot prove continuum uniqueness.

**Sources.** Read [Hohenberg and Kohn](https://doi.org/10.1103/PhysRev.136.B864) with [Penz et al. on density–potential mapping](https://doi.org/10.1021/acsphyschemau.2c00069) for the separation of the two steps. Compare [PySCF's molecular integral origins](https://pyscf.org/_modules/pyscf/gto/mole.html) and [direct FCI implementation](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html) with the matrix built here.

[← T02](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T02-functional-derivatives.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T04 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T04-levy-lieb-search.md)
