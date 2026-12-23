# T04 · A density-constrained search for the hydrogen molecule

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T04-levy-lieb-search.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T04-levy-lieb-search.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T04-levy-lieb-search.ipynb)

[← T03](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T05 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T05-kohn-sham-equations.md)

**Two states have identical electron densities but different repulsions. Which energy should a density functional assign?** We solve the inner and outer minimizations explicitly for the singlet of H₂ in STO-3G. First hold the entire spatial density fixed and vary the wavefunction. Then release the density and recover the molecular ground energy. Finally reconstruct a local potential that selects a chosen interior density.

Use Q09 for determinant couplings, Q10 for pair densities and T03 for supporting lines. Everything below uses atomic units. The numerical results concern a finite orbital space, a fixed spin sector and inversion-symmetric densities.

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

## 1 · Reorder the variational problem

Group all normalized antisymmetric finite-kinetic-energy states by their densities. Write $`\Psi\mapsto n`$ for this constraint. The external energy is constant in each group.

```math
\begin{aligned}
F_{\rm LL}[n]&=\inf_{\Psi\mapsto n}\langle\Psi|\hat T+\hat W|\Psi\rangle,\\[0pt]
E[v]&=\inf_n\left\{F_{\rm LL}[n]+\int vn\right\}.
\end{aligned}
```

The outer domain includes densities obtainable from admissible states, whether or not some local potential has them as ground densities. These are the distinct notions of $N$-representability and ground-state $v$-representability. Empty groups cost $`+\infty`$. In the usual continuum setting a nonnegative density with integral $N$ and $`\sqrt n`$ of finite Sobolev $H^1$ norm belongs to the ordinary finite-kinetic-energy domain. A fixed finite basis imposes additional shape constraints.

Allowing statistical mixtures $`\Gamma`$ produces the ensemble search over positive unit-trace density operators. Mixing two feasible ensembles mixes both their densities and internal energies linearly, so the ensemble minimum is convex. A complementary construction is

```math
F_{\rm Lieb}[n]=\sup_v\left\{E[v]-\int vn\right\}.
```

Each term is a lower bound to any feasible internal energy by the variational principle. In the standard dual density and potential spaces the Lieb functional is the lower-semicontinuous convex formulation. A pure-state search need not be convex in general. We will exhibit a pure minimizer and a matching lower bound for the specific densities considered here.

## 2 · Construct all three singlet configurations

Let $a,b$ be normalized hydrogen AOs with positive overlap $s$. Form $`g=(a+b)/\sqrt{2(1+s)}`$ and $`u=(a-b)/\sqrt{2(1-s)}`$. The singlet spin function is antisymmetric. Its spatial partner is symmetric, so an orthonormal basis is

```math
|G\rangle=g(1)g(2),\qquad
|U\rangle=u(1)u(2),\qquad
|O\rangle=[g(1)u(2)+u(1)g(2)]/\sqrt2 .
```

The first two are even under simultaneous inversion and the last is odd. Split off nuclear attraction $v$ entirely when computing the internal matrix. Write $`t_{ij}`$ for kinetic integrals and $(ij|kl)$ for chemists' repulsion integrals.

```math
\begin{aligned}
A &=2t_{gg}+(gg|gg), & B &=2t_{uu}+(uu|uu),\\[0pt]
K &=(gu|gu), & C_o&=t_{gg}+t_{uu}+(gg|uu)+K.
\end{aligned}
```

The double substitution has zero one-body coupling. The odd singlet receives a **positive** exchange term from its symmetric spatial cross term. Project the full four-dimensional alpha–beta product matrix into the three singlets to verify every entry.

```python
from pyscf import ao2mo, fci
def problem(R):
    m = gto.M(atom=f"H 0 0 {-R/2}; H 0 0 {R/2}",unit="Bohr",basis="sto-3g",verbose=0)
    s = m.intor("int1e_ovlp")[0,1]
    X = np.array([[1.,1.],[1.,-1.]])/np.sqrt([2+2*s,2-2*s])
    t = X.T@m.intor("int1e_kin")@X
    v = X.T@m.intor("int1e_nuc")@X
    eri = ao2mo.restore(1,ao2mo.kernel(m,X),2)
    A,B = 2*t[0,0]+eri[0,0,0,0],2*t[1,1]+eri[1,1,1,1]
    K = eri[0,1,0,1]
    odd = np.trace(t)+eri[0,0,1,1]+K
    M = np.array([[A,K,0],[K,B,0],[0,0,odd]])
    P = np.array([[1,0,0,0],[0,0,0,1],[0,1,1,0]],float).T
    P[:,2] /= np.sqrt(2)
    direct = np.kron(t,np.eye(2))+np.kron(np.eye(2),t)+eri.transpose(0,2,1,3).reshape(4,4)
    np.testing.assert_allclose(P.T@direct@P,M,atol=1e-12)
    return m,X,t,v,eri,M,(A,B,K,odd)

m,X,t,v,eri,M,pars = problem(1.4)
print("internal singlet matrix / Eh",M,sep="\n")
print("external one-electron matrix / Eh",v,sep="\n")
```

```text
internal singlet matrix / Eh
[[1.8756736 0.1812579 0.       ]
 [0.1812579 3.7711978 0.       ]
 [0.        0.        2.9822129]]
external one-electron matrix / Eh
[[-1.8533368 -0.       ]
 [ 0.        -2.0124535]]
```

## 3 · Fix a density without accidentally fixing the wavefunction

Choose a target

```math
n_p(\mathbf r)=2(1-p)g^2(\mathbf r)+2p\,u^2(\mathbf r),\qquad 0\le p\le1.
```

Here $p$ is half the $u$ occupation. The squares have different values at the midpoint where $u$ vanishes. Thus the full density fixes $p$, even though the two orbitals are both normalized. The parity-odd $gu$ term vanishes for an inversion-even density.

For any phase $`\theta`$ the pure state $`\sqrt{1-p}|G\rangle+e^{i\theta}\sqrt p|U\rangle`$ has precisely this density. A one-electron operator cannot connect a double substitution. The internal energy does retain the coherence,

```math
L(p,\theta)=(1-p)A+pB+2K\sqrt{p(1-p)}\cos\theta.
```

As a Coulomb self-energy of the transition distribution, $K$ is nonnegative. The lowest phase is $`\pi`$. Verify the density by tracing the two-electron coefficient matrix directly. In the printed rows the kinetic term stays fixed while the repulsion changes.

```python
p0 = .2
z = np.linspace(-3,3,201)
orbitals = m.eval_gto("GTOval_sph",np.column_stack((0*z,0*z,z)))@X
target = 2*(orbitals**2)@np.array([1-p0,p0])
for phase in (0,np.pi/2,np.pi):
    c = np.array([np.sqrt(1-p0),np.exp(1j*phase)*np.sqrt(p0),0.])
    C = np.diag(c[:2])
    D = 2*C@C.conj().T
    internal = np.vdot(c,M@c).real
    kinetic = np.trace(D@t).real
    np.testing.assert_allclose(D,2*np.diag([1-p0,p0]),atol=2e-15)
    np.testing.assert_allclose((orbitals@D*orbitals).sum(axis=1),target,atol=2e-15)
    print("phase / π, T, W",phase/np.pi,kinetic,internal-kinetic)
print("p recovered at midpoint",1-target[100]/(2*orbitals[100,0]**2))
```

```text
phase / π, T, W 0.0 1.57560408344471 0.8241806686292201
phase / π, T, W 0.5 1.57560408344471 0.6791743367947332
phase / π, T, W 1.0 1.57560408344471 0.5341680049602466
p recovered at midpoint 0.19999999999999996
```

## 4 · Could the omitted odd configuration win?

A phase scan alone gives only an upper bound. Take **any** singlet density operator with the target density and average it with its inversion. This preserves the density and internal energy, and removes even–odd coherences. Let $w$ be the weight on $O$. Its one-electron occupations are $(1,1)$. Hence the diagonal weights of $G,U$ must be $a=1-p-w/2$ and $b=p-w/2$. Positivity requires $`0\le w\le2\min(p,1-p)`$ and $`|\Gamma_{GU}|^2\le ab`$ from the two-by-two principal minor.

```math
\begin{aligned}
\mathrm{Tr}(\Gamma M)
&=aA+bB+wC_o+2K\mathrm{Re}\,\Gamma_{GU}\\[0pt]
&\ge(1-p)A+pB+w[C_o-(A+B)/2]-2K\sqrt{ab}.
\end{aligned}
```

For the geometries below $`C_o\ge(A+B)/2`$. Increasing $w$ then adds a nonnegative cost and can only decrease $`\sqrt{ab}`$. The best value is attained at $w=0$ with negative maximal coherence. The pure state at phase $`\pi`$ attains the ensemble lower bound. This closes the search over the **entire singlet space** for these densities.

```python
def singlet_search(p, A, B, K, odd):
    """Sharp singlet bound for inversion-even densities under the T04 conditions."""
    p = np.asarray(p,float)
    if not np.all((p >= 0) & (p <= 1)):
        raise ValueError("Half-occupation must lie in [0,1]")
    if K < 0 or odd < .5*(A+B):
        raise ValueError("The proof requires a nonnegative coupling and odd-state cost")
    return (1-p)*A+p*B-2*K*np.sqrt(p*(1-p))

A,B,K,odd = pars
w = np.linspace(0,2*min(p0,1-p0),101)
a,b = 1-p0-w/2,p0-w/2
bound = a*A+b*B+w*odd-2*K*np.sqrt(a*b)
print("odd cost coefficient",odd-.5*(A+B))
print("best internal energy at fixed p",singlet_search(p0,*pars))
np.testing.assert_allclose(bound.min(),singlet_search(p0,*pars))
assert np.argmin(bound)==0
```

```text
odd cost coefficient 0.1587771905118811
best internal energy at fixed p 2.1097720884049567
```

## 5 · Release the constraint and recover the ground state

The even nuclear potential contributes $`2v_{gg}+2p(v_{uu}-v_{gg})`$. Put $`\Delta=B-A+2(v_{uu}-v_{gg})`$. Differentiate the square root in the minimizing functional to obtain the interior stationarity equation,

```math
0=\Delta-K\frac{1-2p}{\sqrt{p(1-p)}},\qquad
p_*=\frac12\left(1-\frac{\Delta}{\sqrt{\Delta^2+4K^2}}\right).
```

To see the sign choice set $x=1-2p$, so $`\Delta=2Kx/\sqrt{1-x^2}`$ and $x$ has the sign of $`\Delta`$. The second derivative is $K/[2(p(1-p))^{3/2}]$ for $`K\gt0`$. The minimum is unique. Inversion averaging makes the even-density restriction sufficient for the ensemble ground energy in this symmetric potential. The pure minimizer attains it.

Compare with PySCF FCI, including nuclear repulsion once in each result. Rebuild the orbitals at each geometry. The basis changes with $R$, so each row defines its own projected search.

```python
series = {}
for R in (1.4,2.6,4.,6.):
    mR,XR,tR,vR,gR,MR,par = problem(R)
    A,B,K,odd = par
    diff = B-A+2*(vR[1,1]-vR[0,0])
    p = .5*(1-diff/np.hypot(diff,2*K))
    E = singlet_search(p,*par)+2*np.diag(vR)@[1-p,p]+1/R
    ref,ci = fci.direct_spin1.kernel(tR+vR,gR,2,(1,1),ecore=1/R)
    D = fci.direct_spin1.make_rdm1(ci,2,(1,1))
    np.testing.assert_allclose(E,ref,atol=1e-11,rtol=0)
    np.testing.assert_allclose(D,2*np.diag([1-p,p]),atol=2e-10)
    series[R] = par,vR,p
    print(f"R {R:3.1f}  odd cost {odd-.5*(A+B):.6f}  p {p:.7f}  total {E:.10f}")
```

```text
R 1.4  odd cost 0.158777  p 0.0127048  total -1.1372759436
R 2.6  odd cost 0.210938  p 0.0931786  total -1.0200239217
R 4.0  odd cost 0.262978  p 0.3219605  total -0.9437784716
R 6.0  odd cost 0.303942  p 0.4735237  total -0.9334021770
```

## 6 · Invert the search with a local potential

Let $`E_c=\min_q[F(q)+cq]`$ where $F$ denotes our singlet internal energy. Then $`E_c-cp\le F(p)`$. Choose $c=-F'(p)$ to attain equality. In the singlet basis the additional operator has diagonal $(0,c,c/2)$. It can be realized by a local scalar potential here. Scale the even nuclear attraction by $`c/[2(v_{uu}-v_{gg})]`$ and subtract its scaled $gg$ expectation as a constant per electron. This works when the diagonal difference is nonzero. The potential is defined only up to the chosen constant.

```python
def supporting(p,par):
    A,B,K,_ = par
    return A-B+K*(1-2*p)/np.sqrt(p*(1-p))

c = supporting(p0,pars)
scale = c/(2*(v[1,1]-v[0,0]))
local = scale*(v-v[0,0]*np.eye(2))
np.testing.assert_allclose(local,np.diag([0,c/2]),atol=1e-12)
ec,Y = np.linalg.eigh(M+np.diag([0,c,c/2]))
print("slope coefficient, recovered p, dual value",c,Y[1,0]**2,ec[0]-c*p0)
np.testing.assert_allclose(ec[0]-c*p0,singlet_search(p0,*pars),atol=1e-12)
np.testing.assert_allclose(Y[1,0]**2+.5*Y[2,0]**2,p0,atol=1e-12)
```

```text
slope coefficient, recovered p, dual value -1.6236373142392742 0.2000000000000001 2.1097720884049562
```

## 7 · Explore the inner and outer searches

Move $p$ while keeping $R$ fixed. The tangent is a lower bound. The dotted vertical mark identifies the physical minimizing density after nuclear attraction is restored. On the right every phase corresponds to the same selected density. Its energy range has width $`4K\sqrt{p(1-p)}`$.

```python
def search_view(distance,p):
    par,V,physical = series[distance]
    A,B,K,_ = par
    q = np.linspace(0,1,251)
    phase = np.linspace(0,2*np.pi,251)
    value = singlet_search(p,*par)
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    l.plot(q,singlet_search(q,*par),color=blue,label="Constrained minimum")
    l.plot(q,value-supporting(p,par)*(q-p),"--",color=gold,label="Supporting line")
    l.axvline(physical,ls=":",color=".3",label="Physical minimum")
    l.scatter(p,value,color=red,zorder=4)
    l.set(xlabel="Half-occupation of u",ylabel="Internal energy / Eh",title=f"H₂ · {distance:.1f} bohr")
    l.legend(fontsize=8)
    r.plot(phase/np.pi,(1-p)*A+p*B+2*K*np.sqrt(p*(1-p))*np.cos(phase),color=blue)
    r.scatter(1,value,color=red,zorder=3)
    r.set(title=f"Fixed density · p = {p:.2f}",xlabel="Relative phase / π",ylabel="Internal energy / Eh")
    plt.show()

search_view(1.4,.2)
```

![Constrained singlet energy, supporting potential and a fixed-density pair-amplitude phase scan in H₂](figures/T04-levy-lieb-search-1.png)

```python
display(widgets.interactive(search_view,
    distance=widgets.SelectionSlider(options=list(series),value=1.4,description="R / bohr"),
    p=widgets.FloatSlider(min=.01,max=.99,value=.2,step=.01,continuous_update=False)))
```

### Reconcile the two minima

At 1.4 bohr and $p=0.2$, the kinetic energy is fixed at about 1.57560 hartree. The phase scan changes the repulsion from about 0.82418 to 0.53417 hartree. Their difference equals $`4(0.181258)\sqrt{0.2(0.8)}`$. Even a perfect density measurement cannot resolve this phase directly. The constrained search selects the lower value at that density.

The physical density is a separate optimization. The external potential contributes a coefficient $`2(v_{uu}-v_{gg})\approx-0.31823`$ hartree at 1.4 bohr. Selecting $p=0.2$ requires a much stronger coefficient near $-1.62364$ hartree. Under the physical attraction the minimizing $p$ is only 0.01270. At 6 bohr it reaches 0.47352, giving occupations near 1.053 and 0.947. These approach the two singly occupied natural orbitals expected for separated H atoms.

## 8 · Where does the argument stop?

**Try $p=0$ or $1$.** A doubly occupied orbital realizes either density. The supporting coefficient diverges for nonzero $K$. These endpoints can be approached with increasingly strong bias and need not arise at finite bias in this family.

**Allow triplets.** The open-shell triplet has exchange $-K$. The odd-cost condition must be checked anew. Enlarging the basis likewise introduces additional density constraints and coherences. The function implemented here is a proved result within the stated singlet model. It is unsuitable as a general approximation for other molecules.

**Sources.** Read [Levy's constrained search](https://doi.org/10.1073/pnas.76.12.6062), [Lieb's convex formulation](https://doi.org/10.1002/qua.560240302) and [Penz et al.](https://doi.org/10.1021/acsphyschemau.2c00069) for representability and duality. Inspect the [PySCF FCI solver and density routines](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html) used in the outer check.

[← T03](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T05 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T05-kohn-sham-equations.md)
