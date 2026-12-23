# T07 · The adiabatic connection at fixed density

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T07-adiabatic-connection.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T07-adiabatic-connection.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T07-adiabatic-connection.ipynb)

[← T06](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T06-exchange-correlation-hole.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T08 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T08-density-scaling.md)

**How do we turn the interaction hole into an exchange–correlation energy?** Increase the electron repulsion continuously from zero to its physical strength while adjusting an external potential to keep the density fixed. We will derive the continuum identity and implement a two-site density functional with real H₂ integrals. The example keeps both site populations fixed. We also measure the change in the three-dimensional density to expose the limit of that description.

Use T04 for the constrained search and T06 for the physical hole. The coupling parameter labels a sequence of stationary Hamiltonians.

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

## 1 · Differentiate the constrained minimum

In atomic units let $`\hat W=\sum_{i\lt j}r_{ij}^{-1}`$. For a prescribed density $n$ define

```math
F_\lambda[n]=\min_{\Psi\mapsto n}\langle\Psi|\hat T+\lambda\hat W|\Psi\rangle,\qquad
F_0=T_s,\quad F_1=F .
```

Use ensembles if the minimizing class requires them. Suppose an auxiliary potential $`v_\lambda`$ produces this density at every coupling. Let $`\mathcal E_\lambda`$ denote the ground energy **including** that potential. Subtract its contribution before differentiating,

```math
F_\lambda=\mathcal E_\lambda-\int v_\lambda n,\qquad
\frac{d\mathcal E_\lambda}{d\lambda}
=\langle W\rangle_\lambda+\int n\,\partial_\lambda v_\lambda .
```

The state derivatives cancel by stationarity and normalization. The potential derivative cancels when computing $`F_\lambda'`$. The density derivative vanishes by construction. Thus $`F_\lambda'=\langle W\rangle_\lambda`$ on smooth branches. Equivalently, each admissible state contributes an affine line in $`\lambda`$ and their lower envelope is concave. At a kink the slopes can differ on the two sides. The integral uses the derivative almost everywhere.

## 2 · Connect the hole and the energy

Subtract the classical Hartree energy $`E_H[n]`$, constant along the path. Integrating the derivative gives

```math
\begin{aligned}
W_\lambda[n]&=\langle W\rangle_\lambda-E_H[n],\\[0pt]
E_{xc}[n]&=\int_0^1 W_\lambda[n]\,d\lambda,\\[0pt]
W_\lambda[n]&=\frac12\iint
\frac{n(\mathbf r)h_{xc}^\lambda(\mathbf r,\mathbf r')}{|\mathbf r-\mathbf r'|}
\,d^3r\,d^3r'.
\end{aligned}
```

For a nondegenerate determinant reference $`W_0=E_x`$. Consequently $`E_c=\int_0^1(\langle W\rangle_\lambda-\langle W\rangle_0)d\lambda`$. The Hartree convention cancels in this last difference. The endpoint difference $`U_c=\langle W\rangle_1-\langle W\rangle_0`$ gives only interaction correlation. The remaining $`T_c=E_c-U_c`$ measures the kinetic cost of correlation. Concavity implies $`U_c\le E_c\le0`$ and $`T_c\ge0`$.

An ordinary scan that multiplies the two-electron integrals by $`\lambda`$ while keeping the external field unchanged generally changes the density. The next experiment quantifies the error.

## 3 · Define a molecular two-site problem precisely

Use H₂ at 2.6 bohr. Symmetrically orthogonalize the two STO-3G orbitals to obtain left and right sites. Retain **all** transformed repulsion integrals, including exchange and pair transfer. The only variable external field couples to the site difference $`\hat Q=(\hat n_R-\hat n_L)/2`$. At fixed particle number the scalar $`q=\langle Q\rangle`$ fixes $`(n_L,n_R)=(1-q,1+q)`$.

Take the fixed one-body operator $K$ to include kinetic energy and the H₂ nuclear attraction. Its off-diagonal element supplies hopping. The constrained functional in this model minimizes $`K+\lambda W`$ at fixed $q$. Its one-body cost replaces the continuum kinetic cost. A site operator projected back onto real space need not be multiplicative. We therefore denote the model correlation by $`E_c^{\rm site}`$.

The alpha–beta product basis in T03 has order LL, LR, RL, RR. In that order $Q$ has diagonal $(-1,0,0,1)$. Positive bias favours the left centre. We omit the common nuclear constant from every energy.

```python
from pyscf import ao2mo, fci
m = gto.M(atom="H 0 0 -1.3; H 0 0 1.3",unit="Bohr",basis="sto-3g",verbose=0)
s,U = np.linalg.eigh(m.intor("int1e_ovlp"))
X = (U/np.sqrt(s))@U.T
h = X.T@scf.hf.get_hcore(m)@X
g = ao2mo.restore(1,ao2mo.kernel(m,X),2)
K = np.kron(h,np.eye(2))+np.kron(np.eye(2),h)
W = g.transpose(0,2,1,3).reshape(4,4)
one_q = np.diag([-.5,.5])
Q = np.kron(one_q,np.eye(2))+np.kron(np.eye(2),one_q)
print("one-electron matrix",h,"interaction",W,sep="\n")
np.testing.assert_allclose(Q,np.diag([-1,0,0,1]))

def ground(lam,bias):
    e,Y = np.linalg.eigh(K+lam*W+bias*Q)
    y = Y[:,0]
    return e[0],y@Q@y,y

for b in (0.,.12):
    e,q,y = ground(1.,b)
    ref,ci = fci.direct_spin1.kernel(h+b*one_q,g,2,(1,1))
    np.testing.assert_allclose(e,ref,atol=2e-12)
    print("bias, E, site occupations",b,e,[1-q,1+q])
```

```text
one-electron matrix
[[-0.8035451 -0.1472558]
 [-0.1472558 -0.8035451]]
interaction
[[ 0.7995225 -0.0076966 -0.0076966  0.0052478]
 [-0.0076966  0.3566552  0.0052478 -0.0076966]
 [-0.0076966  0.0052478  0.3566552 -0.0076966]
 [ 0.0052478 -0.0076966 -0.0076966  0.7995225]]
bias, E, site occupations 0.0 -1.404639306354224 [np.float64(0.9999999999999998), np.float64(1.0000000000000002)]
bias, E, site occupations 0.12 -1.4098169105970944 [np.float64(1.087698901997598), np.float64(0.9123010980024019)]
```

## 4 · Invert the density response with a scalar search

Choose the target from the fully interacting state with a bias of 0.12 hartree. This deliberately polarizes H₂. A symmetric ground state at zero bias would have one electron on each site for every coupling. A successful inversion there would hardly test the code.

For a trial bias $b$, the lowest eigenvalue $`e_\lambda(b)`$ gives the bound $`e_\lambda(b)-bq_{\rm target}`$. Its derivative with respect to bias is $`q(b)-q_{\rm target}`$. Since a ground energy is concave in the bias, $q(b)$ decreases as bias increases. If the calculated $q$ is too large, move the lower bracket up. Stop on the **density residual**. A narrow bracket alone cannot diagnose a jump across an unreachable target.

```python
def constrained_ground(H, Q, target, bracket=(-10.,10.), tol=1e-12):
    """Invert a decreasing ground-state expectation of Q by bisection."""
    def at(bias):
        e,U = np.linalg.eigh(H+bias*Q)
        y = U[:,0]
        return np.vdot(y,Q@y).real,y,e[0]-bias*target
    lo,hi = bracket
    if not lo < hi or not at(lo)[0] >= target >= at(hi)[0]:
        raise ValueError("Bracket the desired expectation")
    for _ in range(100):
        mid = (lo+hi)/2
        value,y,dual = at(mid)
        if abs(value-target) <= tol:
            return mid,y,dual
        if value > target:
            lo = mid
        else:
            hi = mid
    raise RuntimeError("Unresolved target. Check for a ground-state crossing")

external = .12
_,target,_ = ground(1.,external)
def constrained(lam,target):
    b,y,F = constrained_ground(K+lam*W,Q,target)
    np.testing.assert_allclose(y@Q@y,target,atol=2e-12,rtol=0)
    np.testing.assert_allclose(F,y@(K+lam*W)@y,atol=2e-11,rtol=0)
    return b,F,y@W@y,y@K@y,y

for l in (0.,.25,.5,.75,1.):
    b,F,w,t,y = constrained(l,target)
    print(f"λ {l:.2f}  bias {b:.7f}  q {y@Q@y:.7f}  unconstrained {ground(l,external)[1]:.7f}")
np.testing.assert_allclose(constrained(1.,target)[0],external,atol=1e-10)
```

```text
λ 0.00  bias 0.0259283  q -0.0876989  unconstrained -0.3773340
λ 0.25  bias 0.0382627  q -0.0876989  unconstrained -0.2710812
λ 0.50  bias 0.0568956  q -0.0876989  unconstrained -0.1872383
λ 0.75  bias 0.0836683  q -0.0876989  unconstrained -0.1276588
λ 1.00  bias 0.1200000  q -0.0876989  unconstrained -0.0876989
```

## 5 · Integrate the area and verify the endpoint identity

Let $`w_\lambda=y_\lambda^TWy_\lambda`$. Compute the area of $`w_\lambda-w_0`$ using Gauss–Legendre nodes. Mapping $`x\in[-1,1]`$ to $`\lambda=(1+x)/2`$ divides the weights by two. The independent reference comes from two endpoint solutions,

```math
E_c^{\rm site}=F_1(q)-F_0(q)-w_0,\quad
U_c^{\rm site}=w_1-w_0,\quad
K_c^{\rm site}=\langle K\rangle_1-\langle K\rangle_0 .
```

For a derivative check only, take a central difference of the **bias-subtracted** minimum at half coupling. Inverting the bias at both displaced nodes is essential.

```python
_,F0,w0,k0,y0 = constrained(0.,target)
_,F1,w1,k1,y1 = constrained(1.,target)
exact = F1-F0-w0
print("Ec, Uc and one-body cost",exact,w1-w0,k1-k0)
np.testing.assert_allclose(exact,w1-w0+k1-k0,atol=2e-11)
assert w1-w0 <= exact <= 0.
eps = 1e-4
fd = (constrained(.5+eps,target)[1]-constrained(.5-eps,target)[1])/(2*eps)
np.testing.assert_allclose(fd,constrained(.5,target)[2],atol=1e-7,rtol=0)
def integrate(order):
    nodes,weights = np.polynomial.legendre.leggauss(order)
    vals = [constrained((x+1)/2,target)[2]-w0 for x in nodes]
    return weights@vals/2

for order in (2,4,8,16,32):
    area = integrate(order)
    print(f"{order:2d} nodes  area {area:.10f}   error {area-exact:+.3e}")
np.testing.assert_allclose(area,exact,atol=2e-10,rtol=0)
```

```text
Ec, Uc and one-body cost -0.06849126589023402 -0.11998200491809985 0.051490739027814536
 2 nodes  area -0.0683848800   error +1.064e-04
 4 nodes  area -0.0684912808   error -1.493e-08
 8 nodes  area -0.0684912659   error +6.384e-15
16 nodes  area -0.0684912659   error -3.914e-15
32 nodes  area -0.0684912659   error +1.237e-14
```

### Diagnose an endpoint approximation

With a final bias of 0.12 hartree the noninteracting starting bias has to fall to about 0.02593 hartree to maintain $q=-0.08770$. Leaving the field unchanged would instead give $`q\approx-0.37733`$. The two paths would already start from very different densities.

Using only the final interaction change would give about $-0.11998$ hartree. The area is $-0.06849$ hartree. Adding the independently computed one-body cost of $+0.05149$ hartree reconciles them. A straight line between the endpoint integrands would give about $-0.05999$ hartree. The roughly 0.00850 hartree discrepancy is the area missed by that linear interpolation.

## 6 · Check what the constraint leaves free

Trace out the other electron to recover the spatial one-particle matrix $D=CC^T+C^TC$ with $C$ the reshaped eigenvector. The site constraint fixes its diagonal. In the orbital basis $L,R$ the real-space density also contains $`2D_{LR}\phi_L\phi_R`$. Since the orbitals overlap pointwise even though their integral overlap vanishes, changing $`D_{LR}`$ changes the bond density.

```python
def one_body(y):
    C = y.reshape(2,2)
    return C@C.T+C.T@C

phi = (m.eval_gto("GTOval_sph",np.zeros((1,3)))@X)[0]
for y in (y0,y1):
    D = one_body(y)
    print("sites",D.diagonal(),"coherence",D[0,1],"midpoint density",phi@D@phi)
    np.testing.assert_allclose(D.diagonal(),[1-target,1+target],atol=3e-12,rtol=0)
assert abs(phi@(one_body(y1)-one_body(y0))@phi) > 1e-5
```

```text
sites [1.0876989 0.9123011] coherence 0.9961470285999098 midpoint density 0.07527955960436081
sites [1.0876989 0.9123011] coherence 0.821312753800242 midpoint density 0.06868613385861394
```

This is a useful countercheck against claiming a continuum inversion. In the two-orbital singlet of T04, fixing the full even density fixes both occupations in the parity basis. The kinetic contribution is then fixed and any positive coupling chooses the same minimizing phase. For a nontrivial continuum path one needs a richer representation and a converged local inversion.

## 7 · Explore a family of constraints

Change the physical bias or select a coupling. The first panel shows the fixed-density integrand relative to exchange. The second compares constrained and freely relaxing populations. The third displays the field needed to keep the density on target. Only the marker moves when you change the coupling at a fixed target.

```python
lams = np.linspace(0,1,51)
def scan(ext):
    q = ground(1.,ext)[1]
    rows = [constrained(l,q) for l in lams]
    b,F,w,k = np.array([r[:4] for r in rows]).T
    assert np.max(np.diff(w)) < 1e-9
    return b,w-w[0],np.array([r[4]@Q@r[4] for r in rows]),np.array([ground(l,ext)[1] for l in lams])

paths = {b:scan(b) for b in (0.,.06,.12,.24)}
def connection_view(bias,index):
    b,u,q,free = paths[bias]
    fig,axes = plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    axes[0].fill_between(lams,u,0,color=blue,alpha=.14)
    axes[1].plot(lams,free,"--",color=gold,label="Fixed potential")
    axes[2].axhline(bias,color=gold,ls="--")
    for ax,y,title,label in zip(axes,[u,q,b],["Correlation area","Site constraint","Restoring potential"],
                               ["wλ − w₀ / Eh","(Nᵣ − Nₗ) / 2","Bias / Eh"]):
        ax.plot(lams,y,color=blue,label="Fixed populations")
        ax.scatter(lams[index],y[index],color=red,zorder=4)
        ax.set(title=title,xlabel="Coupling λ",ylabel=label)
    axes[1].legend(fontsize=8)
    plt.show()

connection_view(.12,25)
```

![Fixed site occupations, interaction integrand and density-restoring bias along the adiabatic connection](figures/T07-adiabatic-connection-1.png)

```python
display(widgets.interactive(connection_view,
    bias=widgets.SelectionSlider(options=list(paths),value=.12,description="Bias / Eh"),
    index=widgets.IntSlider(min=0,max=50,value=25,description="50λ",continuous_update=False)))
```

## 8 · Two interpretation checks

**Does the noninteracting endpoint have zero repulsion expectation?** Its Hamiltonian contains zero times $W$, but the slope of the constrained energy at zero evaluates the unscaled operator in the starting state. That expectation includes the mean-field interaction and is usually positive.

**Why can the integrand bend if both populations stay fixed?** The site charge does not fix the probability of double occupation or intersite coherence. As coupling grows the state can lower its repulsion by changing these quantities. Lower interaction energy comes with a positive one-body cost. The area accounts for both effects.

**Reading and source tour.** See [Harris and Jones](https://doi.org/10.1088/0305-4608/4/8/013) for a coupling-strength construction and [Carrascal et al.](https://doi.org/10.1088/0953-8984/27/39/393001) for lattice density functionals. The Hubbard dimer in the latter work has a simpler interaction than our full projected Coulomb tensor. Compare the explicit matrix with [PySCF's FCI contraction](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html).

[← T06](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T06-exchange-correlation-hole.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T08 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T08-density-scaling.md)
