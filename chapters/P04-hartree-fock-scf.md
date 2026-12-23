# P04 · Hartree–Fock from a variational principle to a working SCF solver

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P04-hartree-fock-scf.ipynb) · [Inside DFT](https://github.com/Dilawars9/inside-dft) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P04-hartree-fock-scf.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/P04-hartree-fock-scf.ipynb)

**Can a converged calculation still be unstable?** Implement restricted and unrestricted Hartree–Fock with a single solver. Compare ordinary iteration, damping and Pulay DIIS on water and ammonia. Examine triplet oxygen, then deliberately converge a restricted solution of stretched H₂ and lower its energy with an orbital rotation.

P03 supplies the meaning of the integrals. We ask PySCF only for integral arrays during the independent iterations. Reference energies, matrices and stability checks come later.

**Run independently.** Use a fresh CPU runtime and **Runtime → Run all** in Colab, or follow the [local setup](https://github.com/Dilawars9/inside-dft#run-locally). The first cell installs the reference PySCF version in Colab if needed. Coordinates marked Å are input in ångström. Calculations use atomic units, with energies in hartree (Eh) and lengths in bohr unless indicated.

```python
import os, sys
from importlib.metadata import PackageNotFoundError, version

# Limit thread overhead on the small matrices in these examples.
os.environ.setdefault("OMP_NUM_THREADS", "1")
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    import subprocess
    try:
        installed = version("pyscf")
    except PackageNotFoundError:
        installed = None
    if installed != "2.15.0":
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pyscf==2.15.0"])
```

```python
import numpy as np
import pyscf
from pyscf import gto, scf
from scipy.linalg import eigh
from matplotlib.figure import Figure
from IPython.display import Image, display
from io import BytesIO

np.set_printoptions(precision=7, suppress=True)
def check(actual, expected, tol=1e-9):
    np.testing.assert_allclose(actual, expected, atol=tol, rtol=0)

def show(fig):
    buf = BytesIO()
    fig.savefig(buf, format="png", dpi=125, bbox_inches="tight")
    display(Image(data=buf.getvalue()))

print("PySCF", pyscf.__version__, "  NumPy", np.__version__)
```

```text
PySCF 2.15.0   NumPy 2.0.2
```

## 1 · The energy determines the operator

For real spin orbitals with spatial parts expanded in AOs, let $`D_s=C_{s,o} C_{s,o}^T`$ for $`s=\alpha,\beta`$ and $`D=D_\alpha+D_\beta`$. Each occupied spin orbital has occupation one. The expectation of the Hamiltonian in a determinant is

```math
E=\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}(D J[D])
-\tfrac12\sum_s\mathrm{Tr}(D_s K[D_s])+E_{\rm nuc}.
```

Coulomb couples the total density. Exchange requires matching spin. In chemists' index order $`J_{\mu\nu}=\sum_{kl}(\mu\nu|kl)D_{kl}`$ and $`K_{\mu\nu}=\sum_{kl}(\mu k|\nu l)D_{kl}`$. Both maps are linear. Permutation symmetry gives $`\mathrm{Tr}(A J[B])=\mathrm{Tr}(B J[A])`$ and the same identity for $K$. Thus the two terms in the product rule for each quadratic contribution are equal.

```math
\delta E=\sum_s\mathrm{Tr}(F_s\,\delta D_s),\qquad
F_s=h+J[D]-K[D_s].
```

If alpha and beta share the same occupied orbitals, $`D_s=D/2`$ and $F=h+J[D]-K[D]/2$. The half follows from storing both spins in $D$. We will store two blocks even for a closed shell.

```python
water = 'O 0 0 0; H 0 -.757 .587; H 0 .757 .587'
ammonia = 'N 0 0 .116; H 0 .939 -.271; H .8132 -.4695 -.271; H -.8132 -.4695 -.271'
def molecule(atom,spin=0,basis='cc-pvdz'):
    return gto.M(atom=atom,basis=basis,unit='Angstrom',spin=spin,verbose=0)

class Integrals:
    def __init__(self,m):
        self.m = m
        self.S = m.intor('int1e_ovlp')
        self.h = m.intor('int1e_kin')+m.intor('int1e_nuc')
        self.g = m.intor('int2e',aosym='s1')
        self.nuc = m.energy_nuc()
        s,U = eigh(self.S)
        if s.min() < 1e-9:
            raise ValueError('Reduce the basis as in P01 before using this solver')
        self.X = (U/np.sqrt(s)).dot(U.T)

    def evaluate(self,blocks):
        D = blocks.sum(axis=0)
        J = np.einsum('mnkl,kl->mn',self.g,D)
        K = np.einsum('mknl,skl->smn',self.g,blocks)
        F = self.h + J - K
        E = self.nuc + .5*np.einsum('sij,sji',blocks,self.h+F)
        return E,F

w = Integrals(molecule(water))
print('Water electrons by spin', w.m.nelec, '  AO dimension', w.m.nao)
```

```text
Water electrons by spin (5, 5)   AO dimension 24
```

## 2 · Stationarity under orbital rotations

Impose $`C_{s,o}^T S C_{s,o}=I`$ with a matrix of multipliers. The variation of the density is $`\delta C_o C_o^T+C_o\delta C_o^T`$. Substituting into the energy gives the coefficient gradient $`2F_s C_{s,o}`$ before constraints. Subtract the constraint gradient $`2S C_{s,o}\Lambda_s`$ and set the result to zero. A rotation inside the occupied subspace diagonalizes $`\Lambda_s`$ without changing its projector.

```math
F_s C_{s,o}=S C_{s,o}\varepsilon_{s,o},\qquad C_{s,v}^T F_s C_{s,o}=0 .
```

Only occupied–virtual rotations change the determinant to first order. The second equation is the orbital stationarity condition behind Brillouin's theorem. Multiplying by $`C_{s,o}^T S`$ and subtracting the transpose gives the AO residual $`F_sD_sS-SD_sF_s`$. Measure it after transformation by $X=S^{-1/2}$ to reduce its dependence on the AO metric.

```python
def fill(data,F):
    blocks = []
    for matrix,count in zip(F,data.m.nelec):
        eps,C = eigh(matrix,data.S)
        co = C[:,:count]
        blocks.append(co.dot(co.T))
    return np.stack(blocks)

def core_guess(data):
    return fill(data,[data.h,data.h])

def residual(data,D,F):
    S,X = data.S,data.X
    return np.stack([X.T.dot(f.dot(d).dot(S)-S.dot(d).dot(f)).dot(X)
                     for d,f in zip(D,F)])

start = core_guess(w)
e0,F0 = w.evaluate(start)
print('Core guess energy (Eh)',e0)
print('Initial residual',np.linalg.norm(residual(w,start,F0)))
check(np.einsum('sij,ji->s',start,w.S),w.m.nelec)
for d in start:
    check(d.dot(w.S).dot(d),d)
check(F0[0],F0[1])
```

```text
Core guess energy (Eh) -68.87389000686495
Initial residual 4.391626826134218
```

**Test the derivative before iterating.** Select the largest occupied–virtual element of the initial alpha Fock matrix in the core eigenbasis. Replace one occupied orbital by $`c_i\cos\theta+c_a\sin\theta`$. Differentiating the projector gives $`c_i c_a^T+c_a c_i^T`$ at zero, so the slope is $`2F_{ai}`$ for one spin. Moving both spins identically would double it.

```python
_,C0 = eigh(w.h,w.S)
p = w.m.nelec[0]
vo = C0[:,p:].T.dot(F0[0]).dot(C0[:,:p])
a,i = np.unravel_index(abs(vo).argmax(),vo.shape)
def trial(theta):
    ca = C0[:,:p].copy()
    ca[:,i] = np.cos(theta)*C0[:,i]+np.sin(theta)*C0[:,a+p]
    return w.evaluate(np.stack([ca.dot(ca.T),start[1]]))[0]
h = 1e-5
slope = (trial(h)-trial(-h))/(2*h)
print('Rotation i,a',i,a+p,'  numerical and analytical slopes',slope,2*vo[a,i])
check(slope,2*vo[a,i],2e-7)
```

```text
Rotation i,a 1 6   numerical and analytical slopes -1.8613363103270328 -1.8613363128017617
```

## 3 · Why simple iteration can oscillate

Diagonalize $`F[D_k]`$, fill the lowest states and call the resulting density $`G(D_k)`$. If an eigenvalue of the linearized map is negative, the corresponding error changes sign. When its magnitude exceeds one, that mode grows.

Density damping sets $`D_{k+1}=(1-\lambda)G(D_k)+\lambda D_k`$. An eigenvalue $q$ becomes $`(1-\lambda)q+\lambda`$. For $q=-1.5$ and $`\lambda=0.5`$ the new factor is $-0.25$. Positive slow modes can become even slower. Mixed densities preserve electron number but need not be idempotent before convergence.

### Direct inversion in the iterative subspace

Pulay DIIS approximates the residual of a linear combination of recent Fock matrices by the same linear combination of their residuals. With one flattened residual $`r_i`$ containing both spin blocks, minimize $`\|\sum_i c_i r_i\|^2`$ subject to $`\sum_i c_i=1`$. The constraint prevents the trivial zero vector. Differentiating the quadratic form gives

```math
\begin{pmatrix}B&-\mathbf1\\-\mathbf1^T&0\end{pmatrix}
\begin{pmatrix}c\\\lambda\end{pmatrix}
=\begin{pmatrix}0\\-1\end{pmatrix},\qquad B_{ij}=r_i^T r_j .
```

Scale $B$ before solving to avoid mixing tiny squared residuals with unscaled constraints. Truncate small singular directions with least squares and limit the history. The extrapolated Fock matrix selects the next orbitals. Rebuild the physical Fock matrix from the resulting density before evaluating energy or convergence.

```python
class Pulay:
    def __init__(self,size=7):
        self.size = size
        self.history = []

    def extrapolate(self,F,r):
        self.history.append((F.copy(),r.ravel()))
        self.history = self.history[-self.size:]
        k = len(self.history)
        if k==1:
            return F
        fields,errors = map(np.stack,zip(*self.history))
        gram = errors.dot(errors.T)
        M = np.zeros((k+1,k+1))
        M[:k,:k] = gram/max(np.max(abs(gram)),1e-30)
        M[k,:k] = M[:k,k] = -1
        rhs = np.zeros(k+1)
        rhs[-1] = -1
        c = np.linalg.lstsq(M,rhs,rcond=1e-13)[0][:-1]
        check(c.sum(),1,1e-7)
        return np.einsum('i,isjk->sjk',c,fields)
```

## 4 · Write the iteration and decide when to stop

Check energy change, the commutator norm and the distance to the undamped projector. A stationary excited determinant can have zero commutator without an Aufbau occupation, so this last diagnostic is specific to the lowest-orbital occupation rule used here. Other methods may intentionally follow different occupations. Put a hard cap on iterations and record failed attempts.

```python
def iterate(data,method='diis',initial=None,limit=100):
    assert method in ('plain','damped','diis')
    D = core_guess(data) if initial is None else initial.copy()
    mixer,log,previous = Pulay(),[],np.inf
    for cycle in range(limit):
        E,F = data.evaluate(D)
        r = residual(data,D,F)
        raw = fill(data,F)
        norm = np.linalg.norm(r)
        delta = np.linalg.norm(raw-D)
        log.append((E,norm,delta))
        if abs(E-previous)<1e-10 and norm<1e-7 and delta<1e-7:
            return E,D,np.array(log),True
        if cycle+1 == limit:
            break
        if method=='diis':
            D = fill(data,mixer.extrapolate(F,r))
        elif method=='damped':
            D = .6*raw+.4*D
        else:
            D = raw
        previous = E
    return E,D,np.array(log),False

histories = {}
for label,data in [('Water',w),('Ammonia',Integrals(molecule(ammonia)))]:
    ref = scf.RHF(data.m).run(conv_tol=1e-12)
    assert ref.converged
    histories[label] = {}
    for method in ['plain','damped','diis']:
        E,D,log,ok = iterate(data,method)
        histories[label][method] = log
        print(f'{label:8s} {method:7s}  steps {len(log):3d}   converged {ok!s:5s}'
              f'   E {E:.11f}   residual {log[-1,1]:.2e}')
        if method=='diis':
            assert ok
        if ok:
            check(E,ref.e_tot,1e-8)
            check(D.sum(axis=0),ref.make_rdm1(),2e-6)
            check(data.evaluate(D)[1][0],ref.get_fock(dm=D.sum(axis=0)),1e-8)
```

```text
Water    plain    steps  37   converged True    E -76.02676567312   residual 7.07e-08
Water    damped   steps  35   converged True    E -76.02676567312   residual 9.35e-08
```

```text
Water    diis     steps  13   converged True    E -76.02676567312   residual 1.87e-08
```

```text
Ammonia  plain    steps  32   converged True    E -56.19553431909   residual 6.27e-08
Ammonia  damped   steps  31   converged True    E -56.19553431908   residual 9.74e-08
Ammonia  diis     steps  12   converged True    E -56.19553431909   residual 8.35e-08
```

Read the residual on a logarithmic scale. DIIS minimizes a model of the residual and may raise the actual energy in one iteration. Step counts depend on thresholds, the starting density and the history size. The same cap and starting guess are used for each method.

```python
fig = Figure(figsize=(10,3.4),layout='constrained')
for ax,(name,results) in zip(fig.subplots(1,2),histories.items()):
    for color,(method,log) in zip(['#ab5326','#705497','#00736e'],results.items()):
        ax.semilogy(np.arange(len(log))+1,log[:,1],'.-',ms=4,color=color,label=method)
    ax.set(xlabel='Physical Fock builds',ylabel='Residual norm',title=name+' / cc-pVDZ')
    ax.legend(frameon=False)
show(fig)
```

![Convergence of plain iteration, damped iteration and DIIS for water and ammonia](figures/P04-hartree-fock-scf-1.png)

## 5 · Triplet oxygen and the meaning of spin

Neutral O₂ has 16 electrons. For $`M_S=1`$ the occupations are nine alpha and seven beta. PySCF uses `spin = N_alpha - N_beta`. Start the manual UHF iteration from a superposition of atomic densities to avoid imposing a poor core orbital ordering. At convergence, for $`N_\alpha\ge N_\beta`$,

```math
\langle S^2\rangle = M_S(M_S+1)+N_\beta-
\sum_{ij}|\langle\psi_{i\alpha}|\psi_{j\beta}\rangle|^2 .
```

The last sum measures occupied subspace overlap. Its AO expression is $`\mathrm{Tr}(D_\alpha S D_\beta S)`$. All beta orbitals belonging to the occupied alpha span would give exactly the nominal high-spin value two.

```python
o = Integrals(molecule('O 0 0 -.60375; O 0 0 .60375',spin=2,basis='6-31g'))
uhf = scf.UHF(o.m)
seed = uhf.get_init_guess(key='atom')
E,D,log,ok = iterate(o,initial=seed)
assert ok
uhf.conv_tol = 1e-11
uhf.kernel(dm0=seed)
assert uhf.converged
check(E,uhf.e_tot,1e-8)
def spin_square(data,d):
    na,nb = data.m.nelec
    ms = (na-nb)/2
    return ms*(ms+1)+nb-np.trace(np.linalg.multi_dot([d[0],data.S,d[1],data.S]))
s2 = spin_square(o,D)
check(s2,uhf.spin_square()[0],2e-6)
ro = scf.ROHF(o.m).run(conv_tol=1e-11)
assert ro.converged
print('Spin counts',np.einsum('sij,ji->s',D,o.S))
print('UHF',E,'   <S²>',s2,'   ROHF',ro.e_tot)
print('UHF energy minus ROHF (mEh)',1000*(E-ro.e_tot))
```

```text
Spin counts [9. 7.]
UHF -149.5455745334299    <S²> 2.03344387811482    ROHF -149.5279966339463
UHF energy minus ROHF (mEh) -17.577899483626425
```

ROHF constrains the paired electrons to a common spatial orbital set while retaining singly occupied orbitals. A lower UHF energy can reflect spin polarization and loss of total spin purity. Do not interpret the UHF–ROHF difference as a singlet–triplet gap. Both calculations target the same spin projection.

## 6 · Deliberately converge an unstable solution

For H₂ take restricted bonding and antibonding orbitals $g,u$. Apply equal and opposite rotations $`\phi_\alpha=g\cos\theta+u\sin\theta`$ and $`\phi_\beta=g\cos\theta-u\sin\theta`$. At zero angle the density is restricted. Reversing the angle swaps spins, so the energy is even. The first derivative vanishes by symmetry. A negative second derivative exhibits a downhill direction **outside** the restricted manifold.

Evaluate a central curvature at two bond lengths, then release the restriction by starting our own solver at a finite angle. The explicit direction is a sufficient test for an instability when the curvature is negative. A positive value along one direction cannot prove full stability.

```python
def instability(R):
    data = Integrals(molecule(f'H 0 0 0; H 0 0 {R}',basis='6-31g'))
    rh = scf.RHF(data.m).run(conv_tol=1e-12)
    assert rh.converged
    g,u = rh.mo_coeff[:,:2].T
    def rotate(t):
        v = np.array([g*np.cos(t)+sign*u*np.sin(t) for sign in [1,-1]])
        return np.einsum('si,sj->sij',v,v)
    def energy(t):
        return data.evaluate(rotate(t))[0]
    step = 1e-3
    curvature = (energy(step)-2*energy(0)+energy(-step))/step**2
    check(energy(0),rh.e_tot)
    E,ds,hist,ok = iterate(data,initial=rotate(.6))
    assert ok
    print(f'R {R:.2f} Å   curvature {curvature:+.6f} Eh/rad²   ΔE {E-rh.e_tot:+.8f} Eh'
          f'   <S²> {spin_square(data,ds):.6f}')
    return curvature,E-rh.e_tot

short = instability(.74)
long = instability(2.5)
assert short[0]>0 and long[0]<0 and long[1]<-1e-3
```

```text
R 0.74 Å   curvature +1.282326 Eh/rad²   ΔE -0.00000000 Eh   <S²> 0.000000
R 2.50 Å   curvature -1.222206 Eh/rad²   ΔE -0.14051193 Eh   <S²> 0.978623
```

**Worked diagnosis.** If you give both channels identical starting orbitals in a closed shell, the two Fock matrices remain identical in exact arithmetic. Even perfect convergence can then conceal the lower unrestricted state. A finite spin-breaking seed explores another direction. At long distance the resulting determinant mixes spin states. Compare its energy and spin with the FCI analysis in P02.

**Try a controlled failure.** Set `limit=3` for water and inspect the final row of the history. The function returns a failure flag even if one energy difference happens to be small. Then change the damping fraction. Assess both iteration count and the residual before choosing a method.

## 7 · Worked investigation — compare with the orbital Hessian

An internal stability test allows rotations within the restricted ansatz. An external test also probes relaxation of restrictions, including spin symmetry. The two tests answer different questions. Use fresh RHF objects so cached results from one geometry cannot enter the next.

Our two-orbital curvature probes only one line through orbital space. A stability solver searches for low eigenvalues of the orbital Hessian. Compare the signs and stability flags. The numerical eigenvalues need not equal our curvature because the directions and normalizations differ.

```python
for R in (.74,2.5):
    m = molecule(f'H 0 0 0; H 0 0 {R}', basis='6-31g')
    restricted = scf.RHF(m).run(conv_tol=1e-12)
    assert restricted.converged
    _,_,internal,external = restricted.stability(internal=True,external=True,return_status=True)
    print(f'{R:.2f} Å    internally stable {internal}    externally stable {external}')
    if R==2.5:
        assert not external
```

```text
0.74 Å    internally stable True    externally stable True
2.50 Å    internally stable True    externally stable False
```

The long-bond result explains why tightening a convergence threshold cannot remove an instability. The gradient can vanish at a saddle. An allowed downhill displacement changes the state one is optimizing, whereas more iterations in the same restricted space keep that state inaccessible.

## References and implementation

- [Roothaan, 1951](https://doi.org/10.1103/RevModPhys.23.69) develops the matrix formulation. [Pople and Nesbet, 1954](https://doi.org/10.1063/1.1740120) describe unrestricted orbitals.
- [Pulay, 1982](https://doi.org/10.1002/jcc.540030413) describes SCF acceleration. Compare [PySCF's DIIS errors](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/diis.py#L68) with the [SCF driver](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py#L50).
- [Seeger and Pople, 1977](https://doi.org/10.1063/1.434318) discuss constraints and stability. See [the SCF guide](https://pyscf.org/user/scf.html), [UHF spin](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/uhf.py#L441) and [restricted stability](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py#L2587).

[Continue to P05 · Foundations of DFT](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P05-foundations-of-dft.md) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path)

[Reading guide](../REFERENCES.md) · [BibTeX](../REFERENCES.bib)
