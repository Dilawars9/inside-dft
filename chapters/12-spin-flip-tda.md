# 12 · Collinear spin-flip TDA from molecular integrals

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/12-spin-flip-tda.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/12-spin-flip-tda.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/12-spin-flip-tda.ipynb)

**Can we predict the native SF roots without using the native response solver?** Recover the two spin Fock matrices, transform the integrals in PySCF, derive a matrix-free contraction, write a block Davidson solver and evaluate spin from fermion operations. Compare with two independent OpenQP calculations.

**Run independently** with a fresh CPU kernel and **Run all**. In Colab the first cell installs the pinned chemistry packages if needed. See the [local setup](https://github.com/Dilawars9/inside-dft#run-locally) for Jupyter. Molecular input distances are in Å. Integrals, derivatives and energies use atomic units unless labelled. We use real orbitals at fixed nuclear coordinates.

```python
import os, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault('OMP_NUM_THREADS','1')
requirements = {'pyscf': '2.15.0', 'openqp': '1.2.1'}
if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ:
    def missing(name, wanted):
        try:
            return version(name)!=wanted
        except PackageNotFoundError:
            return True
    pins = [k+'=='+v for k,v in requirements.items() if missing(k,v)]
    if pins:
        subprocess.check_call([sys.executable,'-m','pip','install','-q',*pins])
print({k:version(k) for k in requirements})
import inspect
import numpy as np
import matplotlib.pyplot as plt
from IPython.display import Image, display
from io import BytesIO
def show(fig):
    buf = BytesIO()
    fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
    plt.close(fig)
    display(Image(data=buf.getvalue()))
from pyscf import gto, dft, lib
from pyscf.dft import libxc as xc, numint as ni
from numpy.testing import assert_allclose as check
np.set_printoptions(precision=7, suppress=True)
print('PySCF', version('pyscf'), 'Libxc', xc.__version__)
```

```text
{'pyscf': '2.15.0', 'openqp': '1.2.1'}
```

```text
PySCF 2.15.0 Libxc 7.1.2
```

## 1 · The excitation that lowers spin

Starting from $`|\Phi_{+1}\rangle`$, use $`|ia\rangle=a^\dagger_{a\beta}a_{i\alpha}|\Phi_{+1}\rangle`$. Both labels may denote the same spatial orbital. The particle can land in either singly occupied orbital or a true virtual. The hole can originate in the closed shell. Every state in this expansion has $`M_S=0`$, which alone says nothing about total spin.

For a triplet reference with $`n_c`$ pairs and $`n_v`$ virtuals the dimension is $`(n_c+2)(n_v+2)`$. A closed-shell configuration can appear as one flip, even when another important closed-shell configuration differs from it by two substitutions.

## 2 · Establish the energy zero and interface

OpenQP calls the response driver `tdhf` even for a KS reference. Read `functional`, `scf.type` and `tdhf.type` together. The worker runs in a fresh directory for each molecule. It exports arrays before OpenQP releases its native storage. This chapter uses the [1.2.1 source distribution](https://pypi.org/project/openqp/1.2.1/#files). Distances in the deck are Å.

```python
import tempfile
from pathlib import Path
water = 'O 0 0 -0.041061554;H -0.533194329 0.533194329 -0.614469223;H 0.533194329 -0.533194329 -0.614469223'
def deck(atom=water, method='mrsf', basis='6-31g*', functional='bhhlyp',
         mult=1, roots=3, task='energy', td='', extra='', guess='', scfopt=''):
    xyz = atom.replace(';', '\n ')
    spin = '' if method == 'sf' else f'multiplicity={mult}'
    return f"""[input]
system=
 {xyz}
basis={basis}
functional={functional}
runtype={task}
method=tdhf
ispher=false
[guess]
type=huckel
{guess}
[scf]
type=rohf
multiplicity=3
maxit=200
{scfopt}
[tdhf]
type={method}
nstate={roots}
{spin}
{td}
{extra}
"""

# Separate processes isolate the two libraries and all scratch files.
worker = """
import numpy as np
from pathlib import Path
from oqp.pyoqp import Runner
r = Runner(project='job', input_file='job.inp', log=str(Path('job.log').resolve()), silent=1, usempi=False)
r.run()
res = r.results()
out = {k: np.asarray(res[k]) for k in ('energy','grad','soc','nac','dcm') if res[k] is not None and np.asarray(res[k]).dtype.kind in 'fci'}
for k in ('td_energies','td_bvec_mo','VEC_MO_A','FOCK_A','FOCK_B','E_MO_A'):
    try:
        out[k] = np.array(r.mol.data['OQP::'+k])
    except (KeyError, ValueError, TypeError, AttributeError):
        pass
np.savez('results.npz', **out)
"""
def run(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path/'job.inp').write_text(text)
        proc = subprocess.run([sys.executable,'-c',worker], cwd=folder,
                              env=dict(os.environ, OMP_NUM_THREADS='1',
                                       PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']),
                              capture_output=True, text=True, timeout=145)
        log = (path/'job.log').read_text() if (path/'job.log').exists() else ''
        if proc.returncode or not (path/'results.npz').exists():
            raise RuntimeError(log[-750:] + proc.stdout[-500:] + proc.stderr[-750:])
        with np.load(path/'results.npz') as z:
            return dict(z, log=log)
```

## 3 · From packed AO data to an ordered flip basis

Use LiH to check the HF limit, where the xc kernel cannot obscure an index error. Then switch on BHHLYP for water. The PySCF and OpenQP AO labels and normalizations must match. We deliberately use Cartesian bases with only s and p shells for cross-program integral reconstruction. Additional shells require explicit ordering and normalization checks.

OpenQP enumerates $`k=i+N_\alpha(a-N_\beta)`$ with zero-based indices. In this release the raw buffer stores a whole root at a time. Verify the metric and state orthonormality instead of trusting the Python shape.

```python
from pyscf import ao2mo
def ingredients(d, atom, basis):
    mol = gto.M(atom=atom, basis=basis, spin=2, cart=True, verbose=0)
    raw = d['VEC_MO_A'].T
    # BSE on O has s,sp,sp. PySCF groups the s functions together.
    idx = np.arange(len(raw))
    if basis=='6-31g' and list(mol.atom_charges())==[8,1,1]:
        idx[:6] = [0,1,5,2,3,4]
    C = raw[idx]
    check(C.T @ mol.intor('int1e_ovlp') @ C, np.eye(len(C)), atol=3e-6)
    fa, fb = (raw.T @ lib.unpack_tril(d['FOCK_'+s]) @ raw for s in 'AB')
    g = ao2mo.kernel(mol, C, compact=False).reshape((len(C),)*4)
    na, nb = mol.nelec
    pairs = [(i,a) for a in range(nb,len(C)) for i in range(na)]
    return fa, fb, g, pairs

def sf_matrix(data, cx):
    fa, fb, g, pairs = data
    return np.array([[(i==j)*fb[a,b] - (a==b)*fa[i,j] - cx*g[i,j,a,b]
                      for j,b in pairs] for i,a in pairs])

def unpack(d):
    omega = d['td_energies'].ravel()
    X = d['td_bvec_mo'].reshape(len(omega),-1).T
    check(X.T@X, np.eye(len(omega)), atol=2e-6)
    check(d['energy'][1:]-d['energy'][0], omega, atol=1e-8)
    return omega,X
atom = 'Li 0 0 0;H 0 0 1.6'
text = deck(atom,'sf','sto-3g','',roots=4,td='conv=1e-11')
print(text)
d = run(text)
data = ingredients(d,atom,'sto-3g')
w,X = unpack(d)
print('Reference, then target totals',d['energy'])
print('First six (hole,particle) labels',data[-1][:6])
```

```text
[input]
system=
 Li 0 0 0
 H 0 0 1.6
basis=sto-3g
functional=
runtype=energy
method=tdhf
ispher=false
[guess]
type=huckel

[scf]
type=rohf
multiplicity=3
maxit=200

[tdhf]
type=sf
nstate=4

conv=1e-11
```

```text
Reference, then target totals [-7.7663888 -7.8508991 -7.7664013 -7.7360376 -7.7057714]
First six (hole,particle) labels [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2)]
```

## 4 · Derive the collinear matrix

The spin trace of $`|\beta\rangle\langle\alpha|`$ vanishes. Its first-order charge density is zero, so the Hartree response vanishes. A strictly collinear semilocal approximation here discards the transverse derivative. The **ground-state** xc potentials remain in both spin Focks. For global exchange fraction $`c_x`$, antisymmetrization leaves a negative exchange contraction. Acting on the excited particle adds $`F^\beta`$ and acting on the missing electron subtracts $`F^\alpha`$.

```math
A_{ia,jb}=\delta_{ij}F^\beta_{ab}-\delta_{ab}F^\alpha_{ij}
-c_x(ij|ab),\qquad AX=\omega X.
```

To see the permutation, write the exchange integral as $`\iint\phi_i(1)\phi_j(1)r_{12}^{-1}\phi_a(2)\phi_b(2)\,d1\,d2`$. Spin is conserved on each coordinate. The usual optical Coulomb term would pair $`i\alpha`$ with $`a\beta`$ at one point and is zero. In canonical UHF the first two terms reduce to an orbital gap. Replacing both with a common ROHF eigenvalue list generally fails.

```python
A = sf_matrix(data,1.)
check(A,A.T,atol=1e-12)
check(np.linalg.eigvalsh(A)[:4],w,atol=2e-6)
print('Maximum native residual',abs(A@X-X*w).max())
fa,fb,g,pairs = data
i,a = pairs[0]
j,b = pairs[-1]
print('One off-diagonal entry',A[0,-1], 'exchange',-g[i,j,a,b])
print('Response eV',27.211386*w,'relative to lowest target',27.211386*(w-w[0]))
```

```text
Maximum native residual 3.888200631602112e-08
One off-diagonal entry -0.0015386603217527718 exchange -0.0015386603217527718
Response eV [-2.2996419 -0.0003398  0.8258986  1.6494821] relative to lowest target [0.        2.2993021 3.1255405 3.949124 ]
```

## 5 · Replace the dense matrix by a product

Reshape $`x_k`$ to $`X_{ia}`$. With $o$ and $p$ denoting the hole and particle slices,

```math
Y=XF^\beta_{pp}-(F^\alpha_{oo})^T X-c_x K,\qquad
K_{ia}=\sum_{jb}(ij|ab)X_{jb}.
```

The same expression in AO space starts with $`T=C_o X C_p^T`$, contracts $`K_{\mu\nu}=\sum_{\lambda\kappa}(\mu\lambda|\nu\kappa)T_{\lambda\kappa}`$ and returns $`C_o^T K C_p`$. The transition matrix is generally asymmetric. Symmetrizing it changes the problem. Here we keep MO integrals for transparency and avoid forming the response matrix inside the solver.

```python
def operator(data,cx):
    fa,fb,g,pairs = data
    na = 1+max(i for i,a in pairs)
    nb = min(a for i,a in pairs)
    def apply(V):
        x = V.reshape(-1,na,V.shape[1]).transpose(1,0,2)
        y = (np.einsum('ibk,ba->iak',x,fb[nb:,nb:])
             -np.einsum('ji,jak->iak',fa[:na,:na],x)
             -cx*np.einsum('ijab,jbk->iak',g[:na,:na,nb:,nb:],x))
        return y.transpose(1,0,2).reshape(V.shape)
    return apply
apply = operator(data,1.)
check(apply(np.eye(len(A))),A,atol=1e-12)
```

## 6 · Davidson from the residual equation

For orthonormal trial columns $V$, solve $`V^TAVy=\theta y`$, lift $x=Vy$ and form $`r=Ax-\theta x`$. Linearizing the eigenproblem gives $`(A-\theta I)t\approx-r`$ in the orthogonal complement. Replace $A$ by its diagonal only in this correction equation. Clip tiny denominators and remove the old space twice. An SVD discards duplicate corrections. The implementation caches products but has no restart or locking.

A small residual certifies proximity to **an** eigenvalue. Poor seeds can miss a lower root in another symmetry sector. Compare against the dense spectrum on this system.

```python
def davidson(apply,diag,k,tol=1e-9):
    V = np.eye(len(diag))[:,np.argsort(diag)[:min(2*k,len(diag))]]
    AV = apply(V)
    history = []
    for step in range(len(diag)):
        e,y = np.linalg.eigh(V.T@AV)
        e,y = e[:k],y[:,:k]
        X = V@y
        R = AV@y-X*e
        errors = np.linalg.norm(R,axis=0)
        history.append((V.shape[1],errors.max()))
        if max(errors)<tol:
            return e,X,np.array(history)
        delta = e[None,:]-diag[:,None]
        delta = np.where(abs(delta)<1e-6,1e-6,delta)
        T = (R/delta)[:,errors>tol]
        for _ in range(2):
            T -= V@(V.T@T)
        U,s,_ = np.linalg.svd(T,full_matrices=False)
        Q = U[:,s>1e-11]
        if not Q.size: raise ArithmeticError('Subspace stagnation')
        V = np.column_stack((V,Q))
        AV = np.column_stack((AV,apply(Q)))
    raise ArithmeticError('Unconverged')
```

## 7 · Exercise the hybrid implementation on water

The shared-orbital triplet is an excited reference. Negative roots are meaningful. Avoid a positive-energy filter designed for optical absorption from a ground state. The lowest target sets the energy zero for spectroscopy.

```python
waterjob = run(deck(water,'sf','6-31g',roots=5,td='conv=1e-10'))
W,Y = unpack(waterjob)
wd = ingredients(waterjob,water,'6-31g')
cx = xc.hybrid_coeff('BHHLYP')
AW = sf_matrix(wd,cx)
e,U,history = davidson(operator(wd,cx),np.diag(AW),5)
print('Trial dimension and worst residual\n',history)
print('native vs reconstructed energies, Eh\n',np.c_[W,e])
check(e,np.linalg.eigvalsh(AW)[:5],atol=1e-8)
check(e,W,atol=4e-6)
print('Native column residual norms',np.linalg.norm(AW@Y-Y*W,axis=0))
assert abs(AW@Y-Y*W).max()<2e-5
```

```text
Trial dimension and worst residual
 [[10.         0.1249925]
 [15.         0.003313 ]
 [20.         0.0001745]
 [25.         0.0000055]
 [30.         0.0000001]
 [34.         0.       ]
 [37.         0.       ]]
native vs reconstructed energies, Eh
 [[-0.2777638 -0.2777637]
 [ 0.0165925  0.0165926]
 [ 0.0593398  0.0593399]
 [ 0.1015722  0.1015722]
 [ 0.1063324  0.1063325]]
Native column residual norms [0.0000001 0.0000009 0.0000008 0.0000034 0.       ]
```

## 8 · Measure spin independently of the root labels

For a shared spatial basis, construct each determinant **with the phase of the excitation operator**. The raising operator applied to the expansion has norm squared $`\langle S^2\rangle`$ at zero projection. A value of one might reflect a singlet–triplet mixture or contributions of higher spin. This expectation alone cannot resolve the probabilities in a four-open-shell space.

```python
from itertools import combinations, product
def sector(n, na, nb):
    return [sum(1<<(2*p) for p in a) + sum(1<<(2*p+1) for p in b)
            for a in combinations(range(n),na) for b in combinations(range(n),nb)]

def act(d, *ops):
    phase = 1
    for p,create in ops:                  # first operation acts first
        flag = 1 << int(p)
        if bool(d & flag)==create:
            return d,0
        if (d & (flag-1)).bit_count()%2:
            phase = -phase
        d ^= flag
    return d,phase

def raising(dets,n):
    cols = []
    for d in dets:
        col = {}
        for p in range(n):
            e,s = act(d,(2*p+1,False),(2*p,True))
            if s:
                col[e] = col.get(e,0)+s
        cols.append(col)
    rows = sorted(set().union(*cols))
    return np.array([[c.get(r,0.) for c in cols] for r in rows]).reshape(-1,len(dets))
pairs = wd[-1]
na,nb = 1+max(i for i,a in pairs),min(a for i,a in pairs)
ref = sum(1<<(2*i) for i in range(na))+sum(1<<(2*i+1) for i in range(nb))
states,phases = zip(*(act(ref,(2*i,False),(2*a+1,True)) for i,a in pairs))
R = raising(states,len(wd[0]))*np.array(phases)
spin = np.sum((R@Y)**2,axis=0)
print('Target gap (eV), S², leading pair, weight')
for k in range(len(W)):
    t = abs(Y[:,k]).argmax()
    print(round(float((W[k]-W[0])*27.211386),5),round(float(spin[k]),6),
          pairs[t],round(float(Y[t,k]**2),5))
fig,ax = plt.subplots(1,2,figsize=(9,3.25),layout='constrained')
ax[0].semilogy(*history.T,'o-')
ax[0].set(xlabel='Subspace dimension',ylabel='Largest residual norm (Eh)',title='Block Davidson')
ax[1].scatter((W-W[0])*27.211386,spin,s=55)
for val in [0,2]:ax[1].axhline(val,color='0.55',ls=':')
ax[1].set(xlabel='Gap above first target (eV)',ylabel='⟨S²⟩',title='Water · SF/BHHLYP')
show(fig)
```

```text
Target gap (eV), S², leading pair, weight
0.0 0.017253 (5, 4) 0.98287
8.00984 1.347077 (5, 5) 0.96741
9.17306 0.656112 (4, 4) 0.96738
10.32226 1.000853 (5, 6) 0.99719
10.45179 0.997562 (3, 4) 0.99112
```

![Spin content of the water response roots](figures/12-spin-flip-tda-1.png)

## A second implementation · Contract directly in the AO basis

The matrix-free MO expression still retains a four-index tensor. Use PySCF's direct JK builder as a different route to the exchange product. The asymmetric transition density requires `hermi=0`. For water the coefficient matrix must first be in PySCF order. Compare one trial vector at a time to isolate an error before using a Davidson iteration.

```math
\begin{aligned}
T_{\lambda\kappa}&=\sum_{jb}C_{\lambda j}X_{jb}C_{\kappa b},\\[0pt]
K_{\mu\nu}[T]&=\sum_{\lambda\kappa}(\mu\lambda|\nu\kappa)T_{\lambda\kappa},\\[0pt]
(C_o^TK[T]C_p)_{ia}&=\sum_{jb}(ij|ab)X_{jb}.
\end{aligned}
```

For real coefficients this follows by collecting the four MO columns beside the four AO integral indices. No extra factor of two occurs for a single spin channel.

```python
from pyscf import scf
wm = gto.M(atom=water,basis='6-31g',spin=2,cart=True,verbose=0)
C = waterjob['VEC_MO_A'].T.copy()
C[:6] = C[[0,1,5,2,3,4]]
Co,Cp = C[:,:na],C[:,nb:]
fao,fbo = wd[:2]
def direct(v,symmetric=False):
    x = v.reshape(-1,na).T
    T = Co@x@Cp.T
    if symmetric:
        T = (T+T.T)/2
    _,K = scf.hf.get_jk(wm,T,hermi=0,with_j=False)
    y = x@fbo[nb:,nb:]-fao[:na,:na].T@x-cx*Co.T@K@Cp
    return y.T.ravel()
trial = np.random.default_rng(12).normal(size=len(AW))
trial /= np.linalg.norm(trial)
reference = AW@trial
check(direct(trial),reference,atol=1e-9)
print('Correct and symmetrized errors',
      np.linalg.norm(direct(trial)-reference),np.linalg.norm(direct(trial,True)-reference))
print('First three AO residuals',
      [float(np.linalg.norm(direct(Y[:,j])-W[j]*Y[:,j])) for j in range(3)])
```

```text
Correct and symmetrized errors 1.6370057498938096e-15 0.11127342253784331
First three AO residuals [7.234081004546866e-08, 8.752961329489897e-07, 7.84782733623885e-07]
```

The deliberate symmetrization introduces the reverse transition. On a specially symmetric trial vector that bug might cancel. A generic trial tests combinations absent from the first few eigenvectors. Follow [PySCF's direct JK builder](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py) and compare the exchange density indices with the native SF implementation.

## 9 · Source audit

Follow `pyoqp/oqp/library/single_point.py` into `source/modules/tdhf_sf_energy.F90`, particularly the vector dimension, trial density and RO Fock branches. Follow `source/tdhf_sf_lib.F90` for reporting. Compare [OpenQP's SF workflow](https://open-quantum-platform.github.io/openqp-docs/workflows/sf-tddft/) with [Shao, Head-Gordon and Krylov](https://iopenshell.usc.edu/pubs/pdf/jcp-118-4807.pdf). [Davidson's algorithm](https://doi.org/10.1016/0021-9991(75)90065-0) explains why a diagonal approximation helps.

**Investigation.** Zero the off-diagonal Fock terms and repeat the native residual test. Then swap the particle and second hole indices of the exchange integral. Compare errors root by root. These two failures can both leave a symmetric matrix.

[Continue to 13 · Noncollinear spin response and full SF-TDDFT](https://github.com/Dilawars9/inside-dft/blob/main/chapters/13-transverse-kernel.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
