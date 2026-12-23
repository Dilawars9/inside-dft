# 15 · Rebuilding the OpenQP MRSF matrix

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/15-openqp-mrsf.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/15-openqp-mrsf.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/15-openqp-mrsf.ipynb)

**Reconstruct both multiplicity sectors of a production response solver.** Starting with the shared-orbital OpenQP reference, use PySCF integrals to form the unpaired matrix and all three spin-pair corrections. Test signs, packing, roots and eigenvectors for LiH, then transfer the implementation to water. The scope is real orbitals, a two-open-shell reference, TDA, constant global exchange and default pairing coefficients in OpenQP 1.2.1.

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

## 1 · Obtain only the reference ingredients

Follow the [OpenQP release source](https://pypi.org/project/openqp/1.2.1/#files) from `pyoqp/oqp/library/single_point.py` to `source/modules/tdhf_mrsf_energy.F90`. It uses a Davidson iteration. We construct the matrix independently from the stored Focks and orbitals. We reserve native energies and amplitudes for verification. This separates a response reconstruction from a new SCF implementation.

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

## 2 · Align bases and reproduce the unpaired operator

Let $i,j$ denote closed orbitals, $p,q$ the two open orbitals $u,v$, and $a,b$ true virtuals. For arbitrary allowed hole and particle labels $h,t$, the collinear action is

```math
(AX)_{ht}=\sum_s X_{hs}F^\beta_{st}-\sum_j F^\alpha_{hj}X_{jt}
-c_x\sum_{js}(hj|ts)X_{js}.
```

Here $j,s$ in the sums span **all** holes and particles. The native arrays pack symmetric spin Focks and store MOs by row. For oxygen in 6-31G, regroup the two split valence sp shells into the s-first PySCF order. Transform the packed Focks in their own original AO convention. A double permutation here would silently change the result.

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
example = deck(atom,basis='sto-3g',roots=4,td='conv=1e-11')
print(example)
d = run(example)
data = ingredients(d,atom,'sto-3g')
print('Raw dimension',len(data[-1]),'pairs',data[-1])
```

```text
[input]
system=
 Li 0 0 0
 H 0 0 1.6
basis=sto-3g
functional=bhhlyp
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
type=mrsf
nstate=4
multiplicity=1
conv=1e-11
```

```text
Raw dimension 15 pairs [(0, 1), (1, 1), (2, 1), (0, 2), (1, 2), (2, 2), (0, 3), (1, 3), (2, 3), (0, 4), (1, 4), (2, 4), (0, 5), (1, 5), (2, 5)]
```

## 3 · Embed the open–open sector

Use $`\eta=+1`$ for the singlet and $-1$ for the triplet. Retain the native slot $uu$ to stand for the unit column $`(e_{uu}-\eta e_{vv})/\sqrt2`$. Discard $vv$ in both channels. Only the singlet keeps $uv,vu$, which are doubly occupied configurations. The other columns are unchanged unit vectors. Collect them in $`P_\eta`$.

```math
A_{\rm base}=P_\eta^TA P_\eta,\qquad
(A_{\rm base})_{DD}=\tfrac12(A_{uu,uu}+A_{vv,vv}-2\eta A_{uu,vv}).
```

A coupling between $D$ and a retained ordinary column $k$ instead has one factor of $`1/\sqrt2`$. The compact dimension drops by one or three. The raw response vector reserves zero slots. Native amplitudes are **already** in the compact diagonal convention, so extract the retained slots directly.

## 4 · Translate the seven integral channels

In `source/tdhf_mrsf_lib.F90`, `mrsfcbc` prepares the aggregate transition density and six additional matrices. `mrsfmntoia` contracts the results back and `mrsfesum` adds Fock terms. Let $`E_{pq}`$ have a single 1 at row $p$, column $q$. With $`s_u=+1,s_v=-1`$ and $`\bar u=v,\bar v=u`$, the first four channels are the separate $vV,uV,Cu,Cv$ pieces of $X$. The two crossed densities are

```math
D_5=-\sum_{pa}s_p X_{pa}E_{a\bar p},\qquad
D_6=\sum_{ip}s_p X_{ip}E_{\bar p i}.
```

Define two contractions of a trial density.

```math
J[D]_{pt}=\sum_{rs}(pt|rs)D_{rs},\qquad K[D]_{pt}=\sum_{rs}(pr|ts)D_{rs}.
```

The first four channels receive $J-K$, channels five and six receive $-K$, and the aggregate receives the ordinary $-K$ already in $`A_{\rm base}`$. All seven use the exchange fraction here. The triplet changes the sign of the first six. These extra Coulomb-shaped terms come from coupling the two references.

## 5 · Derive each added block

Read the crossed contributions to the CO and OV outputs from the paired exchange channels.

```math
Y^{CO}_{ip}=-s_p(-K[D_6])_{i\bar p},\qquad
Y^{OV}_{pa}=s_p(-K[D_5])_{\bar p a}.
```

Substituting the crossed densities produces two minus signs and the product $`s_ps_q`$ in each case. Opposite open labels select the ordinary OV to CO channel. For a unit density the two contractions reduce to individual integrals.

```math
J[E_{qb}]_{ip}=(ip|qb),\qquad K[E_{qb}]_{ip}=(iq|pb).
```

Thus, before multiplying by $`\eta c_x`$,

```math
\begin{aligned}
W_{ip,jq}&=s_p s_q(i\bar q|\bar p j),\\[0pt]
W_{pa,qb}&=s_p s_q(\bar p b|a\bar q),\\[0pt]
W_{ip,qb}&=\delta_{q,\bar p}\big[(ip|qb)-(iq|pb)\big],\\[0pt]
A_\eta&=A_{\rm base}+\eta c_x W .
\end{aligned}
```

Supply the reverse block by transposition. All unlisted **corrections** vanish. Their base couplings still enter. In particular the conventional CV directions retained here are distinct from the spin-complete space in Chapter 16.

```python
def mixed(data, cx, mult):
    fa, fb, g, pairs = data
    u = min(a for i,a in pairs)
    v = u+1
    other = {u:v, v:u}
    sign = {u:1, v:-1}
    eta = {1:1, 3:-1}[mult]
    keep = [k for k,p in enumerate(pairs)
            if p!=(v,v) and (mult==1 or p not in [(u,v),(v,u)])]
    P = np.eye(len(pairs))[:,keep]
    diag = keep.index(pairs.index((u,u)))
    P[pairs.index((u,u)),diag] = 1/np.sqrt(2)
    P[pairs.index((v,v)),diag] = -eta/np.sqrt(2)
    base = P.T @ sf_matrix(data,cx) @ P
    W = np.zeros_like(base)
    co = [(k,i,a) for k,t in enumerate(keep) for i,a in [pairs[t]] if i<u and a<=v]
    ov = [(k,i,a) for k,t in enumerate(keep) for i,a in [pairs[t]] if i in other and a>v]
    for k,i,p in co:
        for l,j,q in co:
            W[k,l] = sign[p]*sign[q]*g[i,other[q],other[p],j]
        for l,q,b in ov:
            if q==other[p]:
                W[k,l] = W[l,k] = g[i,p,q,b]-g[i,q,p,b]
    for k,p,a in ov:
        for l,q,b in ov:
            W[k,l] = sign[p]*sign[q]*g[other[p],b,a,other[q]]
    return base, eta*cx*W, keep, P
cx = xc.hybrid_coeff('BHHLYP')
base,pair,keep,P = mixed(data,cx,1)
check(P.T@P,np.eye(len(keep)),atol=1e-13)
check(pair,pair.T,atol=1e-12)
print('CO and OV coupling norm',np.linalg.norm(pair))
print('Largest entry location',np.unravel_index(abs(pair).argmax(),pair.shape))
fig,ax = plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
for a,M,label in zip(ax,[base,pair],['Projected SF','Spin pairing']):
    limit = np.max(abs(M))
    image = a.imshow(M,cmap='RdBu_r',vmin=-limit,vmax=limit)
    a.set(title=label,xlabel='Ket index',ylabel='Bra index')
    fig.colorbar(image,ax=a,label='Eh',shrink=.8)
show(fig)
```

```text
CO and OV coupling norm 0.06909262626038627
Largest entry location (np.int64(13), np.int64(13))
```

![Separate response and spin-pairing matrices for lithium hydride](figures/15-openqp-mrsf-1.png)

## 6 · Test the contractions through an iterative solver

For a trial block $V$ solve the small matrix $`V^T A_\eta V`$. Lift its eigenvectors, compute residuals and append the independent directions of $`r_k/(\theta_k-\mathrm{diag}(A_\eta))`$. Apply the two terms separately. The compact matrices are materialized here to make individual blocks inspectable. OpenQP streams integral contributions to the trial vectors.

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

## 7 · Validate against the native vectors and disprove an incomplete model

Compute $`\|(A_\eta-\omega_k I)x_k\|`$ with vectors read from the native job. These residuals survive sign changes and rotations of exactly degenerate states. Compare the same columns with the pairing term removed and with its sign reversed. Small energy changes can hide large wavefunction errors, especially near a degeneracy.

```python
def audit(atom,basis,functional,mult,roots=4):
    cx = xc.hybrid_coeff('BHHLYP') if functional else 1.
    d = run(deck(atom,'mrsf',basis,functional,mult,roots,td='conv=1e-11'))
    args = ingredients(d,atom,basis)
    base,pair,keep,P = mixed(args,cx,mult)
    w,X = unpack(d)
    Z = X[keep]
    check(Z.T@Z,np.eye(roots),atol=2e-7)
    M = base+pair
    check(M,M.T,atol=2e-12)
    exact = np.linalg.eigvalsh(M)[:roots]
    e,Y,hist = davidson(lambda V:base@V+pair@V,np.diag(M),roots)
    check(e,exact,atol=1e-8)
    check(w,exact,atol=5e-6,rtol=0)
    err = [np.linalg.norm((base+c*pair)@Z-Z*w,axis=0).max() for c in (1,0,-1)]
    print(basis,functional or 'HF','multiplicity',mult,'shape',M.shape)
    print('max |Δω|, residuals with correct / omitted / reversed pairing')
    print(f'{abs(w-e).max():.3e}',*(f'{r:.3e}' for r in err))
    assert err[0]<2e-5 and err[0]<err[1]
    return M,w,Z
for functional in ['', 'bhhlyp']:
    for mult in [1,3]:
        M,w,Z = audit(atom,'sto-3g',functional,mult)
```

```text
sto-3g HF multiplicity 1 shape (14, 14)
max |Δω|, residuals with correct / omitted / reversed pairing
3.777e-08 4.661e-08 2.467e-02 4.935e-02
```

```text
sto-3g HF multiplicity 3 shape (12, 12)
max |Δω|, residuals with correct / omitted / reversed pairing
4.071e-08 4.884e-08 9.855e-02 1.971e-01
```

```text
sto-3g bhhlyp multiplicity 1 shape (14, 14)
max |Δω|, residuals with correct / omitted / reversed pairing
1.851e-08 2.306e-08 1.396e-02 2.791e-02
```

```text
sto-3g bhhlyp multiplicity 3 shape (12, 12)
max |Δω|, residuals with correct / omitted / reversed pairing
2.012e-08 2.427e-08 5.078e-02 1.016e-01
```

## 8 · A larger system changes the test

LiH has only one closed orbital. A transposition within a one-dimensional closed block can pass every test there. Water has four closed orbitals in its triplet reference and unequal block dimensions. Repeat the independent test without fitting or changing the signs.

```python
for mult in [1,3]:
    M,w,Z = audit(water,'6-31g','bhhlyp',mult)
    print('Target spacings from first of this sector (eV)',(w-w[0])*27.211386)
```

```text
6-31g bhhlyp multiplicity 1 shape (53, 53)
max |Δω|, residuals with correct / omitted / reversed pairing
6.163e-08 3.103e-06 2.303e-02 4.607e-02
Target spacings from first of this sector (eV) [ 0.         8.7626566 10.4145042 10.7123679]
```

```text
6-31g bhhlyp multiplicity 3 shape (51, 51)
max |Δω|, residuals with correct / omitted / reversed pairing
5.932e-08 1.669e-07 2.788e-02 5.577e-02
Target spacings from first of this sector (eV) [0.        1.6682896 1.8064278 5.764528 ]
```

## Independent check · Apply the seven channels literally

The dense formula has already been checked against low-energy roots. To test directions outside them, reconstruct the seven trial densities for an arbitrary vector and contract them with the integral tensor. Here the densities live in the common orthonormal MO basis. For example, a single nonzero entry $`X_{iu}`$ is copied to the aggregate density and the Cu component, and to the transposed crossed component $`D_6`$ in slot $(v,i)$. Only the first four components receive the Coulomb contraction.

This implementation uses matrix operations for the two-electron terms. The earlier pair formula uses scalar lookups. Test every column in a small molecule, including virtual directions with negligible weight in the first roots.

```python
def channels(args,cx,mult,P,x):
    fa,fb,g,pairs = args
    u = min(a for i,a in pairs)
    v = u+1
    n = len(fa)
    d = np.zeros((7,n,n))
    holes,particles = np.array(pairs).T
    d[6,holes,particles] = P@x
    X = d[6]
    d[0,v,v+1:] = X[v,v+1:]
    d[1,u,v+1:] = X[u,v+1:]
    d[2,:u,u] = X[:u,u]
    d[3,:u,v] = X[:u,v]
    d[4,v+1:,u] = X[v,v+1:]
    d[4,v+1:,v] = -X[u,v+1:]
    d[5,v,:u] = X[:u,u]
    d[5,u,:u] = -X[:u,v]
    f = -cx*np.einsum('prts,krs->kpt',g,d)
    f[:4] += cx*np.einsum('ptrs,krs->kpt',g,d[:4])
    if mult==3:f[:6] *= -1
    Y = X@fb-fa.T@X+f[6]
    Y[:u,u] += f[0,:u,u]-f[5,:u,v]
    Y[:u,v] += f[1,:u,v]+f[5,:u,u]
    Y[u,v+1:] += f[3,u,v+1:]+f[4,v,v+1:]
    Y[v,v+1:] += f[2,v,v+1:]-f[4,u,v+1:]
    return P.T@Y[holes,particles]
for mult in (1,3):
    B,W,slots,U = mixed(data,cx,mult)
    literal = np.column_stack([channels(data,cx,mult,U,col) for col in np.eye(len(B))])
    print('Multiplicity',mult,'full matrix maximum error',abs(literal-B-W).max())
    check(literal,B+W,atol=1e-12)
```

```text
Multiplicity 1 full matrix maximum error 1.231653667943533e-16
Multiplicity 3 full matrix maximum error 1.231653667943533e-16
```

This agreement checks the projected signs and permutation algebra over the **whole** compact space. It shares the integrals and Focks with the indexed version. The native residual test addresses a different failure mode, agreement with the external implementation on its returned roots.

## 9 · Boundaries and extensions

Compare [the original mixed-reference formulation](https://doi.org/10.1063/1.5044202) with [OpenQP's implementation paper](https://doi.org/10.1021/acs.jctc.4c01117). Inspect `tdhf_mrsf_energy.F90` for separate `spc_coco`, `spc_ovov` and `spc_coov` overrides. Range separation changes the integral operator. An unrestricted mixed reference needs additional orbital transformations. Neither extension follows by blindly reusing a single global coefficient.

**Investigation.** Zero just the CO–OV correction and report the residual for each root. Separate weak coupling from a small overlap of the root with the affected rows. Repeat with a stricter SCF threshold before attributing differences at the microhartree scale to the response model.

[Continue to 16 · Spin-complete closed–virtual response with a noncollinear kernel](https://github.com/Dilawars9/inside-dft/blob/main/chapters/16-nc-cv-mrsf.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
