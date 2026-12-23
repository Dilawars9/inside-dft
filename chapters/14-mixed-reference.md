# 14 · How two triplets build a mixed reference

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/14-mixed-reference.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/14-mixed-reference.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/14-mixed-reference.ipynb)

**Why do two high-spin references help, and where do they still fall short?** Compute a mixed density, enumerate the spin partners it makes available, and compare SF and MRSF on the same water reference. Distinguish an ensemble of determinants from coherent combinations of response amplitudes.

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

## 1 · Average the references, then examine the occupations

Take a shared set of spatial orbitals, closed projector $`D_c`$ and open projector $`D_o`$. The $`M_S=+1`$ determinant has $`(D^\alpha,D^\beta)=(D_c+D_o,D_c)`$ and the negative partner interchanges the two. With equal classical weights,

```math
\hat\Gamma_0=\tfrac12\left(|+\rangle\langle+|+|-\rangle\langle-|\right),
\qquad D_0^\alpha=D_0^\beta=D_c+\tfrac12D_o .
```

Linearity of the trace gives the average for every one-body observable. Each component has $S=1$ and hence $`\mathrm{Tr}(\hat\Gamma_0 S^2)=2`$, even though the local magnetization vanishes. Squaring the **one-body** density in the AO metric produces $`D_c+D_o/4`$. The fractionally occupied object cannot be a single determinant. Nor does evaluating a nonlinear functional on this density give the average energy automatically.

```python
m = gto.M(atom='Li 0 0 0;H 0 0 1.6',basis='6-31g',spin=2,verbose=0)
mf = dft.ROKS(m,xc='BHHLYP')
mf.grids.level = 1
mf.run(conv_tol=1e-10)
assert mf.converged
C,S = mf.mo_coeff,mf.get_ovlp()
high = np.asarray(mf.make_rdm1())
low = high[::-1]
mixed_dm = .5*(high+low)
dual = S@C
occ = dual.T @ mixed_dm[0]@dual
check(occ,np.diag(mf.mo_occ/2),atol=1e-10)
print('One spin channel',occ.diagonal())
print('Idempotency loss Tr[(D−DSD)S]',np.trace((mixed_dm[0]-mixed_dm[0]@S @ mixed_dm[0])@S))
ao = ni.eval_ao(m,mf.grids.coords)
def semilocal(dm):
    return ni.NumInt().nr_uks(m,mf.grids,mf.xc,dm)[1]
check(semilocal(high),semilocal(low),atol=1e-10)
print('Semilocal energy at high spin and at average',semilocal(high),semilocal(mixed_dm))
```

```text
One spin channel [ 1.   0.5  0.5  0.   0.  -0.   0.   0.   0.   0.  -0. ]
Idempotency loss Tr[(D−DSD)S] 0.5000000000000002
Semilocal energy at high spin and at average -1.1103537495232905 -1.099384914630028
```

## 2 · Excite both components

Call the open orbitals $u,v$. A flip $`u\alpha\to v\beta`$ leaves $u$ empty and $v$ paired. The reverse transfer pairs $u$. The two same-orbital flips retain one electron per open orbital. Acting on the opposite reference produces partners. Deduplicate by determinant rather than counting excitation labels.

| Block | Hole and particle | Occupation change | Spin issue |
|---|---|---|---|
| OO | open to open | transfer or spin reversal | shared determinants appear twice |
| CO | closed to open | one core hole, one newly paired open orbital | partner supplies opposite open-shell spins |
| OV | open to virtual | one open orbital empties | partner interchanges the remaining spins |
| CV | closed to virtual | four singly occupied orbitals | two flips reach only two of six arrangements |

Use four electrons and four orbitals as an **exact enumeration of this local sector**. Additional inert pairs do not change the spin algebra.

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
i,u,v,a = range(4)
D = sector(4,2,2)
R = raising(D,4)
S2 = R.T@R
def flip_set(direction):
    start = sum(1<<k for k in (0,1,2*u+direction,2*v+direction))
    out = {}
    for h,p in product((i,u,v),(u,v,a)):
        det,sign = act(start,(2*h+direction,False),(2*p+1-direction,True))
        kind = ('C' if h==i else 'O')+('V' if p==a else 'O')
        assert sign
        out[h,p] = kind,D.index(det),sign
    return out
plus,minus = flip_set(0),flip_set(1)
def rows(table,tag):
    return {j for kind,j,s in table.values() if kind==tag}
def leakage(indices):
    Y = np.eye(len(D))[:,sorted(indices)]
    return np.linalg.norm(S2@Y-Y@(Y.T@S2@Y))
for tag in ['OO','CO','OV','CV']:
    x,y = rows(plus,tag),rows(minus,tag)
    print(tag,'one, both, leakage before/after',len(x),len(x|y),leakage(x),leakage(x|y))
    assert (leakage(x|y)>1e-10)==(tag=='CV')
```

```text
OO one, both, leakage before/after 4 4 0.0 0.0
CO one, both, leakage before/after 2 4 1.4142135623730951 0.0
OV one, both, leakage before/after 2 4 1.4142135623730951 0.0
CV one, both, leakage before/after 1 2 2.0 2.8284271247461903
```

## 3 · Derive the coherent combinations

For the two diagonal flips of the positive reference, $`S_-|\Phi_+\rangle`$ is their sum because filled pairs cannot be lowered. Its norm is $`\sqrt{S(S+1)-M(M-1)}=\sqrt2`$. The orthogonal difference is the singlet. Let the two determinant columns already carry their fermionic signs.

```math
|T_0\rangle=(|uu\rangle+|vv\rangle)/\sqrt2,\qquad
|S\rangle=(|uu\rangle-|vv\rangle)/\sqrt2 .
```

The two open-orbital transfer determinants are individually singlets. In a nonduplicated pair sector with reference symmetry, an orthogonal change of basis separates the two channels,

```math
\frac12\begin{pmatrix}I&I\\I&-I\end{pmatrix}
\begin{pmatrix}A&C\\C&A\end{pmatrix}
\begin{pmatrix}I&I\\I&-I\end{pmatrix}
=\begin{pmatrix}A+C&0\\0&A-C\end{pmatrix}.
```

This identity assumes consistent relative phases and a symmetric coupling. Flipping the phase of one reference reverses the sign of $C$ and swaps the labels of the two sums. Chapter 15 pins the convention by reference-vector residuals.

```python
def col(pair):
    _,j,s = plus[pair]
    return s*np.eye(len(D))[:,j]
trip = (col((u,u))+col((v,v)))/np.sqrt(2)
sing = (col((u,u))-col((v,v)))/np.sqrt(2)
check(S2@trip,2*trip,atol=1e-13)
check(S2@sing,0,atol=1e-13)
for pair in [(u,v),(v,u)]:check(S2@col(pair),0)
```

## 4 · Count the missing states exactly

Four distinct spin halves at zero projection give $`\binom42=6`$ arrangements. There are four at projection one and one at projection two. Each spin multiplet contributes one state to every allowed projection. Subtraction yields two singlet, three triplet and one quintet directions. Inspect the actual spectral weights of each accessible linear combination. The expectation value alone can conceal contributions from more than one spin.

```python
def occupations(d):
    return tuple(((d>>(2*p))&3).bit_count() for p in range(4))
indices = [j for j,d in enumerate(D) if occupations(d)==(1,1,1,1)]
Hspin = S2[np.ix_(indices,indices)]
z,V = np.linalg.eigh(Hspin)
check(z,[0,0,2,2,2,6],atol=1e-12)
reach = sorted(rows(plus,'CV')|rows(minus,'CV'))
E = np.eye(6)[:,[indices.index(j) for j in reach]]
combo = E@np.array([[1.,1.],[1.,-1.]])/np.sqrt(2)
weights = np.array([np.sum((V[:,np.isclose(z,t)].T@combo)**2,axis=0) for t in (0,2,6)])
print('Rows S=0,1,2. Columns symmetric and antisymmetric\n',weights)
check(weights.sum(0),1)
assert leakage(reach)>0
```

```text
Rows S=0,1,2. Columns symmetric and antisymmetric
 [[0.6666667 0.       ]
 [0.        1.       ]
 [0.3333333 0.       ]]
```

## 5 · Compare actual response spectra

Run one collinear SF calculation and separate MRSF singlet and triplet sectors on the same geometry, grid defaults, basis and exchange fraction. Each result starts with the **same internal reference**. Use the first MRSF singlet as a common plotting origin. Do not pair energy ranks across methods by default.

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

## 6 · State labels and reported spin

Extract the printed SF spin column by selecting the state rows with the expected energy. MRSF target multiplicities are channel labels. They do not prove completeness of the underlying four-spin space. An MRSF triplet root need not reproduce the internal high-spin energy for a hybrid with a truncated response kernel.

```python
jobs = [run(deck(method='sf')),run(deck(mult=1)),run(deck(mult=3))]
ref = [j['energy'][0] for j in jobs]
check(ref,ref[0],atol=1e-8,rtol=0)
ground = jobs[1]['energy'][1]
for name,d in zip(['SF','MR singlet','MR triplet'],jobs):
    print(name,'total energies',d['energy'])
    check(d['energy'][1:],ref[0]+d['td_energies'],atol=1e-9,rtol=0)
for line in jobs[0]['log'].splitlines():
    fields = line.split()
    if len(fields)>=10 and fields[0].isdigit() and fields[0]!='0':
        if any(fields[1]==f'{e:.10f}' for e in jobs[0]['energy'][1:]):
            print('SF root',fields[0],'reported S²',fields[4])
fig,ax = plt.subplots(1,2,figsize=(9,3.7),layout='constrained')
im = ax[0].imshow(weights,cmap='Blues',vmin=0,vmax=1)
for r,t in np.ndindex(weights.shape):ax[0].text(t,r,f'{weights[r,t]:.3f}',ha='center',color='white' if weights[r,t]>.6 else 'black')
ax[0].set(xticks=[0,1],xticklabels=['sum','difference'],yticks=[0,1,2],ylabel='Total spin',title='Four-spin weights')
for j,d in enumerate(jobs):
    ax[1].hlines(27.211386*(d['energy'][1:]-ground),j-.3,j+.3,color=f'C{j}',lw=2)
ax[1].axhline((ref[0]-ground)*27.211386,color='.5',ls=':',label='reference')
ax[1].set(xticks=[0,1,2],xticklabels=['SF','MR singlet','MR triplet'],ylabel='Relative energy (eV)',title='Water · BHHLYP/6-31G*')
ax[1].legend()
show(fig)
```

```text
SF total energies [-76.0774468 -76.3621183 -76.060564  -76.0189086]
MR singlet total energies [-76.0774468 -76.3609365 -76.0321423 -75.9738805]
MR triplet total energies [-76.0774468 -76.0472285 -75.9826436 -75.9764755]
SF root 1 reported S² 0.017
SF root 2 reported S² 1.361
SF root 3 reported S² 0.643
```

![Spin closure of the four open shells and water root energies](figures/14-mixed-reference-1.png)

## 7 · Read the original construction

Read [Lee, Filatov, Lee and Choi](https://doi.org/10.1063/1.5044202), the [OpenQP MRSF workflow](https://open-quantum-platform.github.io/openqp-docs/workflows/mrsf-tddft/) and [the spin-complete extension](https://doi.org/10.26434/chemrxiv.15012024/v1). In the OpenQP archive locate `mrsfcbc` in `source/tdhf_mrsf_lib.F90`. Identify the normalized diagonal combinations and the separate CO and OV transition densities.

**Investigation.** Project both CV combinations onto the eigenspaces of $S^2$. Count independent directions after projection. Even a spin-pure projected vector can fail to span all independent CSFs of that spin.

[Continue to 15 · Rebuilding the OpenQP MRSF matrix](https://github.com/Dilawars9/inside-dft/blob/main/chapters/15-openqp-mrsf.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
