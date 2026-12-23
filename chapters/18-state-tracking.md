# 18 · Tracking states toward a conical intersection

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/18-state-tracking.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/18-state-tracking.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/18-state-tracking.ipynb)

**Does a small gap establish a conical intersection?** Take OpenQP's distorted ethylene starting structure, follow two singlet surfaces toward degeneracy, track changing states with molecular overlaps, and run numerical derivative couplings on water. Distinguish three tasks that need different evidence. They are closing a gap, confirming a branching plane and finding a minimum on a seam.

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

## 1 · Two conditions for a real crossing

Remove the trace from a real symmetric two-state Hamiltonian. Near a degeneracy, write the leading local dependence on displacement $q$ as

```math
H(q)=\bar E(q) I+
\begin{pmatrix}g^T q & h^T q\\h^T q & -g^T q\end{pmatrix},
\quad
E_+-E_-=2\sqrt{(g^Tq)^2+(h^Tq)^2}.
```

Both scalar products must vanish. Two independent directions lift the degeneracy linearly, leaving a seam of codimension two. Here $g$ is the **half** gradient difference in a chosen local diabatic basis. Other conventions use twice that vector. The directions depend on the electronic basis but the plane they span survives orthogonal mixing. A minimum-energy conical intersection (MECI) also requires stationarity of the mean energy along the seam.

## 2 · Call the native two-state calculations

The [OpenQP source distribution](https://pypi.org/project/openqp/1.2.1/#files) includes `examples/OPT/C2H4_BHHLYP-MRSFTDDFT_MECI.inp`. We use its coordinates rounded to eight decimals. The supplied file sets a single optimization step. Here we do a separate gradient-driven approach in 6-31G to keep the AO ordering explicit. A full search can use [OpenQP's optimization workflow](https://www.openqp.org/).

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
    except (KeyError, ValueError, TypeError):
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

## 3 · A controlled approach to the seam

For $`\Delta=E_1-E_0`$ and $`G=\nabla\Delta`$, minimize $`\|s\|^2`$ subject to $`\Delta+G^Ts=0`$. A multiplier gives $`s=-\Delta G/(G^TG)`$. Damping and a displacement cap reduce failures of the local linear model. The gradients are in hartree per bohr and the positions in Å. Track the third state to detect interference from a larger manifold. Re-sort by energy for the **gap** even if a character-tracking permutation changes.

```python
start = np.array([[-1.66993513,.15372492,-1.54598035],[-1.80794153,-.03860757,-.16020698],
                  [-2.66095678,.25722907,-2.02903596],[-1.28985040,-.75685246,-2.04704287],
                  [-1.30963988,.65571183,.53960523],[-2.38208430,-.79838133,.43085176]])
def geometry(x):
    return ';'.join(e+' '+' '.join(f'{v:.11f}' for v in r) for e,r in zip('CCHHHH',x))
def approach(x,nsteps):
    from pyscf.lib import param
    path = []
    for step in range(nsteps):
        d = run(deck(geometry(x),basis='6-31g',task='grad',roots=4,
                     extra='[properties]\ngrad=1,2',td='conv=1e-9'))
        E = d['energy'][1:]
        gap = E[1]-E[0]
        g = d['grad'][2]-d['grad'][1]
        path.append((x.copy(),E,d))
        print(step,'gap (eV)',round(float(gap*27.211386),6),'|grad gap|',np.linalg.norm(g))
        if gap<2e-4 or np.linalg.norm(g)<1e-6:break
        length = min(.12,.75*gap/np.linalg.norm(g))
        x = x-param.BOHR*length*g/np.linalg.norm(g)
    return path
path = approach(start,7)
energies = np.array([e for x,e,d in path])
gaps = np.diff(energies,axis=1)[:,0]
print('Third-state separation, eV',27.211386*np.diff(energies,axis=1)[:,1])
print('Final geometry in Å\n',path[-1][0])
assert min(gaps)<gaps[0]
```

```text
0 gap (eV) 1.491909 |grad gap| 0.13627058397786906
```

```text
1 gap (eV) 1.04068 |grad gap| 0.13965132443097375
```

```text
2 gap (eV) 0.583089 |grad gap| 0.14016937973046634
```

```text
3 gap (eV) 0.148779 |grad gap| 0.13798664873328756
```

```text
4 gap (eV) 0.037519 |grad gap| 0.1371755273397219
```

```text
5 gap (eV) 0.009401 |grad gap| 0.1369621495396312
```

```text
6 gap (eV) 0.002352 |grad gap| 0.13690765680236058
Third-state separation, eV [2.4286193 2.8904025 3.3485056 3.7870098 3.9045272 3.9347252 3.9423308]
Final geometry in Å
 [[-1.5928151  0.2523079 -1.4780318]
 [-1.8194217 -0.0478007 -0.2886735]
 [-2.6765356  0.209641  -2.0133595]
 [-1.3310282 -0.7847005 -2.0330083]
 [-1.3088389  0.65564    0.5480199]
 [-2.391768  -0.8122703  0.4532254]]
```

## 4 · State matching in a moving basis

The raw dot product of response vectors ignores orbital phases, motion and permutations. To obtain a diagnostic overlap, lift the MRSF amplitudes into the positive-reference SF determinant basis. Unpack the diagonal slot into the difference of two normalized diagonal flips. This retains the restricted SF representation. It omits independent mixed-reference response terms and is **a tracking proxy**. It must not be substituted for a physical nonadiabatic coupling.

Use the cross-geometry AO integral $S^{AB}$ and form $L=(C^A)^T S^{AB} C^B$. The overlap of two Slater determinants is the determinant of the occupied overlap matrix, by antisymmetrization. Order all alpha creators before beta creators. Removing hole $i$ carries sign $(-1)^i$ and inserting the new beta particle at the end contributes a common sign. The spin blocks factorize,

```math
\mathcal S_{ia,jb}=(-1)^{i+j}
\det L_{\alpha\setminus i,\alpha\setminus j}
\det L_{\beta\cup a,\beta\cup b},\qquad
O_{IJ}=X_I(A)^T\mathcal S X_J(B).
```

Compute each minor only once. With particle outermost the combined matrix is a Kronecker product. Test a structure against itself before comparing different structures.

```python
from scipy.optimize import linear_sum_assignment
def frame(step):
    x,E,d = step
    mol = gto.M(atom=geometry(x),basis='6-31g',spin=2,cart=True,verbose=0)
    idx = np.arange(mol.nao)
    for offset in [0,9]:
        idx[offset:offset+6] = offset+np.array([0,1,5,2,3,4])
    C = d['VEC_MO_A'].T[idx]
    check(C.T@mol.intor('int1e_ovlp')@C,np.eye(mol.nao),atol=4e-6)
    na,nb = mol.nelec
    X = d['td_bvec_mo'].reshape(len(E),-1,na).copy()
    X[:,0,nb] /= np.sqrt(2)
    X[:,1,nb+1] = -X[:,0,nb]
    return mol,C,X.reshape(len(E),-1).T
def overlap(left,right):
    m,C,X = left
    n,D,Y = right
    L = C.T@gto.intor_cross('int1e_ovlp',m,n)@D
    na,nb = m.nelec
    holes = [np.delete(np.arange(na),i) for i in range(na)]
    parts = [np.r_[np.arange(nb),a] for a in range(nb,len(C))]
    def minors(indices):
        return np.array([[np.linalg.det(L[np.ix_(a,b)]) for b in indices] for a in indices])
    signs = (-1.)**np.arange(na)
    A = minors(holes)*np.outer(signs,signs)
    return X.T@np.kron(minors(parts),A)@Y
frames = list(map(frame,path))
check(overlap(frames[0],frames[0]),np.eye(4),atol=1e-5)
```

## 5 · Match isolated states and diagnose subspaces

Maximize $`\sum_I |O_{I,\pi(I)}|^2`$ under a one-to-one assignment. Choose phases to make the matched diagonal positive. At a degeneracy, only the span has an unambiguous meaning. Singular values of the two-state overlap quantify that span even if individual diagonal entries collapse. Always record when matching swaps energy order.

```python
def match(O):
    r,c = linear_sum_assignment(-abs(O)**2)
    phase = np.where(O[r,c]<0,-1.,1.)
    return c,phase,abs(O[r,c])
for j,(a,b) in enumerate(zip(frames,frames[1:])):
    O = overlap(a,b)
    perm,phase,quality = match(O)
    print(j,'to',j+1,'permutation',perm,'phase',phase,'overlaps',quality,
          'two-state cosines',np.linalg.svd(O[:2,:2],compute_uv=False))
# A known relabelling of real computed roots must be recovered.
O = overlap(frames[0],frames[0])[:,[1,0,2,3]]*[-1,1,1,-1]
p,phase,q = match(O)
check(p,[1,0,2,3])
check(O[:,p]*phase,np.eye(4),atol=1e-5)
fig,ax = plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
ax[0].plot((energies[:,:2]-energies[0,0])*27.211386,'o-')
ax[0].legend(['S₀','S₁'])
ax[0].set(ylabel='Energy relative to initial S₀ (eV)',title='Distorted ethylene')
ax[1].semilogy(gaps*27.211386,'o-')
ax[1].set(ylabel='Gap (eV)',title='Approach to degeneracy')
for a in ax:a.set_xlabel('Gradient step')
show(fig)
```

```text
0 to 1 permutation [0 1 2 3] phase [-1. -1.  1. -1.] overlaps [0.8639193 0.8645272 0.8618742 0.8443276] two-state cosines [0.8645283 0.86392  ]
1 to 2 permutation [0 1 2 3] phase [-1. -1.  1.  1.] overlaps [0.8651346 0.866069  0.8636158 0.8122505] two-state cosines [0.8660702 0.8651356]
2 to 3 permutation [0 1 2 3] phase [ 1. -1. -1. -1.] overlaps [0.877791  0.878942  0.8766425 0.3967882] two-state cosines [0.8789431 0.8777919]
3 to 4 permutation [0 1 2 3] phase [ 1.  1.  1. -1.] overlaps [0.9913498 0.9914388 0.9912445 0.9891862] two-state cosines [0.9914405 0.9913515]
4 to 5 permutation [0 1 2 3] phase [-1.  1.  1. -1.] overlaps [0.9994419 0.9994477 0.9994367 0.9993342] two-state cosines [0.9994505 0.9994448]
5 to 6 permutation [0 1 2 3] phase [-1. -1. -1. -1.] overlaps [0.9999617 0.9999621 0.9999638 0.9999571] two-state cosines [0.9999648 0.9999644]
```

![Energy surfaces and gaps along distorted ethylene scans](figures/18-state-tracking-1.png)

## 6 · Derive the coupling and inspect the native convention

Differentiate $`H|j\rangle=E_j|j\rangle`$ and project on a distinct eigenstate. Orthogonality eliminates the derivative of the energy and gives

```math
d_{ij}=\langle i|\nabla j\rangle,\qquad
\langle i|\nabla H|j\rangle=(E_j-E_i)d_{ij}.
```

For real orthonormal states $`d_{ij}=-d_{ji}`$. The gap-scaled vector is symmetric. Both change sign if one state changes phase. The derivative coupling can grow as the gap closes. A finite difference of aligned state overlaps estimates $`d_{ij}`$ away from degeneracy.

Inspect `NAC.numerical_nac` in `pyoqp/oqp/library/single_point.py`. In release 1.2.1 the array uses row energy **minus** column energy for the multiplier. The `nac` result contains the gap-scaled quantity. Recover its printed derivative vector using that convention. The worker needs an absolute log path and the OpenQP executable for its displaced jobs. Use a small, separated water pair to test numerical differentiation before attempting a near-degenerate system.

```python
import re
def coupling(h):
    d = run(deck(task='nac',roots=2,extra=f'[nac]\ntype=numerical\nstates=1 2\ndx={h}'))
    assert 'numerical nac calculations failed' not in d['log']
    scaled = d['nac']
    check(scaled[0,1],scaled[1,0],atol=1e-7)
    delta = d['energy'][1]-d['energy'][2]
    derivative = scaled[0,1]/delta
    tail = d['log'].split('DC vector between S0 and S1')[-1]
    lines = [l.split() for l in tail.splitlines() if re.match(r'^\s*[OH]\s+',l)]
    printed = np.array([row[1:4] for row in lines[:3]],float)
    check(derivative,printed,atol=1e-7)
    return derivative
d1,d2 = [coupling(step) for step in (2e-4,1e-4)]
if np.vdot(d1,d2)<0:d2 = -d2
print('Water derivative vectors (1/bohr)\n',d1,'\n',d2)
print('Relative change after global sign alignment',np.linalg.norm(d1-d2)/np.linalg.norm(d2))
print('Translation diagnostic',d2.sum(0))
```

```text
Water derivative vectors (1/bohr)
 [[-0.0222937  0.0090794  0.0181112]
 [ 0.0754999  0.0990801 -0.0141304]
 [ 0.0929817  0.0968606 -0.0003996]]
 [[-0.0242434  0.0096223  0.0181125]
 [ 0.0844408  0.0926967 -0.0138369]
 [ 0.0958296  0.0998805 -0.0093306]]
Relative change after global sign alignment 0.07832006717038936
Translation diagnostic [ 0.156027   0.2021995 -0.005055 ]
```

## 7 · What the calculations establish

In the saved water run halving the step changes the vector by about 8 percent even after a global sign alignment. The final ethylene gap is about 0.0024 eV. These two diagnostics belong to separate systems. The water result is a numerical sensitivity warning. The ethylene result is a near-degeneracy along the calculated path.

The ethylene sequence checks gap reduction. A seam search must control the mean-energy gradient projected outside the branching plane, establish two independent lifting directions and monitor root character. A one-dimensional approach cannot do this alone. The water check verifies file interpretation and sign conventions. Strong step dependence, an unexpected translation component or a change of state labels merits investigation before using these couplings in dynamics. Inspect the displaced-state overlaps as well as the final vector.

Read [the MRSF versus SF intersection benchmark](https://pubmed.ncbi.nlm.nih.gov/31283235/) and [OpenQP](https://doi.org/10.1021/acs.jctc.4c01117). Compare the code for `NAC.compute_bp` and `NAC.numerical_nac`. **Investigation.** Project rigid translations and rotations from a pair of branching vectors, orthonormalize them and map an actual energy grid in the resulting two-dimensional plane. A nearly singular pair is a reason to reconsider the coordinates and root tracking.

[Continue to 19 · Spin–orbit coupling and core excitations](https://github.com/Dilawars9/inside-dft/blob/main/chapters/19-soc-xas.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
