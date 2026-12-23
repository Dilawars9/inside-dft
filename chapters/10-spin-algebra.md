# 10 · From determinants to spin eigenfunctions

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-spin-algebra.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/10-spin-algebra.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/10-spin-algebra.ipynb)

**Which spin states are reachable by flipping one electron?** Build the many-electron Hamiltonian and spin operator independently, resolve the spectrum by spin, and use an exact finite-basis calculation to expose what a spin-flip truncation loses. We will stretch H₂, keep the Li core active in LiH and count the cost for methylene.

**Run independently** with a fresh CPU kernel and **Run all**. In Colab the first cell installs the pinned chemistry packages if needed. See the [local setup](https://github.com/Dilawars9/inside-dft#run-locally) for Jupyter. Molecular input distances are in Å. Integrals, derivatives and energies use atomic units unless labelled. We use real orbitals at fixed nuclear coordinates.

```python
import os, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault('OMP_NUM_THREADS','1')
requirements = {'pyscf': '2.15.0'}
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
{'pyscf': '2.15.0'}
```

```text
PySCF 2.15.0 Libxc 7.1.2
```

## 1 · Fix a convention before touching an integral

Order spin orbitals as $`0\alpha,0\beta,1\alpha,1\beta,\ldots`$. A determinant is the ordered product of creation operators acting on the vacuum. Its integer label is $`d=\sum_p n_p2^p`$. Moving an annihilator past every occupied lower index incurs one minus sign per crossing. Hence

```math
a_p|d\rangle=n_p(-1)^{\sum_{q\lt p}n_q}|d-2^p\rangle,\qquad
a_p^\dagger|d\rangle=(1-n_p)(-1)^{\sum_{q\lt p}n_q}|d+2^p\rangle .
```

The invalid ket is never built when the prefactor vanishes. For fixed $`N_\alpha,N_\beta`$ there are $`\binom{n}{N_\alpha}\binom{n}{N_\beta}`$ determinants. A spin raise maps into a **different** sector. A square matrix constructed by discarding those destinations would erase the physics.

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
```

## 2 · Check the algebra and the phase

Test $`\{a_p,a_q^\dagger\}=\delta_{pq}`$ on all occupations of four spin orbitals. Then flip the electron in the first spatial orbital of the high-spin determinant. Removing the second electron would have crossed the first occupied index.

```python
for d,p,q in product(range(16),range(4),range(4)):
    result = np.zeros(16)
    for ops in [((q,True),(p,False)), ((p,False),(q,True))]:
        e,s = act(d,*ops)
        result[e] += s
    check(result,(p==q)*np.eye(16)[d])
ref = sector(2,2,0)[0]
for p in range(2):
    e,s = act(ref,(2*p,False),(2*p+1,True))
    print(f'{ref:04b} -> {e:04b}, phase {s:+d}')
```

```text
0101 -> 0110, phase +1
0101 -> 1001, phase +1
```

## 3 · Spin adaptation is an eigenproblem

With $`\hbar=1`$, the ladder identities imply

```math
S_+=\sum_p a^\dagger_{p\alpha}a_{p\beta},\qquad
S^2=S_-S_++S_z(S_z+1),\qquad
[S_+,S_-]=2S_z.
```

In a fixed projection sector $`M=(N_\alpha-N_\beta)/2`$, form $`R^\dagger R+M(M+1)I`$ with $R$ the rectangular raising matrix. At zero projection, the singlets are precisely the null space of $R$. Diagonalizing within one spatial occupation gives configuration state functions (CSFs). Their signs depend on orbital order. Their projectors do not.

```python
D = sector(2,1,1)
R = raising(D,2)
print([format(d,'04b') for d in D], '\nS+ =',R)
s2 = R.T@R
print('S²\n',s2)
check(np.linalg.eigvalsh(s2),[0,0,0,2],atol=1e-13)
print('S² on singly occupied determinants\n',s2[1:3,1:3])
```

```text
['0011', '1001', '0110', '1100']
S+ = [[0. 1. 1. 0.]]
S²
 [[0. 0. 0. 0.]
 [0. 1. 1. 0.]
 [0. 1. 1. 0.]
 [0. 0. 0. 0.]]
S² on singly occupied determinants
 [[1. 1.]
 [1. 1.]]
```

## 4 · Lift a molecular integral to determinant space

For orthonormal MOs formed from AO columns $C$, $`h=C^T(T+V_{\rm nuc})C`$ and $`g_{pqrs}=\sum_{\mu\nu\lambda\kappa} C_{\mu p} C_{\nu q} C_{\lambda r} C_{\kappa s}(\mu\nu|\lambda\kappa)`$. Insert the orbital field expansion into the kinetic, nuclear attraction and pair repulsion operators. Integrating the two spin coordinates conserves each electron's spin and gives

```math
H_{\rm el}=\sum_{pq\sigma}h_{pq}a^\dagger_{p\sigma}a_{q\sigma}
+\frac12\sum_{pqrs\sigma\tau}g_{pqrs}
a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}.
```

The half removes duplicated ordered pairs. Interchanging the two annihilators reverses the sign. For an occupied list $I$, the diagonal reduces to $`\sum_{i\in I}h_{ii}+\tfrac12\sum_{ij\in I}[(ii|jj)-\delta_{\sigma_i\sigma_j}(ij|ji)]`$. A single substitution retains the common spectator sum. A double leaves only the antisymmetrized pair integral. Three substitutions cannot connect through a two-body operator. These are the Slater–Condon rules in operator form.

Generate only allowed annihilations. This makes the literal implementation feasible without storing a dense spin-orbital tensor.

```python
from pyscf import scf, ao2mo, fci
def hamiltonian(D,h,g):
    n = len(h)
    loc = {d:k for k,d in enumerate(D)}
    H = np.zeros((len(D),len(D)))
    for j,d in enumerate(D):
        occ = [q for q in range(2*n) if d>>q & 1]
        for q in occ:
            for p in range(q%2,2*n,2):
                e,t = act(d,(q,False),(p,True))
                if t:
                    H[loc[e],j] += t*h[p//2,q//2]
            for s in occ:
                if q==s: continue
                for p,r in product(range(q%2,2*n,2),range(s%2,2*n,2)):
                    e,t = act(d,(q,False),(s,False),(r,True),(p,True))
                    if t:
                        H[loc[e],j] += .5*t*g[p//2,q//2,r//2,s//2]
    return H
```

## 5 · Resolve spin before sorting roots

Because $[H,S^2]=0$, each eigenspace $`U_S`$ of spin is invariant. Solve $`U_S^THU_S c=Ec`$. A direct energy diagonalization at degeneracy may return arbitrary mixtures. Check the commutator, Hermiticity, the restricted determinant energy and an independent PySCF FCI solver. Add nuclear repulsion exactly once.

```python
def spectrum(atom):
    mol = gto.M(atom=atom,basis='sto-3g',verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-11)
    assert mf.converged
    C = mf.mo_coeff
    n = C.shape[1]
    h = C.T@mf.get_hcore()@C
    g = ao2mo.kernel(mol,C,compact=False).reshape((n,)*4)
    D = sector(n,*mol.nelec)
    H = hamiltonian(D,h,g)+np.eye(len(D))*mol.energy_nuc()
    R = raising(D,n)
    S2 = R.T@R
    check(H,H.T,atol=1e-11)
    check(H[0,0],mf.e_tot,atol=1e-9)
    check(H@S2,S2@H,atol=1e-10)
    z,U = np.linalg.eigh(S2)
    levels = {}
    for S in range(mol.nelec[0]+1):
        V = U[:,np.isclose(z,S*(S+1))]
        if V.shape[1]:
            levels[S] = np.linalg.eigvalsh(V.T@H@V)
    e0,c = fci.direct_spin1.kernel(h,g,n,mol.nelec,ecore=mol.energy_nuc(),
                                  tol=1e-12,pspace_size=500)
    check(e0,min(a[0] for a in levels.values()),atol=2e-9,rtol=0)
    print(atom.split(';')[1],len(D),'determinants, dimensions',
          {S:len(a) for S,a in levels.items()},'E0',round(float(e0),9))
    return levels,H,S2,D
lih,H,S2,D = spectrum('Li 0 0 0;H 0 0 1.60')
print('Lowest by spin', {s:np.round(e[:3],6) for s,e in lih.items()})
```

```text
H 0 0 1.60 225 determinants, dimensions {0: 105, 1: 105, 2: 15} E0 -7.882324379
Lowest by spin {0: array([-7.882324, -7.749415, -7.697193]), 1: array([-7.766669, -7.716588, -7.716588]), 2: array([-5.703813, -5.703813, -5.635188])}
```

## 6 · How good is a single spin flip?

From a closed core and two parallel open electrons, apply every allowed $`a^\dagger_{a\beta}a_{i\alpha}`$. There are $`N_\alpha(n-N_\beta)`$ such directions. Spin completion requires $S^2$ to map their span back into itself. For an orthonormal embedding $P$ the missing component is $(I-PP^T)S^2P$. Test that criterion independently of energies. Use the first three RHF orbitals as a chosen high-spin occupation in LiH. This is a space test at fixed orbitals.

```python
def flip_test(n,na,nb,H,S2,D):
    high = sector(n,na,nb)[0]
    P = []
    for i,a in product(range(na),range(nb,n)):
        e,s = act(high,(2*i,False),(2*a+1,True))
        col = np.zeros(len(D))
        col[D.index(e)] = s
        P.append(col)
    P = np.array(P).T
    check(P.T@P,np.eye(P.shape[1]))
    leak = S2@P-P@(P.T@S2@P)
    roots = np.linalg.eigvalsh(P.T@H@P)
    print('Shape, spin leakage, variational loss (Eh)',P.shape,
          np.linalg.norm(leak),roots[0]-np.linalg.eigvalsh(H)[0])
    return np.linalg.norm(leak)
assert flip_test(6,3,1,H,S2,D)>0
dist = np.array([.6,.74,1.,1.4,1.8,2.2,2.8,3.5])
h2 = []
for r in dist:
    e,h,s,d = spectrum(f'H 0 0 0;H 0 0 {r}')
    assert flip_test(2,2,0,h,s,d)==0
    h2.append([e[0][0],e[1][0]])
```

```text
Shape, spin leakage, variational loss (Eh) (225, 15) 4.47213595499958 0.0176161496313334
H 0 0 0.6 4 determinants, dimensions {0: 3, 1: 1} E0 -1.116286007
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 -2.220446049250313e-16
H 0 0 0.74 4 determinants, dimensions {0: 3, 1: 1} E0 -1.137283834
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 0.0
H 0 0 1.0 4 determinants, dimensions {0: 3, 1: 1} E0 -1.10115033
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 -2.220446049250313e-16
H 0 0 1.4 4 determinants, dimensions {0: 3, 1: 1} E0 -1.015468249
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 0.0
H 0 0 1.8 4 determinants, dimensions {0: 3, 1: 1} E0 -0.961816953
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 -3.3306690738754696e-16
```

```text
H 0 0 2.2 4 determinants, dimensions {0: 3, 1: 1} E0 -0.941224034
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 3.3306690738754696e-16
```

```text
H 0 0 2.8 4 determinants, dimensions {0: 3, 1: 1} E0 -0.934151096
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 0.0
H 0 0 3.5 4 determinants, dimensions {0: 3, 1: 1} E0 -0.933228406
Shape, spin leakage, variational loss (Eh) (4, 4) 0.0 -3.3306690738754696e-16
```

## 7 · Where the exact limit ends

For H₂ in two orbitals the four flips span the entire zero-projection sector, including both doubly occupied configurations. The splitting collapses on stretching as exchange between separated centers vanishes. LiH retains closed-to-virtual flips with four singly occupied orbitals. Their missing spin partners motivate Chapters 14 and 16. Variational bounds here concern projections of an actual Hamiltonian and need not hold for a density-functional response matrix.

```python
fig,ax = plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
ax[0].plot(dist,h2,'o-')
ax[0].legend(['singlet','triplet'])
ax[0].set(xlabel='H–H (Å)',ylabel='Energy (Eh)',title='H₂ · STO-3G')
for S,levels in lih.items():
    ax[1].hlines((levels[:6]-lih[0][0])*27.211386,S-.25,S+.25,color=f'C{S}')
ax[1].set(xticks=list(lih),xlabel='Total spin S',ylabel='Energy above S₀ (eV)',title='LiH · first six per spin')
show(fig)
from math import comb
for basis in ['sto-3g','cc-pvdz']:
    ch2 = gto.M(atom='C 0 0 0; H .99 0 .45; H -.99 0 .45',basis=basis,spin=2,verbose=0)
    n = ch2.nao
    size = comb(n,4)**2
    print(basis,n,'MOs,',size,'M=0 determinants,',5*(n-3),'single flips,',
          f'{8*size**2/1e9:.3g} GB dense H')
```

![Spin-resolved spectra of hydrogen and lithium hydride](figures/10-spin-algebra-1.png)

```text
sto-3g 7 MOs, 1225 M=0 determinants, 20 single flips, 0.012 GB dense H
cc-pvdz 24 MOs, 112911876 M=0 determinants, 105 single flips, 1.02e+08 GB dense H
```

## A second molecular audit · Resolve the low roots of CH₂

The dimension estimate alone cannot tell us which roots a flip ansatz should describe. Resolve the six lowest zero-projection methylene states by PySCF FCI and measure the fraction of each that lies in the one-flip space of a **specific** triplet reference. This is possible without constructing the full Hamiltonian.

In the common orbitals, fix the alpha reference string $`I_\alpha`$ and beta string $`I_\beta`$. A determinant belongs to the span precisely if the final alpha string is obtained by deleting one occupied bit and its beta string by adding one empty bit. For normalized coefficients $`C_{IJ}`$ the summed weight is

```math
w_{\rm SF}=\sum_{I\subset I_\alpha,\,J\supset I_\beta}|C_{IJ}|^2,\qquad
\|(1-P_{\rm SF})\Psi\|=\sqrt{1-w_{\rm SF}} .
```

Every determinant already has the target particle counts. Consequently, subset inclusion implies exactly one deletion and one addition. The norm gives a lower bound on the distance to any vector in the projected space. It is not an excitation-energy error estimate.

```python
ch2 = gto.M(atom='C 0 0 0; H .99 0 .45; H -.99 0 .45',basis='sto-3g',spin=2,verbose=0)
high = scf.ROHF(ch2).run(conv_tol=1e-11)
assert high.converged
C = high.mo_coeff
n = C.shape[1]
h = C.T@high.get_hcore()@C
g = ao2mo.kernel(ch2,C)
solver = fci.direct_spin1.FCI(ch2)
solver.max_cycle = 150
roots,states = solver.kernel(h,g,n,(4,4),ecore=ch2.energy_nuc(),nroots=6,tol=1e-11)
assert np.all(solver.converged)
strings = fci.cistring.make_strings(range(n),4)
alpha = sum(1<<int(p) for p in np.flatnonzero(high.mo_occ>0))
beta = sum(1<<int(p) for p in np.flatnonzero(high.mo_occ==2))
allowed = ((strings & alpha)==strings)[:,None] & ((strings & beta)==beta)[None,:]
assert allowed.sum()==5*(n-3)
print('Gap (eV), <S²>, one-flip weight, excluded norm')
for energy,ci in zip(roots,states):
    spin2 = fci.spin_op.spin_square0(ci,n,(4,4))[0]
    w = np.sum(abs(ci[allowed])**2)
    check(np.sum(abs(ci)**2),1,atol=1e-10)
    print(f'{(energy-roots[0])*27.211386:10.5f} {spin2:9.5f} {w:12.6f} {np.sqrt(max(0,1-w)):12.6f}')
```

```text
Gap (eV), <S²>, one-flip weight, excluded norm
   0.00000   2.00000     0.973874     0.161634
   1.95782   0.00000     0.976129     0.154503
   2.83233   0.00000     0.971926     0.167552
   5.30687   0.00000     0.945551     0.233343
  10.27658   2.00000     0.476442     0.723573
  10.89899   0.00000     0.469707     0.728212
```

The weights are phase independent. They depend on the reference and on rotations that exchange closed, open and virtual columns. Rotations within each of those spaces preserve the complete flip span. This is one reason to compare **subspaces** when changing geometry in Chapter 11.

## 8 · Read the efficient implementation

Follow [PySCF creation and annihilation links](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/cistring.py), [spin contractions](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/spin_op.py) and [direct CI](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/direct_spin1.py). PySCF stores separate alpha and beta strings. A coefficient-by-coefficient comparison needs both a permutation and a fermion phase. Spectra survive the change of convention. See [Sherrill and Schaefer on configuration interaction](https://doi.org/10.1016/S0065-3276(08)60532-8).

**Investigation.** Replace the LiH orbital columns by a random orthogonal rotation and rebuild both integrals. The FCI spectrum must survive. Omit the RHF diagonal assertion for occupied–virtual rotations and explain why the truncated flip spectrum can move.

[Continue to 11 · Choosing and testing a high-spin reference](https://github.com/Dilawars9/inside-dft/blob/main/chapters/11-triplet-reference.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
