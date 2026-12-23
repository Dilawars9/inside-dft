# 11 · Choosing and testing a high-spin reference

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/11-triplet-reference.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/11-triplet-reference.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/11-triplet-reference.ipynb)

**How can two converged triplets give different spin-flip spectra?** Build the occupied subspaces and spin densities for O₂ and bent CH₂. Compare ROHF, UHF, ROKS and UKS on identical geometries. Follow the two singly occupied orbitals of ethylene through a torsion without trusting their individual labels.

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

## 1 · Electron number, projection and total spin

A high-spin reference with two excess alpha electrons has $`M_S=1`$. In PySCF `spin=2` means $`N_\alpha-N_\beta=2`$. OpenQP requests a reference multiplicity of three. In an unrestricted determinant, fixing this difference does not ensure an eigenstate of $S^2$.

Let $`C_c`$ contain the doubly occupied orbitals and $`C_o`$ the two singly occupied orbitals. In the restricted case

```math
D^\beta=C_c C_c^T,\quad D^\alpha=D^\beta+C_o C_o^T,\quad
D^\sigma S D^\sigma=D^\sigma,\quad
N_\sigma=\mathrm{Tr}(D^\sigma S).
```

The trace follows by integrating $`\rho_\sigma(\mathbf r)=\sum_{\mu\nu}D^\sigma_{\mu\nu}\chi_\mu(\mathbf r)\chi_\nu(\mathbf r)`$. For UHF and UKS use separate occupied columns and keep the metric.

```python
from pyscf import scf
geometries = {'O2':'O 0 0 -.6035; O 0 0 .6035',
              'CH2':'C 0 0 0; H .990 0 .450; H -.990 0 .450'}
def solve(atom,method,basis='6-31g*'):
    m = gto.M(atom=atom,spin=2,basis=basis,verbose=0)
    calc = {'ROHF':scf.ROHF,'UHF':scf.UHF,'ROKS':dft.ROKS,'UKS':dft.UKS}[method](m)
    if method.endswith('KS'):
        calc.xc = 'BHHLYP'
        calc.grids.level = 1
    calc.max_cycle = 120
    calc.run(conv_tol=1e-10)
    assert calc.converged,method
    return calc
def occupied(mf):
    C,f = mf.mo_coeff,mf.mo_occ
    if C.ndim==2:
        return C[:,f>0],C[:,f==2]
    return tuple(c[:,occ>0] for c,occ in zip(C,f))
mf = solve(geometries['CH2'],'ROKS')
A,B = occupied(mf)
S = mf.get_ovlp()
D = np.array([A@A.T,B@B.T])
check(D,mf.make_rdm1(),atol=1e-12)
check(D@S@D,D,atol=1e-11)
print('Nα, Nβ',np.einsum('sij,ji->s',D,S))
print('BHHLYP parsed by Libxc',xc.parse_xc(mf.xc))
```

```text
Nα, Nβ [5. 3.]
BHHLYP parsed by Libxc ((0, 0, 0), ((np.int32(436), 1),))
```

## 2 · Derive the contamination diagnostic

Act with $`S_+`$ on the determinant. Each occupied beta electron is promoted to the same spatial orbital with alpha spin. Pauli exclusion projects out the occupied alpha component. The surviving norm for beta orbital $j$ is $`1-\sum_i|\langle i_\alpha|j_\beta\rangle|^2`$. Different beta holes give orthogonal determinants. Using $`S^2=S_-S_++S_z(S_z+1)`$ gives

```math
\langle S^2\rangle=M_S(M_S+1)+N_\beta-\|A^TSB\|_F^2
=M_S(M_S+1)+\sum_k(1-s_k^2).
```

The singular values $`s_k`$ are cosines of principal angles. The formula assumes $`N_\alpha\ge N_\beta`$. It diagnoses the **auxiliary determinant** for KS methods. It does not measure the interacting state's spin directly.

```python
def diagnose(calc):
    a,b = occupied(calc)
    s = calc.get_ovlp()
    sv = np.linalg.svd(a.T@s@b,compute_uv=False)
    ms = (a.shape[1]-b.shape[1])/2
    s2 = ms*(ms+1)+np.sum(1-sv**2)
    check(s2,scf.uhf.spin_square((a,b),s)[0],atol=1e-10)
    return s2,sv.min()
refs = {}
for name,atom in geometries.items():
    for method in ['ROHF','UHF','ROKS','UKS']:
        f = refs[name,method] = solve(atom,method)
        s2,sv = diagnose(f)
        print(f'{name:4} {method:5} {f.e_tot:16.9f}  <S²>={s2:.7f}  min cos={sv:.7f}')
```

```text
O2   ROHF    -149.591942399  <S²>=2.0000000  min cos=1.0000000
O2   UHF     -149.612392905  <S²>=2.0345663  min cos=0.9933573
```

```text
O2   ROKS    -150.234085372  <S²>=2.0000000  min cos=1.0000000
```

```text
O2   UKS     -150.242287673  <S²>=2.0136410  min cos=0.9974399
CH2  ROHF     -38.915848449  <S²>=2.0000000  min cos=1.0000000
CH2  UHF      -38.920911399  <S²>=2.0155842  min cos=0.9943969
```

```text
CH2  ROKS     -39.124242653  <S²>=2.0000000  min cos=1.0000000
```

```text
CH2  UKS      -39.126497995  <S²>=2.0060747  min cos=0.9975893
```

## 3 · Does the grid carry the same magnetization?

The spin density is $`m=\rho_\alpha-\rho_\beta`$. The integrated excess must be two. Local polarization can be negative in UKS, since relaxed beta orbitals can dominate locally. The restricted difference is a sum of two orbital squares. Evaluate the two from separate occupied spaces, integrating on the same grid to distinguish orbital relaxation from quadrature.

```python
grid = mf.grids
ao = ni.eval_ao(mf.mol,grid.coords)
for label in ['ROKS','UKS']:
    a,b = occupied(refs['CH2',label])
    rho = np.array([((ao@c)**2).sum(1) for c in (a,b)])
    spin_density = rho[0]-rho[1]
    print(label,'counts',rho@grid.weights,'negative spin weight',
          -np.minimum(spin_density,0)@grid.weights)
    check(rho@grid.weights,mf.mol.nelec,atol=5e-4)
    if label=='ROKS':
        open_mo = mf.mo_coeff[:,mf.mo_occ==1]
        check(spin_density,((ao@open_mo)**2).sum(1),atol=2e-12)
```

```text
ROKS counts [4.9999769 2.9999962] negative spin weight 0.0
UKS counts [4.9999763 2.9999967] negative spin weight 0.01607242986565442
```

## 4 · Why one open-shell orbital-energy list is insufficient

Differentiate the hybrid energy with respect to each spin density matrix. Its Coulomb term depends on the sum, the exchange term on like spins only. Write $`c_x`$ for the global exact fraction and let $`V_{\rm sl}`$ include the remaining functional weights.

```math
F^\sigma=h+J[D^\alpha+D^\beta]-c_xK[D^\sigma]+V^\sigma_{\rm sl}.
```

A common orbital rotation $`C\mapsto C e^\kappa`$ with $`\kappa^T=-\kappa`$ implies $`\delta D^\sigma=C[\kappa,n^\sigma]C^T`$. Its energy derivative for a pair is proportional to $`\sum_\sigma(n_p^\sigma-n_q^\sigma)F_{pq}^\sigma`$. In a closed–open rotation only beta occupations differ. In an open–virtual rotation only alpha occupations differ. In a closed–virtual rotation both differ. Inspect those three stationarity conditions and the separate spin couplings that remain.

```python
C = mf.mo_coeff
fa,fb = C.T @ (mf.get_hcore()+np.asarray(mf.get_veff(mf.mol,D))) @ C
c,o,v = [np.flatnonzero(mf.mo_occ==i) for i in (2,1,0)]
for name,r,t,block in [('CO',c,o,fb),('OV',o,v,fa),('CV',c,v,fa+fb)]:
    pick = np.ix_(r,t)
    norm = np.linalg.norm
    print(name,'α, β, stationary',norm(fa[pick]),norm(fb[pick]),norm(block[pick]))
    assert norm(block[pick]) < 2e-4
print('Open orbital spin blocks\n',fa[np.ix_(o,o)],'\n',fb[np.ix_(o,o)])
```

```text
CO α, β, stationary 0.05769189961094476 2.736848937159857e-09 2.736848937159857e-09
OV α, β, stationary 1.583768158615942e-08 0.14875618407654267 1.583768158615942e-08
CV α, β, stationary 0.0358635398200745 0.03586353794920832 2.99974187814271e-08
Open orbital spin blocks
 [[-0.3487324  0.       ]
 [ 0.        -0.29827  ]]
 [[0.0034079 0.       ]
 [0.        0.0365854]]
```

## 5 · Follow a subspace, including the moving AO basis

Rotate one methylene group at a fixed C–C distance of 1.34 Å. These are constrained structures. The cross overlap includes motion of the atomic centers.

```math
S^{AB}_{\mu\nu}=\langle\chi_\mu(R_A)|\chi_\nu(R_B)\rangle .
```

For open columns $`O_A,O_B`$, $`L=O_A^TS^{AB}O_B=U\Sigma V^T`$. Maximizing $`\mathrm{Tr}(LQ)`$ over orthogonal $Q$ gives $Q=VU^T$, because each diagonal element of $V^T Q U$ is at most one. This alignment removes arbitrary signs and rotations inside the open space.

```python
def ethylene(angle,pyramid=0.):
    # Rotate the right CH2 around x. Tilt its H-pair bisector toward its normal.
    t,q = np.deg2rad([angle,pyramid])
    x = np.array([1.,0.,0.])
    y = np.array([0.,np.cos(t),np.sin(t)])
    normal = np.cross(x,y)
    sites = [('C',-.67*x),('C',.67*x)]
    for s in (-1,1):
        sites += [('H',-1.23*x+s*.93*np.array([0.,1.,0.])),
                  ('H',.67*x+.56*(np.cos(q)*x+np.sin(q)*normal)+s*.93*y)]
    return ';'.join(symbol+' '+' '.join(f'{a:.10f}' for a in xyz) for symbol,xyz in sites)
```

## 6 · Deliberately scramble the orbitals

A swap or sign change can destroy a diagonal overlap while preserving the physical subspace. Compare consecutive structures and verify this invariance. The projected overlap is a diagnostic. A bad value warrants smaller steps and examination of the converged density.

```python
angles = np.arange(0,91,15)
path = []
prev = None
for angle in angles:
    cur = solve(ethylene(angle),'ROHF','6-31g')
    O = cur.mo_coeff[:,cur.mo_occ==1]
    if prev is not None:
        L = oldO.T@gto.intor_cross('int1e_ovlp',prev.mol,cur.mol)@O
        u,s,vt = np.linalg.svd(L)
        q = vt.T@u.T
        check(np.trace(L@q),s.sum())
        check(np.linalg.svd(L[:,::-1],compute_uv=False),s)
        print(angle,'diagonal',np.diag(L),'principal cosines',s)
        path.append([cur.e_tot,*s])
    else:
        path.append([cur.e_tot,1.,1.])
    prev,oldO = cur,O
path = np.array(path)
fig,ax = plt.subplots(1,2,figsize=(9,3.2),layout='constrained')
ax[0].plot(angles,27.211386*(path[:,0]-path[0,0]),'o-')
ax[0].set(ylabel='Triplet energy relative to 0° (eV)',title='Ethylene · ROHF/6-31G')
ax[1].plot(angles[1:],path[1:,1:],'o-')
ax[1].set(ylabel='Principal cosine',title='Consecutive open spaces')
ax[1].legend(['larger','smaller'])
for a in ax:a.set_xlabel('Torsion (degrees)')
show(fig)
```

```text
15 diagonal [ 0.9713392 -0.9821067] principal cosines [0.9983439 0.9551261]
30 diagonal [0.9743906 0.9832967] principal cosines [0.9985919 0.9592884]
```

```text
45 diagonal [0.9782319 0.9846344] principal cosines [0.9985752 0.9647286]
60 diagonal [0.9812752 0.9854098] principal cosines [0.9981822 0.9691673]
```

```text
75 diagonal [0.9832874 0.985572 ] principal cosines [0.9977    0.9719867]
90 diagonal [-0.7034368  0.7211049] principal cosines [0.9973973 0.9733109]
```

![Open-shell subspace overlaps along ethylene torsion](figures/11-triplet-reference-1.png)

## A numerical proof of the rotation conditions

A converged gradient is almost zero. That makes a weak test of a factor of two or of the sign of a rotation. Deliberately rotate the converged CH₂ orbitals into a nonstationary state, keeping each occupation fixed. Rebuild both spin densities and the full hybrid mean field at this new point. Pick the pair with the largest predicted slope in each block.

Let $`C_p(\theta)=C_p\cos\theta+C_q\sin\theta`$ and $`C_q(\theta)=C_q\cos\theta-C_p\sin\theta`$. The derivative at zero is

```math
D^{\sigma\prime}=(n_p^\sigma-n_q^\sigma)(C_q C_p^T+C_p C_q^T),\qquad
E'=2\sum_\sigma(n_p^\sigma-n_q^\sigma)F^\sigma_{pq}.
```

Both symmetric entries contribute. A finite rotation within a doubly occupied pair changes neither density. Test this invariance as a control. Reoptimizing the orbitals at each displacement would instead mask the local derivative.

```python
from scipy.linalg import expm
f = np.array([mf.mo_occ>0,mf.mo_occ==2],float)
def densities(B):
    return np.array([(B*row)@B.T for row in f])
def rotate(B,p,q,theta):
    R = np.eye(B.shape[1])
    R[np.ix_([p,q],[p,q])] = [[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]]
    return B@R
def energy(B):
    dm = densities(B)
    veff = mf.get_veff(mf.mol,dm)
    return mf.energy_tot(dm=dm,h1e=mf.get_hcore(),vhf=veff)
Z = np.random.default_rng(11).normal(size=(C.shape[1],)*2)
B = C@expm(.018*(Z-Z.T))
F = B.T@(mf.get_hcore()+np.asarray(mf.get_veff(mf.mol,densities(B))))@B
slopes = 2*np.sum(F*(f[:,:,None]-f[:,None,:]),axis=0)
check(energy(rotate(B,c[0],c[1],.37)),energy(B),atol=1e-10,rtol=0)
for name,rows,cols in [('CO',c,o),('OV',o,v),('CV',c,v)]:
    p,q = max(((p,q) for p in rows for q in cols),key=lambda ij:abs(slopes[ij]))
    step = 1e-5
    fd = (energy(rotate(B,p,q,step))-energy(rotate(B,p,q,-step)))/(2*step)
    print(name,p,q,'analytic',slopes[p,q],'numerical',fd)
    check(fd,slopes[p,q],atol=3e-7)
```

```text
CO 0 3 analytic 0.5543083136313799 numerical 0.5543083112513614
OV 3 17 analytic -0.14252579564066142 numerical -0.14252579561002676
CV 0 9 analytic 1.9334138993174248 numerical 1.9334139011562
```

The energy routine uses the tagged effective potential to recover the double-counting terms. Contracting the density with the total spin Fock directly would count the interaction energy incorrectly. This is the same distinction made for PBE in Chapter 01, now tested on unrestricted density components of a restricted determinant.

## 7 · Read the source and challenge the reference

Trace [ROHF effective Fock construction](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/rohf.py), [ROKS spin splitting](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/roks.py), [UKS integration](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/uks.py) and [UHF spin_square](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/uhf.py). [Pople and Nesbet](https://doi.org/10.1063/1.1740120) give the unrestricted framework. Inspect the actual installed implementation below. In OpenQP, `type=rohf` with a functional selects a shared-orbital KS calculation. Record the functional as well as the type.

```python
print('\n'.join(line.strip() for line in inspect.getsource(scf.uhf.spin_square).splitlines()
                if 'ssxy' in line or 'ssz' in line or 's =' in line))
```

```text
s = reduce(numpy.dot, (mo_a.conj().T, s, mo_b))
ssxy = (nocc_a+nocc_b) * .5 - numpy.einsum('ij,ij->', s.conj(), s)
ssz = (nocc_b-nocc_a)**2 * .25
ss = (ssxy + ssz).real
s = numpy.sqrt(ss+.25) - .5
```

**Investigation.** Reverse the scan with density continuation. Distinct energies at one geometry indicate competing SCF solutions. Check orbital occupations and stability before assigning a physical crossing. An energy decline on this triplet surface says nothing by itself about a singlet barrier.

[Continue to 12 · Collinear spin-flip TDA from molecular integrals](https://github.com/Dilawars9/inside-dft/blob/main/chapters/12-spin-flip-tda.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
