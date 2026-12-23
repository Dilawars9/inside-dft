# P03 · Gaussian integrals, libcint and density fitting

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P03-gaussian-integrals.ipynb) · [Inside DFT](https://github.com/Dilawars9/inside-dft) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P03-gaussian-integrals.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/P03-gaussian-integrals.ipynb)

**How can a six-dimensional Coulomb integral be evaluated without a molecular grid?** Derive the s-type formulas, reproduce contracted integrals for water, recover a p-type overlap from a center derivative and construct the Coulomb matrix of ammonia with a three-index tensor. Estimate the memory cost of extending the calculation to fused rings.

Here **libcint** evaluates Gaussian integrals. **Libxc** evaluates exchange–correlation formulas from density ingredients in the later DFT chapters. The libraries solve different numerical problems.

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

## 1 · Why Gaussians are useful

A hydrogenic 1s orbital decays as $`\exp(-\zeta r)`$ and has a nonzero radial slope at its nucleus. A finite sum of centered s Gaussians has zero radial slope there and decays too rapidly far away. Contractions let us approximate the important intermediate radii while exploiting an unusually simple product rule.

Normalize $`g_a(\mathbf r)=N_a\exp[-a|\mathbf r-\mathbf A|^2]`$ by requiring $`N_a^2(\pi/2a)^{3/2}=1`$. For a Cartesian Gaussian multiply the exponential by $`(x-A_x)^l(y-A_y)^m(z-A_z)^n`$ and change the normalization. A shell groups functions with fixed total angular momentum $L=l+m+n$.

Cartesian shells have $(L+1)(L+2)/2$ components. Pure spherical shells have $2L+1$. For d functions the extra Cartesian trace is proportional to $r^2$. It has s angular symmetry. Count both representations before comparing AO indices across software packages.

```python
water = 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587'
mol = gto.M(atom=water,basis='6-31g',verbose=0)
for cart in [False,True]:
    probe = gto.M(atom=water,basis='cc-pvdz',cart=cart,verbose=0)
    print('Cartesian',cart,'  AO count',probe.nao)
print('Shell    center    L    primitives   contractions    AO range')
loc = mol.ao_loc_nr()
for j in range(mol.nbas):
    print(f'{j:4d} {mol.bas_atom(j):9d} {mol.bas_angular(j):4d} {mol.bas_nprim(j):9d}'
          f'{mol.bas_nctr(j):13d}       [{loc[j]}, {loc[j+1]})')
```

```text
Cartesian False   AO count 24
Cartesian True   AO count 25
Shell    center    L    primitives   contractions    AO range
   0         0    0         6            1       [0, 1)
   1         0    0         3            1       [1, 2)
   2         0    0         1            1       [2, 3)
   3         0    1         3            1       [3, 6)
   4         0    1         1            1       [6, 9)
   5         1    0         3            1       [9, 10)
   6         1    0         1            1       [10, 11)
   7         2    0         3            1       [11, 12)
   8         2    0         1            1       [12, 13)
```

## 2 · Complete the square once

Expand both squared distances. Match the coefficients of $`\mathbf r^2`$ and $`\mathbf r`$ to $`p|\mathbf r-\mathbf P|^2`$. The leftover scalar depends only on the center separation.

```math
p=a+b,\qquad \mathbf P=\frac{a\mathbf A+b\mathbf B}{p},\qquad \mu=ab/p ,
```

```math
a|\mathbf r-\mathbf A|^2+b|\mathbf r-\mathbf B|^2
=p|\mathbf r-\mathbf P|^2+\mu|\mathbf A-\mathbf B|^2 .
```

Define $`K_{ab}=N_a N_b\exp(-\mu R_{AB}^2)`$. The product is now a single Gaussian times $`K_{ab}`$. Separating three one-dimensional integrals gives the overlap. For the kinetic energy, twice differentiating the ket gives $`-\nabla^2 g_b/2=(3b-2b^2|\mathbf r-\mathbf B|^2)g_b`$. Its product-weighted mean square distance is $`3/(2p)+|\mathbf P-\mathbf B|^2`$.

```math
S_{ab}=K_{ab}(\pi/p)^{3/2},\qquad
T_{ab}=\mu(3-2\mu R_{AB}^2)S_{ab}.
```

Build the pair once and reuse it for the Coulomb terms. We keep contraction weights outside the primitive formulas.

```python
def norm(a):
    return (2*a/np.pi)**0.75

def sq(v):
    return np.dot(v,v)

def pair(a,A,b,B):
    p = a+b
    mu = a*b/p
    P = (a*A+b*B)/p
    x = mu*sq(A-B)
    K = norm(a)*norm(b)*np.exp(-x)
    S = K*(np.pi/p)**1.5
    return p,P,K,S,mu*(3-2*x)*S

A,B = mol.atom_coords()[:2]
p,P,K,S,T = pair(1.,A,.5,B)
print('Product center in bohr',P)
print('Overlap and kinetic integral',S,T)
check(pair(1.,A,1.,A)[3:], [1.,1.5])
```

```text
Product center in bohr [ 0.        -0.4768409  0.3697564]
Overlap and kinetic integral 0.30708570595368656 0.08346771259497773
```

## 3 · Turning a Coulomb singularity into a Boys function

Use $`1/r=(2/\sqrt\pi)\int_0^\infty\exp(-u^2r^2)\,du`$. The new factor is another Gaussian. Integrate the product over space and substitute $`t=u/\sqrt{p+u^2}`$ for the attraction integral. This maps the semi-infinite interval to $[0,1]$.

```math
F_m(T)=\int_0^1 t^{2m}e^{-Tt^2}dt,\quad
F_0(T)=\frac{\sqrt\pi}{2\sqrt{T}}\mathrm{erf}(\sqrt{T}),\quad F_m(0)=\frac{1}{2m+1}.
```

For small $T$ integrate the exponential series term by term. The first terms are $1-T/3+T^2/10-T^3/42$. This treats coincident centers without dividing by zero. Check a second evaluation route using adaptive quadrature.

```python
from scipy.integrate import quad
from scipy.special import erf
def boys0(t):
    if t < 1e-5:
        return 1-t/3+t*t/10-t**3/42
    return .5*np.sqrt(np.pi/t)*erf(np.sqrt(t))

for t in [0.,1e-12,1e-5,.5,10.,100.]:
    val = quad(lambda x: np.exp(-t*x*x),0,1,epsabs=1e-13)[0]
    check(val,boys0(t),1e-12)
    print(f'{t:10.2g}   F0 {val:.12f}   error {abs(val-boys0(t)):.2e}')
```

```text
         0   F0 1.000000000000   error 0.00e+00
     1e-12   F0 1.000000000000   error 1.11e-16
     1e-05   F0 0.999996666677   error 1.11e-16
       0.5   F0 0.855624391892   error 1.11e-16
        10   F0 0.280247390507   error 0.00e+00
     1e+02   F0 0.088622692545   error 0.00e+00
```

The attractive operator carries a minus sign. The repulsive interaction between electron clouds carries a positive sign. With the analogous second pair $`(q,\mathbf Q,K_{cd})`$, integration over both spatial variables gives

```math
V_{ab}=-K_{ab}\frac{2\pi}{p}\sum_C Z_C F_0(p|\mathbf P-\mathbf R_C|^2),
```

```math
(ab|cd)=\frac{2\pi^{5/2}K_{ab}K_{cd}}{pq\sqrt{p+q}}\,
F_0\left(\frac{pq}{p+q}|\mathbf P-\mathbf Q|^2\right).
```

A simple limit catches a missing normalization factor. For four copies of a normalized s primitive with exponent $a$ on one center, substitution gives $`2\sqrt{a/\pi}`$.

```python
def nuclear(ab,molecule):
    p,P,K = ab[:3]
    return -2*np.pi*K/p*sum(Z*boys0(p*sq(P-R))
        for Z,R in zip(molecule.atom_charges(),molecule.atom_coords()))

def repulsion(ab,cd):
    p,P,K = ab[:3]
    q,Q,L = cd[:3]
    return 2*np.pi**2.5*K*L/(p*q*np.sqrt(p+q))*boys0(p*q/(p+q)*sq(P-Q))

same = pair(.7,A,.7,A)
check(repulsion(same,same),2*np.sqrt(.7/np.pi))
print('One-center self-repulsion (Eh)',repulsion(same,same))
```

```text
One-center self-repulsion (Eh) 0.94406974388263
```

## 4 · Contract the actual O–H basis functions

An AO $`\chi_i=\sum_a d_{ia}g_a`$ has one coefficient for each normalized primitive. A one-electron matrix element is bilinear in these coefficients. The repulsion integral is multilinear in four coefficient vectors. PySCF's `bas_ctr_coeff` exposes the weights for normalized primitives. Using the raw internal environment array here would require tracking the library's radial and angular normalization separately.

Choose the most diffuse contracted s shell on oxygen and the first contracted s shell on each hydrogen. In this basis the outer oxygen shell has only one primitive. For a stronger test use the oxygen **valence contraction just inside it** and evaluate a mixed-center integral $`(O H_1|O H_2)`$.

```python
def shells(atom,L):
    return [i for i in range(mol.nbas)
            if mol.bas_atom(i)==atom and mol.bas_angular(i)==L]

def primitives(shell):
    center = mol.atom_coord(mol.bas_atom(shell))
    return [(a,center,c) for a,c in zip(mol.bas_exp(shell),mol.bas_ctr_coeff(shell)[:,0])]

def pairs(i,j):
    assert mol.bas_angular(i)==mol.bas_angular(j)==0
    return [(u*v,pair(a,A,b,B)) for a,A,u in primitives(i) for b,B,v in primitives(j)]

i,j,k = shells(0,0)[-2],shells(1,0)[0],shells(2,0)[0]
ij,ik = pairs(i,j),pairs(i,k)
for op,func in [('int1e_ovlp',lambda ab:ab[3]),('int1e_kin',lambda ab:ab[4]),
                ('int1e_nuc',lambda ab:nuclear(ab,mol))]:
    calc = sum(w*func(ab) for w,ab in ij)
    ref = mol.intor(op)[loc[i],loc[j]]
    print(f'{op:13s} {calc: .12f}  libcint {ref: .12f}  error {abs(calc-ref):.1e}')
    check(calc,ref)
value = sum(w*v*repulsion(ab,cd) for w,ab in ij for v,cd in ik)
by_shell = mol.intor_by_shell('int2e',(i,j,i,k))[0,0,0,0]
print('Mixed ERI', value,'  primitive quartets',len(ij)*len(ik))
check(value,by_shell)
check(value,mol.intor_by_shell('int2e',(k,i,j,i))[0,0,0,0])
```

```text
int1e_ovlp     0.248690297652  libcint  0.248690297652  error 8.3e-17
int1e_kin      0.020789904901  libcint  0.020789904901  error 3.5e-17
int1e_nuc     -2.383402089316  libcint -2.383402089316  error 5.4e-14
Mixed ERI 0.04402357076816764   primitive quartets 81
```

## 5 · Reach a p function by differentiating a center

Move the bra center along z while holding the ket fixed. $`\partial g_a/\partial A_z=2a(z-A_z)g_a`$. The normalized Cartesian p primitive is $`2\sqrt{a}(z-A_z)g_a`$. Hence $`S_{p_z b}=(\partial S_{ab}/\partial A_z)/\sqrt{a}`$ when the starting s primitive is normalized. The scale factor depends on the exponent, so differentiate each primitive **before** contracting.

For $`S_{ab}`$ the analytical derivative is $`-2\mu(A_z-B_z)S_{ab}`$. Compare a finite displacement, this derivative, and a library shell block. The oxygen p function points along z. A p function pointing out of the molecular yz plane gives zero overlap with a hydrogen s orbital by symmetry.

```python
pi = shells(0,1)[0]
block = mol.intor_by_shell('int1e_ovlp',(pi,j))
dz = np.array([0.,0.,1e-5])
ana = fd = 0.
for a,A,u in primitives(pi):
    for b,B,v in primitives(j):
        scale = u*v/np.sqrt(a)
        ana += scale*(-2*a*b/(a+b))*(A[2]-B[2])*pair(a,A,b,B)[3]
        fd += scale*(pair(a,A+dz,b,B)[3]-pair(a,A-dz,b,B)[3])/(2*dz[2])
print('p components against H 1s',block[:,0])
print('Analytical and finite displacement',ana,fd)
check(ana,block[2,0])
check(fd,ana,2e-9)
check(block[0,0],0.)
```

```text
p components against H 1s [ 0.        -0.2272032  0.17618  ]
Analytical and finite displacement 0.1761800162993503 0.17618001629771823
```

## 6 · Density fitting is a projection in a Coulomb metric

Take pyramidal ammonia in a fixed illustrative geometry. Hold the RHF density fixed to isolate the integral approximation. Let $`B_{\mu\nu P}=(\mu\nu|P)`$ and $`M_{PQ}=(P|Q)`$ for auxiliary functions $P,Q$. For density $`\rho`$ minimize the Coulomb norm of $`\rho-\sum_P c_P P`$.

```math
L(c)=(\rho|\rho)-2c^Tb+c^TMc,\qquad
b_P=\sum_{\mu\nu}D_{\mu\nu}B_{\mu\nu P}.
```

Setting the derivative to zero gives $Mc=b$. Solve this system directly. The fitted matrix and energy are

```math
J^{\rm fit}_{\mu\nu}=\sum_P B_{\mu\nu P}c_P,\qquad E_J^{\rm fit}=\tfrac12 b^Tc .
```

The missing Coulomb energy is half the squared residual in the Coulomb metric. At fixed density it must be nonnegative up to numerical precision. This sign argument does not extend directly to the total SCF energy when exchange and orbitals also change.

```python
from pyscf import df
nh3 = gto.M(atom='N 0 0 .116; H 0 .939 -.271; H .8132 -.4695 -.271; H -.8132 -.4695 -.271',
            basis='def2-svp',verbose=0)
mf = scf.RHF(nh3).run(conv_tol=1e-11)
assert mf.converged
D = mf.make_rdm1()
J = mf.get_j(dm=D)
def fitted(m,D,auxname):
    aux = df.addons.make_auxmol(m,auxname)
    B = df.incore.aux_e2(m,aux,aosym='s1')
    M = aux.intor('int2c2e')
    b = np.einsum('ijP,ij->P',B,D)
    c = np.linalg.solve(M,b)
    Jfit = np.einsum('ijP,P->ij',B,c)
    check(.5*np.sum(D*Jfit),.5*np.dot(b,c),1e-8)
    return Jfit,B.shape,np.linalg.norm(M.dot(c)-b)

for name in ['def2-universal-jfit','def2-universal-jkfit']:
    fitted_J,shape,residual = fitted(nh3,D,name)
    loss = .5*np.sum(D*(J-fitted_J))
    assert loss > -1e-9
    engine = df.DF(nh3,auxbasis=name)
    reference = engine.get_jk(D,with_k=False)[0]
    check(fitted_J,reference,1e-7)
    print(name,shape,'  residual %.2e   missing Coulomb energy %.6e Eh'%(residual,loss))
```

```text
def2-universal-jfit (29, 29, 82)   residual 1.62e-14   missing Coulomb energy 1.733163e-04 Eh
def2-universal-jkfit (29, 29, 131)   residual 2.66e-14   missing Coulomb energy 2.898135e-05 Eh
```

## 7 · Basis convergence and memory planning

Keep the geometry fixed and separate two questions. How much does the RHF energy of water change as polarization and radial flexibility increase? Can we afford a full integral array for aromatic systems? The correlation-consistent sequence is a useful empirical convergence test. The basis sets are not strictly nested.

Generate idealized fused hexagons by sharing one vertical edge. A carbon with two carbon neighbors gets one hydrogen along the missing bond. These geometries are used for basis dimensions only. No large integral tensor is allocated.

```python
bases = ['cc-pvdz','cc-pvtz','cc-pvqz']
energies = []
for basis in bases:
    m = gto.M(atom=water,basis=basis,verbose=0)
    hf = scf.RHF(m)
    hf.max_memory = 320
    hf.kernel()
    assert hf.converged
    energies.append(hf.e_tot)
    print(f'{basis}   AOs {m.nao:3d}   RHF {hf.e_tot:.10f} Eh')

def aromatic(count):
    r = 1.397
    angles = np.pi/6+np.arange(6)*np.pi/3
    points = {(round(r*(np.cos(t)+np.sqrt(3)*j),7),round(r*np.sin(t),7),0.)
              for j in range(count) for t in angles}
    # Collapse floating point duplicates at the fused edge.
    carbons = np.array(sorted(points))
    atoms = [('C',p) for p in carbons]
    for p in carbons:
        delta = carbons-p
        bonds = delta[np.isclose(np.linalg.norm(delta,axis=1),r)]
        if len(bonds)==2:
            atoms.append(('H',p-1.08*bonds.sum(axis=0)/r))
    return atoms

labels, costs = [],[]
for rings,label in [(1,'C6H6'),(2,'C10H8')]:
    atoms = aromatic(rings)
    assert len(atoms)==(12 if rings==1 else 18)
    for basis in ['def2-svp','def2-tzvp']:
        m = gto.M(atom=atoms,basis=basis,verbose=0)
        n = m.nao
        naux = df.addons.make_auxmol(m,'def2-universal-jkfit').nao
        labels.append(label+'\n'+basis)
        costs.append(np.array([8*n**4,8*n*n*naux])/2**30)
        print(label,basis,n,naux,'GiB for dense ERIs and three-index B',costs[-1])
```

```text
cc-pvdz   AOs  24   RHF -76.0267656731 Eh
```

```text
cc-pvtz   AOs  58   RHF -76.0571140831 Eh
```

```text
cc-pvqz   AOs 115   RHF -76.0647771708 Eh
C6H6 def2-svp 114 558 GiB for dense ERIs and three-index B [1.2583734 0.0540299]
C6H6 def2-tzvp 222 558 GiB for dense ERIs and three-index B [18.0968095  0.2048945]
C10H8 def2-svp 180 894 GiB for dense ERIs and three-index B [7.8213215 0.2158105]
C10H8 def2-tzvp 358 894 GiB for dense ERIs and three-index B [122.3833181   0.8536772]
```

Each real double costs eight bytes. Compare $8N^4$ to $`8N^2N_{\rm aux}`$. Eightfold permutation symmetry, integral screening, blocked algorithms and recomputation can change actual peak memory. The fitting estimate here omits the metric and work arrays.

```python
fig = Figure(figsize=(10,3.6),layout='constrained')
ax,bx = fig.subplots(1,2)
ax.plot(['DZ','TZ','QZ'],(np.array(energies)-energies[-1])*1000,'o-',color='#006781')
ax.set(title='Water at fixed geometry',xlabel='Basis cardinality',ylabel='RHF energy above QZ (mEh)')
pos = np.arange(4)
for j,(label,color) in enumerate([('Full ERI','#b95820'),('Three-index B','#006781')]):
    bx.bar(pos+(j-.5)*.36,np.array(costs)[:,j],width=.36,label=label,color=color)
bx.set_xticks(pos,labels,fontsize=8)
bx.set(yscale='log',ylabel='Array size (GiB)',title='Estimated storage')
bx.legend(frameon=False,fontsize=9)
show(fig)
```

![Water basis-set convergence and estimated tensor storage for benzene and naphthalene](figures/P03-gaussian-integrals-1.png)

**Worked check.** A four-index array with 300 AOs needs $8(300)^4$ bytes, about 60.35 GiB. A three-index tensor with 900 auxiliary functions needs 0.60 GiB. A calculation that runs on a laptop may already be using direct integral evaluation or packed pairs. The storage ratio alone cannot predict the time ratio.

## 8 · Worked investigation — how much does an auxiliary basis change the answer?

The ammonia test froze the density and isolated the Coulomb contribution. For a practical calculation, compare conventional and density-fitted RHF on benzene. Now both Coulomb and exchange are approximated, and the orbitals relax. Use a JK fitting basis and compute the intermediate fixed-density energy before restarting SCF. Use the smaller orbital basis here to keep the dense reference tractable.

```python
benzene = gto.M(atom=aromatic(1),basis='def2-svp',verbose=0,max_memory=480)
conventional = scf.RHF(benzene)
conventional.direct_scf = True
conventional.conv_tol = 1e-10
conventional.kernel()
assert conventional.converged
Dbenz = conventional.make_rdm1()
approx = scf.RHF(benzene).density_fit(auxbasis='def2-universal-jkfit')
approx.conv_tol = 1e-10
fixed = approx.energy_tot(dm=Dbenz)
approx.kernel(dm0=Dbenz)
assert approx.converged
delta_fixed = fixed-conventional.e_tot
relaxation = approx.e_tot-fixed
print('Conventional RHF (Eh)',conventional.e_tot)
print('Fixed-density fit error (microhartree)',1e6*delta_fixed)
print('Orbital relaxation (microhartree)',1e6*relaxation)
print('Total shift (microhartree)',1e6*(approx.e_tot-conventional.e_tot))
check(delta_fixed+relaxation,approx.e_tot-conventional.e_tot)
assert relaxation < 1e-7
```

```text
Conventional RHF (Eh) -230.53561557308458
Fixed-density fit error (microhartree) 115.6102409822779
Orbital relaxation (microhartree) -0.04066492920173914
Total shift (microhartree) 115.56957605307616
```

For this calculation the fitted determinant can lower its own energy by changing the orbitals. The sign of the total shift relative to conventional HF includes exchange and is not fixed by the Coulomb projection theorem. Compare shifts at identical basis, geometry and SCF tolerance before attributing a disagreement to density fitting.

## References and source code

- [Boys, 1950](https://doi.org/10.1098/rspa.1950.0036) motivates Gaussian integral methods. [McMurchie and Davidson, 1978](https://www.sciencedirect.com/science/article/pii/002199917890092X) develop higher-angular-momentum integral evaluation.
- [Sun, 2015](https://doi.org/10.1002/jcc.23981) describes libcint. Trace an actual request from [Mole.intor](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/gto/mole.py#L3549) to [the integral dispatcher](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/gto/moleintor.py#L41) and [shell blocks](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/gto/moleintor.py#L685).
- [Weigend, 2006](https://doi.org/10.1039/B515623H) discusses Coulomb fitting. See PySCF's [auxiliary basis construction](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/df/addons.py#L243) and [three-center integrals](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/df/incore.py#L40).
- [Dunning, 1989](https://doi.org/10.1063/1.456153) describes the correlation-consistent orbital basis family.

[Continue to P04 · Hartree–Fock and SCF](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P04-hartree-fock-scf.md) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path)

[Reading guide](../REFERENCES.md) · [BibTeX](../REFERENCES.bib)
