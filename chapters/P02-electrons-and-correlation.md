# P02 · From the electronic Hamiltonian to a breaking bond

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P02-electrons-and-correlation.ipynb) · [Inside DFT](https://github.com/Dilawars9/inside-dft) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P02-electrons-and-correlation.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/P02-electrons-and-correlation.ipynb)

**What information is lost when one electron configuration stands for an entire wavefunction?** We will construct the full Hamiltonian of H₂ in a finite basis, measure spin contamination along a dissociation curve, and investigate charge redistribution in LiH. A second calculation will recover the energy from reduced density matrices alone.

H₂ makes it possible to inspect every determinant in a tiny basis. The production scan uses a larger orbital space. LiH introduces a core pair and an asymmetric bond, so symmetry no longer makes the answer obvious.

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

## 1 · Freeze nuclear positions, keep nuclear repulsion

The nonrelativistic Coulomb Hamiltonian contains nuclear and electronic kinetic energies, attractions between the two species and repulsions within each. In the clamped-nuclei electronic problem we hold the positions $`\mathbf R_A`$ fixed. The electronic Hamiltonian acts on electronic coordinates $`x_i=(\mathbf r_i,s_i)`$.

```math
\hat H_{\rm el}=\sum_i\underbrace{\left(-\frac12\nabla_i^2-
\sum_A\frac{Z_A}{|\mathbf r_i-\mathbf R_A|}\right)}_{\hat h(i)}
+\sum_{i\lt j}\frac{1}{r_{ij}},
\qquad E_{\rm tot}=E_{\rm el}+\sum_{A\lt B}\frac{Z_A Z_B}{R_{AB}} .
```

Nuclear repulsion is a constant when comparing electronic states at the same geometry. It changes when scanning a bond. For two protons it is $1/R$ in atomic units. Check this before examining any electronic energy. The internuclear separation in the input is in Å, while the coordinates returned below are in bohr.

```python
from pyscf import ao2mo, fci
from math import comb

def diatomic(left, R, basis, spin=0):
    return gto.M(atom=[(left,(0,0,0)),('H',(0,0,R))],
                 basis=basis, unit='Angstrom', spin=spin, verbose=0)

def rhf(mol):
    result = scf.RHF(mol).run(conv_tol=1e-11)
    assert result.converged
    return result

tiny = diatomic('H',0.74,'sto-3g')
ref = rhf(tiny)
Rbohr = np.linalg.norm(tiny.atom_coords()[1]-tiny.atom_coords()[0])
check(1/Rbohr, tiny.energy_nuc())
print('Separation (bohr)',Rbohr)
print('Electronic, nuclear, total (Eh)',ref.energy_elec()[0],tiny.energy_nuc(),ref.e_tot)
```

```text
Separation (bohr) 1.3983973321781458
Electronic, nuclear, total (Eh) -1.8318636464775067 0.7151043390810812 -1.1167593073964255
```

## 2 · Antisymmetry, exchange and spin

The minimum requirement for electrons is antisymmetry under exchange of **both** position and spin. For two orthonormal spin orbitals $a,b$,

```math
\Phi(x_1,x_2)=\frac{a(x_1)b(x_2)-b(x_1)a(x_2)}{\sqrt2}.
```

Swapping labels changes the sign. Identical columns make the determinant vanish. Expanding the four terms in the squared amplitude gives two direct contributions and two exchange contributions. The normalization cancels their factor of two. For occupied spin orbitals the Slater–Condon diagonal rule is

```math
E_{\rm el}=\sum_i h_{ii}+\frac12\sum_{ij}
\left[(ii|jj)-(ij|ji)\right].
```

Each exchange integral carries a same-spin selection rule from the spin inner products. With a single doubly occupied spatial orbital $g$, its two self terms cancel exactly and opposite spins leave $`E_{\rm el}=2h_{gg}+(gg|gg)`$. This is already an antisymmetric state. Electron correlation beyond this determinant will change its energy.

Transform AO operators into the orthonormal spatial MO basis. Every orbital index of a two-electron integral needs its own coefficient transformation.

```python
def mo_integrals(mf):
    C = mf.mo_coeff
    h = np.linalg.multi_dot([C.T,mf.get_hcore(),C])
    m = C.shape[1]
    g = ao2mo.restore(1,ao2mo.kernel(mf.mol,C),m)
    return h,g

h,g = mo_integrals(ref)
print('One-electron integrals\n', h)
print('Direct and exchange between g and u (Eh)',g[0,0,1,1],g[0,1,1,0])
check(2*h[0,0]+g[0,0,0,0]+tiny.energy_nuc(),ref.e_tot)
```

```text
One-electron integrals
 [[-1.2533098  0.       ]
 [ 0.        -0.4750688]]
Direct and exchange between g and u (Eh) 0.6637114013508132 0.18121046201519675
```

## 3 · Construct every matrix element in the two-electron sector

Let $`a^\dagger_{p s}`$ create an electron in spatial orbital $p$ with spin $s$ and $`a_{q s}`$ annihilate one. The anticommutator $`\{a_i,a_j^\dagger\}=\delta_{ij}`$ enforces exclusion and fixes the signs when reordering operators.

```math
\hat H=\sum_{pq s}h_{pq}a^\dagger_{p s}a_{q s}
+\frac12\sum_{pqrs}\sum_{\alpha'\beta'}(pq|rs)
a^\dagger_{p\alpha'}a^\dagger_{r\beta'}a_{s\beta'}a_{q\alpha'} .
```

Here the primed labels independently run over both spins. Use a fixed ordering $`|p,q\rangle=a^\dagger_{p\alpha}a^\dagger_{q\beta}|0\rangle`$. Sandwich the Hamiltonian between two such determinants. Moving the alpha electron leaves a beta overlap $`\delta_{qs}`$. The beta term gives $`\delta_{pr}`$. The two orderings of the unlike-spin Coulomb term cancel the one-half.

```math
\langle p,q|\hat H_{\rm el}|r,s\rangle
=h_{pr}\delta_{qs}+h_{qs}\delta_{pr}+(pr|qs).
```

With $m$ spatial orbitals the $`M_S=0`$ sector has $m^2$ determinants. It contains singlet and triplet states. A spin projection alone does not specify total spin. Use an independent PySCF full configuration interaction (FCI) solver to test the lowest eigenvalue.

```python
def two_electron_matrix(h,g):
    I = np.eye(len(h))
    H = (np.einsum('pr,qs->pqrs',h,I) + np.einsum('qs,pr->pqrs',h,I)
         + g.transpose(0,2,1,3))
    return H.reshape(len(h)**2,len(h)**2)

H = two_electron_matrix(h,g)
check(H,H.T)
E,V = eigh(H)
E += tiny.energy_nuc()
print('Order (g,g), (g,u), (u,g), (u,u)\n',H)
print('Total energies',E)
print('Ground-state amplitudes',V[:,0])
solver = fci.direct_spin1.FCI()
E0,ci = solver.kernel(h,g,2,(1,1),ecore=tiny.energy_nuc())
check(E[0],E0)
check(abs(np.vdot(V[:,0],ci.ravel())),1)
print('Energy recovered beyond RHF (Eh)',E0-ref.e_tot)
```

```text
Order (g,g), (g,u), (u,g), (u,u)
 [[-1.8318636 -0.        -0.         0.1812105]
 [-0.        -1.0646672  0.1812105  0.       ]
 [-0.         0.1812105 -1.0646672  0.       ]
 [ 0.1812105  0.         0.        -0.2524862]]
Total energies [-1.1372838 -0.5307734 -0.1683524  0.4831427]
Ground-state amplitudes [ 0.9936468  0.         0.        -0.1125439]
Energy recovered beyond RHF (Eh) -0.020524527092076417
```

**Why does a double substitution matter?** At this symmetric geometry the single substitutions have opposite spatial parity to the ground state. The matrix element connecting $g^2$ and $u^2$ is $(gu|gu)$. This is allowed by the two-body interaction. Diagonalize the even block alone. For diagonal entries $a,d$ and coupling $b$ the lower eigenvalue is $`(a+d)/2-\sqrt{(a-d)^2/4+b^2}`$. As the gap shrinks, perturbation theory in $b/(d-a)$ becomes unreliable.

```python
a,d,b = H[0,0],H[3,3],H[0,3]
lower = (a+d)/2 - np.hypot((a-d)/2,b)
check(lower+tiny.energy_nuc(),E0)
print('Coupling and diagonal gap',b,d-a)
print('Second-order shift',-b*b/(d-a),' exact shift',lower-a)
```

```text
Coupling and diagonal gap 0.18121046201519675 1.5793774534236107
Second-order shift -0.020791250041324778  exact shift -0.02052452709207664
```

## 4 · Reduced density matrices recover the energy

In coordinate language the one-particle matrix is obtained by integrating out $N-1$ electrons. Its diagonal, summed over spin, is the number density. A two-body operator also needs the pair matrix. In the spin-traced convention used by [PySCF](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/direct_spin1.py#L365),

```math
\gamma_{pq}=\sum_s\langle a^\dagger_{qs}a_{ps}\rangle,\quad
\Gamma_{pqrs}=\sum_{uv}\langle a^\dagger_{pu}a^\dagger_{rv}a_{sv}a_{qu}\rangle,
```

```math
E_{\rm el}=\sum_{pq} h_{pq}\gamma_{qp}+
\frac12\sum_{pqrs}(pq|rs)\Gamma_{pqrs}.
```

The trace counts $N$ particles or $N(N-1)$ ordered pairs. We can also contract the two-index CI coefficient array $W$ directly. Summing over the spectator orbital of each spin gives $`\gamma=W W^T+W^T W`$ for real amplitudes. This compact expression is specific to the one-alpha, one-beta sector.

```python
def occupations(h,g,ci,ne,energy):
    nmo = len(h)
    one,two = fci.direct_spin1.make_rdm12(ci,nmo,ne)
    N = sum(ne)
    check(np.trace(one),N,1e-8)
    check(np.einsum('pprr',two),N*(N-1),1e-7)
    check(np.einsum('pqrr->pq',two),(N-1)*one.T,1e-7)
    e = np.einsum('pq,qp',h,one)+.5*np.einsum('pqrs,pqrs',g,two)
    check(e,energy,1e-7)
    return np.linalg.eigvalsh(one)[::-1],one

occ,gamma = occupations(h,g,ci,(1,1),E0-tiny.energy_nuc())
W = V[:,0].reshape(2,2)
check(gamma,W.dot(W.T)+W.T.dot(W))
print('Spin-summed natural occupations',occ)
```

```text
Spin-summed natural occupations [1.9746677 0.0253323]
```

## 5 · Stretch H₂ in a larger basis

At large separation let $`g\simeq(A+B)/\sqrt2`$ and $`u\simeq(A-B)/\sqrt2`$. The spatial product $g(1)g(2)$ contains $AA$, $BB$, $AB$ and $BA$. The difference $g^2-u^2$ cancels the ionic $AA$ and $BB$ terms. A single restricted determinant cannot change their relative weights.

Unrestricted Hartree–Fock (UHF) lets the two spins occupy different spatial orbitals. Seed opposite ends of the molecule with normalized AO combinations to give a symmetry-broken solution a chance to emerge. A spin-pure singlet must have $`\langle S^2\rangle=0`$. Monitor this together with the two largest natural occupations. Restricting the spin projection to zero alone allows spin contamination.

```python
def stretch(R):
    mol = diatomic('H',R,'cc-pvdz')
    mf = rhf(mol)
    S = mf.get_ovlp()
    starts = mol.aoslice_by_atom()[:,2]
    guesses = []
    for j in starts:
        v = np.eye(mol.nao)[j]
        guesses.append(np.outer(v,v)/S[j,j])
    u = scf.UHF(mol)
    u.conv_tol = 1e-10
    u.kernel(dm0=np.array(guesses))
    assert u.converged
    h,g = mo_integrals(mf)
    vals,vec = eigh(two_electron_matrix(h,g),subset_by_index=[0,0])
    W = vec[:,0].reshape(h.shape)
    natural = np.linalg.eigvalsh(W.dot(W.T)+W.T.dot(W))[::-1]
    total = vals[0]+mol.energy_nuc()
    assert total <= u.e_tot+1e-7 and u.e_tot <= mf.e_tot+1e-7
    return R,mf.e_tot,u.e_tot,total,u.spin_square()[0],*natural[:2]

scan = np.array([stretch(r) for r in [.6,.74,.9,1.,1.1,1.2,1.4,1.6,2.,2.5,3.,4.]])
print(' R/Å      RHF           UHF           FCI          S²(UHF)    n1      n2')
for r,er,eu,ef,s2,n1,n2 in scan:
    print(f'{r:4.2f}  {er: .8f}   {eu: .8f}   {ef: .8f}     {s2:.5f}   {n1:.4f}  {n2:.4f}')
```

```text
 R/Å      RHF           UHF           FCI          S²(UHF)    n1      n2
0.60  -1.10689248   -1.10689248   -1.13917329     0.00000   1.9734  0.0132
0.74  -1.12870009   -1.12870009   -1.16337449     0.00000   1.9665  0.0204
0.90  -1.11639130   -1.11639130   -1.15408171     0.00000   1.9547  0.0334
1.00  -1.10015376   -1.10015376   -1.14007348     0.00000   1.9442  0.0450
1.10  -1.08117078   -1.08117078   -1.12373524     0.00000   1.9303  0.0602
1.20  -1.06111200   -1.06111200   -1.10685519     0.00000   1.9121  0.0797
1.40  -1.02119684   -1.03052586   -1.07527054     0.43682   1.8597  0.1347
1.60  -0.98409679   -1.01484310   -1.04946445     0.68991   1.7819  0.2147
2.00  -0.92190859   -1.00278393   -1.01759411     0.90423   1.5661  0.4330
2.50  -0.86533012   -0.99936239   -1.00312925     0.97770   1.3075  0.6924
3.00  -0.82644784   -0.99872113   -0.99955062     0.99488   1.1501  0.8499
4.00  -0.78219821   -0.99856970   -0.99860619     0.99976   1.0318  0.9682
```

Inspect the same bond lengths on both panels. The occupation curves refer to FCI, while the orange spin curve comes from UHF. Only the two leading occupations are plotted.

```python
fig = Figure(figsize=(10,3.4),layout='constrained')
ax,occ_ax = fig.subplots(1,2)
for j,label,color in [(1,'RHF','#c95620'),(2,'UHF','#006985'),(3,'FCI','#227a4e')]:
    ax.plot(scan[:,0],scan[:,j],'o-',ms=4,label=label,color=color)
for j,label,color in [(5,'First occupation','#006985'),(6,'Second occupation','#227a4e'),(4,'UHF ⟨S²⟩','#c95620')]:
    occ_ax.plot(scan[:,0],scan[:,j],'o-',ms=4,label=label,color=color)
for a in (ax,occ_ax):
    a.set_xlabel('H–H distance (Å)')
    a.legend(frameon=False,fontsize=9)
ax.set(ylabel='Total energy (Eh)',title='H₂ / cc-pVDZ')
occ_ax.set(ylabel='Dimensionless',title='How the wavefunctions change')
show(fig)
```

![H₂ dissociation energies, natural occupations and unrestricted spin contamination](figures/P02-electrons-and-correlation-1.png)

**Read the two panels together.** UHF lowers the energy at long bond lengths by allowing spatial separation of the spins. The growing spin expectation exposes the cost. The spin-adapted singlet picture requires two comparable occupations near dissociation. FCI here is exact within the chosen finite orbital basis and Hamiltonian. Residual errors from basis incompleteness remain.

## 6 · Beyond two electrons — charge redistribution in LiH

For $`N_\alpha,N_\beta`$ the number of determinants is $`\binom{m}{N_\alpha}\binom{m}{N_\beta}`$. The four-electron LiH case is manageable in 6-31G. Keep all electrons and use the iterative FCI solver. Evaluate the dipole along the bond relative to the Li nucleus. Its value divided by the distance would equal the magnitude of the transferred charge for two opposite point charges. Molecular polarization also contributes, so the ratio is only a diagnostic.

Transform the correlated one-body matrix back to AO coordinates with $`D=C\gamma C^T`$. Occupations are eigenvalues in the orthonormal MO basis. Identify the core pair and track the valence occupations separately.

```python
def lih(R):
    mol = diatomic('Li',R,'6-31g')
    mf = rhf(mol)
    h,g = mo_integrals(mf)
    ci_solver = fci.direct_spin1.FCI()
    ci_solver.conv_tol = 1e-11
    val,vec = ci_solver.kernel(h,g,mol.nao,mol.nelec)
    assert ci_solver.converged
    pop,one = occupations(h,g,vec,mol.nelec,val)
    dao = np.linalg.multi_dot([mf.mo_coeff,one,mf.mo_coeff.T])
    check(np.einsum('ij,ji',dao,mf.get_ovlp()),4,1e-7)
    z = mol.intor('int1e_r',comp=3)[2]
    L = mol.atom_coords()[1,2]
    mu = L-np.einsum('ij,ji',dao,z)
    return comb(mol.nao,2)**2, val+mol.energy_nuc(), pop[:3], mu,abs(mu/L)

print('R/Å   determinants   E(FCI)        occupations 1–3             μz/e bohr   |μz/R|')
for R in [1.3,1.6,2.,3.,4.,5.]:
    nd,energy,pop,mu,ratio = lih(R)
    print(f'{R:3.1f}  {nd:8d}   {energy: .8f}    {pop.round(4)}  {mu: .5f}  {ratio:.5f}')
```

```text
R/Å   determinants   E(FCI)        occupations 1–3             μz/e bohr   |μz/R|
1.3      3025   -7.97766936    [1.9999 1.9642 0.0315]  -2.00679  0.81688
```

```text
1.6      3025   -7.99835837    [1.9999 1.9562 0.0396]  -2.16769  0.71693
2.0      3025   -7.99146924    [1.9999 1.9311 0.065 ]  -2.35232  0.62240
3.0      3025   -7.94978625    [1.9999 1.7273 0.2714]  -1.95137  0.34421
```

```text
4.0      3025   -7.93294142    [1.9999 1.3202 0.6796]  -0.50103  0.06628
```

```text
5.0      3025   -7.93025359    [1.9999 1.1075 0.8924]  -0.06713  0.00710
```

**Worked comparison.** For LiH, one occupation stays close to two even at large separation. This is the compact core. The next two approach one as the valence electrons become associated with separate fragments. Inspect the values of $`|\mu_z/R|`$ before assigning a permanent ionic charge. A full unit of separated charge would make this ratio approach one. Near-neutral fragments need not sustain that behavior.

**Scaling exercise.** Repeat the determinant count on paper with 30 spatial orbitals and five electrons of each spin. The answer is $142506^2$ determinants. Even a single real double-precision coefficient per determinant would occupy roughly 162 GB. This explains why we explicitly built the matrix only for two electrons and used a different solver for LiH.

## 7 · Worked investigation — how much of the wavefunction can one pair describe?

For the two-electron $`M_S=0`$ sector, the amplitudes form a matrix $W$ whose singular values give a decomposition into alpha and beta orbital pairs. Normalize $W$ to unit Frobenius norm. The best rank-one product captures squared overlap $`s_1^2`$, the largest squared singular value. This follows by maximizing $|u^T W v|$ over unit vectors $u,v$.

Recompute the cc-pVDZ ground state at two distances. For a real, spatially symmetric singlet, the natural occupations are twice the squared singular values. This gives an independent way to recover the best product overlap from the earlier plot.

```python
for R in [.74,4.]:
    model = rhf(diatomic('H',R,'cc-pvdz'))
    h2,g2 = mo_integrals(model)
    _,vectors = eigh(two_electron_matrix(h2,g2),subset_by_index=[0,0])
    coeff = vectors[:,0].reshape(h2.shape)
    check(coeff,coeff.T,1e-7)
    s = np.linalg.svd(coeff,compute_uv=False)
    check(np.sum(s**2),1.)
    n1 = scan[np.isclose(scan[:,0],R),5].item()
    check(2*s[0]**2,n1,1e-8)
    print(f'R = {R:.2f} Å    best product weight {s[0]**2:.6f}    outside it {1-s[0]**2:.6f}')
```

```text
R = 0.74 Å    best product weight 0.983239    outside it 0.016761
R = 4.00 Å    best product weight 0.515889    outside it 0.484111
```

Near equilibrium one pair carries most of the norm. At 4 Å its weight is close to one half. Even optimizing the orbitals of a single product cannot repair the missing second large amplitude. A near-correct dissociation energy alone would miss that distinction.

## References and implementation

- [Helgaker, Jørgensen and Olsen, Molecular Electronic-Structure Theory](https://doi.org/10.1002/9781119019572) develops Slater determinants, second quantization, density matrices and configuration interaction.
- [PySCF FCI API](https://pyscf.org/pyscf_api_docs/pyscf.fci.html) describes the spin sectors and solver interfaces. Compare [the determinant solver](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/direct_spin1.py#L267) with [its RDM conventions](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/direct_spin1.py#L365).
- [PySCF's spin expectation](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/uhf.py#L441) evaluates the occupied alpha–beta overlaps used to diagnose spin contamination. [The SCF guide](https://pyscf.org/user/scf.html) discusses starting guesses and stability.

[Continue to P03 · Gaussian integrals](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P03-gaussian-integrals.md) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path)

[Reading guide](../REFERENCES.md) · [BibTeX](../REFERENCES.bib)
