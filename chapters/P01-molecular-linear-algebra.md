# P01 · Molecular linear algebra in a nonorthogonal basis

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P01-molecular-linear-algebra.ipynb) · [Inside DFT](https://github.com/Dilawars9/inside-dft) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/P01-molecular-linear-algebra.ipynb)

**Why can ten electrons give a density matrix whose trace is not ten?** Start with the atomic orbitals of water. Recover a physical electron count, a Fock eigenproblem and a dipole moment. Then change the occupied orbitals of benzene without moving a single electron.

We use real orbitals throughout. The self-consistent field (SCF) solver supplies a reference matrix here. P04 builds that solver. Keep three different objects in mind as you read. A vector of coefficients describes **one orbital**, a density matrix describes **occupations and coherence**, and a matrix of operator integrals lets us **measure a property**.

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

## 1 · A coefficient vector is a function in disguise

Write a molecular orbital (MO) as $`\psi_i(\mathbf r)=\sum_\mu C_{\mu i}\chi_\mu(\mathbf r)`$ in a fixed atomic orbital (AO) basis. The product of two orbitals integrates to

```math
\langle\psi_i|\psi_j\rangle=\sum_{\mu\nu} C_{\mu i}^* S_{\mu\nu} C_{\nu j},
\qquad S_{\mu\nu}=\int\chi_\mu^*(\mathbf r)\chi_\nu(\mathbf r)\,d^3r .
```

$S$ is a Gram matrix. For any coefficients $v$, $`v^\dagger S v`$ is a squared norm and cannot be negative in exact arithmetic. Two individually normalized functions can have substantial overlap. Add them with opposite signs and their spatial cancellation can make the norm small.

Use a fixed bent H₂O geometry with the oxygen at the origin. The two O–H bonds have opposite y components. Predict which components of the molecular dipole must vanish. The cc-pVDZ basis contains polarization functions, so the calculation tests more than s orbitals.

```python
water = 'O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587'
mol = gto.M(atom=water, unit='Angstrom', basis='cc-pvdz', verbose=0)
S = mol.intor('int1e_ovlp')
ref = scf.RHF(mol).run(conv_tol=1e-12)
assert ref.converged
F = ref.get_fock()
C = ref.mo_coeff
D = ref.make_rdm1()
print('AO labels', mol.ao_labels()[:6])
print('Overlap of the first four AOs\n', S[:4,:4])
print('AO dimension', S.shape, ' electrons', mol.nelectron)
print('Euclidean and physical norm squared of the highest occupied MO')
i = mol.nelectron//2 - 1
# For a chain of 2+ matrices, multi_dot chooses the contraction order.
mm = np.linalg.multi_dot
print(C[:,i] @ C[:,i], mm([C[:,i], S, C[:,i]]))
check(mm([C.T, S, C]), np.eye(mol.nao))
```

```text
AO labels ['0 O 1s    ', '0 O 2s    ', '0 O 3s    ', '0 O 2px   ', '0 O 2py   ', '0 O 2pz   ']
Overlap of the first four AOs
 [[ 1.        -0.2140627  0.1943842  0.       ]
 [-0.2140627  1.         0.7086073  0.       ]
 [ 0.1943842  0.7086073  1.         0.       ]
 [ 0.         0.         0.         1.       ]]
AO dimension (24, 24)  electrons 10
Euclidean and physical norm squared of the highest occupied MO
0.6463616869096424 1.0000000000000013
```

## 2 · Why the overlap appears on the right

Project $`\hat f\psi_i=\epsilon_i\psi_i`$ onto each basis function. The left side becomes $`\sum_\nu F_{\mu\nu} C_{\nu i}`$ and the right side $`\epsilon_i\sum_\nu S_{\mu\nu} C_{\nu i}`$. Equivalently, varying $`c^\dagger F c-\epsilon(c^\dagger S c-1)`$ at fixed $F$ gives the same stationary equation.

```math
FC=SC\varepsilon,\qquad C^\dagger S C=I.
```

Multiplication by $S^{-1}$ looks tempting but $S^{-1}F$ is generally nonsymmetric in the Euclidean metric. A symmetric eigensolver applied to that product can silently return incorrect eigenvalues. Instead factor $S=U s U^T$ and form the symmetric Löwdin transform $X=U s^{-1/2}U^T$. For $C=XY$ the problem becomes

```math
X^T F X Y=Y\varepsilon,\qquad X^T S X=I .
```

In NumPy, multiplying a matrix by a one-dimensional array scales its **columns**. Inspect the residual of the original equation after transforming back. This tests eigenvectors as well as eigenvalues.

```python
s, U = eigh(S)
assert s[0] > 0
X = mm([(U / np.sqrt(s)), U.T])
eps, Y = eigh(mm([X.T, F, X]))
Cnew = mm([X, Y])
eps_direct, _ = eigh(F, S)
res = mm([F, Cnew]) - (mm([S, Cnew]))*eps
print('Condition number', s[-1]/s[0])
print('Frobenius norm of FC - SCe', np.linalg.norm(res))
print('Five occupied energies (Eh)', eps[:5])
check(mm([X.T, S, X]), np.eye(mol.nao))
check(eps, eps_direct)
check(res, 0)
```

```text
Condition number 108.39050774643749
Frobenius norm of FC - SCe 5.2224928844592925e-14
Five occupied energies (Eh) [-20.5505983  -1.3364222  -0.6987541  -0.5666431  -0.4931325]
```

## 3 · Density matrices and the trace of an observable

Let $`C_o`$ collect occupied spatial orbitals. A closed-shell determinant has two electrons in each of them. Its spin-summed density matrix is $`D=2C_o C_o^T`$. Expanding the square of the occupied orbitals gives

```math
n(\mathbf r)=\sum_{\mu\nu}D_{\mu\nu}\chi_\mu(\mathbf r)\chi_\nu(\mathbf r).
```

The matrix of the identity operator in this basis is $S$. For any spin-independent one-electron operator $O$,

```math
\langle O\rangle=2\sum_i^{\rm occ} C_i^T O C_i=\mathrm{Tr}(DO),
\qquad N=\mathrm{Tr}(DS).
```

An important algebraic check follows directly. Substituting $`C_o^T S C_o=I`$ into $DSD$ gives $2D$. The factor two belongs to the occupation convention. In a single spin block the corresponding relation is $`D_s S D_s=D_s`$ for integer occupations.

```python
occupied = C[:, ref.mo_occ > 0]
check(mm([2*occupied, occupied.T]), D)
check(mm([D, S, D]), 2*D)
print('Tr(D), Tr(DS)', np.trace(D), np.trace(mm([D, S])))
check(np.trace(mm([D, S])), mol.nelectron)
# Move the density to the orthonormal basis. An operator transforms differently.
Sroot = mm([(U*np.sqrt(s)), U.T])
Dorth = mm([Sroot, D, Sroot])
print('Occupations', np.linalg.eigvalsh(Dorth)[::-1])
check(np.trace(mm([Dorth, (mm([X.T, F, X]))])), np.trace(mm([D, F])))
```

```text
Tr(D), Tr(DS) 6.5243312508627325 10.000000000000012
Occupations [ 2.  2.  2.  2.  2.  0.  0.  0.  0.  0.  0.  0.  0.  0.  0. -0. -0. -0.
 -0. -0. -0. -0. -0. -0.]
```

## 4 · Measure the dipole of water two ways

The dipole includes positive nuclei and negative electrons. With origin $`\mathbf O`$, the vector of AO integrals is $`\mathbf r_{\mu\nu}=\langle\chi_\mu|\mathbf r-\mathbf O|\chi_\nu\rangle`$. PySCF stores the three components on axis 0.

```math
\boldsymbol\mu(\mathbf O)=\sum_A Z_A(\mathbf R_A-\mathbf O)
-\sum_{\mu\nu}D_{\nu\mu}\mathbf r_{\mu\nu}.
```

On translating the origin by $`\mathbf a`$, the dipole changes by $`-Q\mathbf a`$, where $`Q=\sum_A Z_A-N`$. Water is neutral. A sign or occupation error often reveals itself by a spurious origin dependence.

```python
def dipole(origin):
    with mol.with_common_origin(origin):
        r = mol.intor('int1e_r', comp=3)
    nuclear = np.einsum('i,ix->x', mol.atom_charges(), mol.atom_coords()-origin)
    electronic = -np.einsum('mn,xnm->x', D, r)
    return nuclear + electronic

mu = dipole(np.zeros(3))
check(mu, dipole(np.array([1.2,-0.5,3.])))
check(mu, ref.dip_moment(unit='AU',verbose=0))
check(mu[:2], 0, 1e-7)
print('Dipole in e bohr', mu)
print('Magnitude in debye', np.linalg.norm(mu)*2.541746473)
```

```text
Dipole in e bohr [-0.        -0.         0.8098547]
Magnitude in debye 2.058445340290589
```

**A real-space cross-check.** On a quadrature grid, integrate $`n_g`$ and $`\mathbf r_g n_g`$ directly. In `gm,mn,gn->g` the repeated AO indices m and n disappear and the point index g remains. The largest intermediate here is the array of basis values. For a large system, process slices of grid points and add their contributions.

```python
from pyscf import dft
for level in (0,1,3):
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    A = dft.numint.eval_ao(mol,grid.coords)
    n = np.einsum('gm,mn,gn->g', A,D,A, optimize=True)
    q = grid.weights*n
    mu_grid = mol.atom_charges() @ mol.atom_coords() - np.einsum('g,gx->x', q,grid.coords)
    print(f'level {level}  points {len(n):6d}  ΔN {q.sum()-10: .2e}  |Δμ| {np.linalg.norm(mu_grid-mu):.2e}')
check(mu_grid, mu, 2e-5)
```

```text
level 0  points   2328  ΔN  3.72e-03  |Δμ| 1.66e-03
level 1  points  10128  ΔN -4.96e-05  |Δμ| 4.95e-05
level 3  points  33704  ΔN  1.62e-07  |Δμ| 3.37e-07
```

## 5 · Reading a four-index contraction

The chemists' electron repulsion integral $`(\mu\nu|\lambda\eta)`$ is a Coulomb interaction between two AO products. Coulomb uses both free indices on one electron. Exchange places one free index on each electron.

```math
J_{\mu\nu}=\sum_{\lambda\eta}(\mu\nu|\lambda\eta)D_{\lambda\eta},
\qquad K_{\mu\nu}=\sum_{\lambda\eta}(\mu\lambda|\nu\eta)D_{\lambda\eta}.
```

For one entry of $K$, keep the first and third axes fixed. Writing out one literal loop is an effective way to debug the corresponding tensor contraction. P03 derives the integrals, and P04 explains where the half enters restricted exchange.

```python
eri = mol.intor('int2e', aosym='s1')
J = np.einsum('mnls,ls->mn', eri,D)
K = np.einsum('mlns,ls->mn', eri,D)
check(K[0,2], sum(eri[0,l,2,t]*D[l,t] for l in range(mol.nao) for t in range(mol.nao)))
check([J,K], ref.get_jk(dm=D))
check(ref.get_hcore()+J-0.5*K, F)
print('J[0,2], K[0,2]', J[0,2], K[0,2])
print('Full tensor (MiB)', eri.nbytes / 2**20)
```

```text
J[0,2], K[0,2] 2.6501723781638695 1.3550289378874565
Full tensor (MiB) 2.53125
```

## 6 · A nearly redundant diffuse function

Test canonical orthogonalization in a controlled basis. Add two diffuse s functions on oxygen with nearly equal exponents. Their difference becomes a short vector under the overlap metric. Record the smallest eigenvalue as the exponents approach one another.

For rectangular $`X=U_{\rm keep}s_{\rm keep}^{-1/2}`$ the retained columns still satisfy $X^T S X=I$. The correct eigenproblem residual is now projected onto the retained space. Deleting a vector changes the variational space, so a small eigenvalue alone does not establish an acceptable energy error.

```python
ratios = np.logspace(-1,-6,6)
small = []
for delta in ratios:
    extra = [[0,[.03,1.]], [0,[.03*(1+delta),1.]]]
    probe = gto.M(atom=water, basis={'O':gto.basis.load('cc-pvdz','O')+extra,
                                    'H':'cc-pvdz'}, verbose=0)
    Sp = probe.intor('int1e_ovlp')
    sp, Up = eigh(Sp)
    small.append(sp[0])
    print(f'fractional separation {delta:.0e}    minimum eigenvalue {sp[0]:.3e}')
keep = sp > 1e-8
Xp = Up[:,keep]/np.sqrt(sp[keep])
check(mm([Xp.T, Sp, Xp]), np.eye(keep.sum()), 1e-7)
print('AO count and retained rank', Sp.shape[0],keep.sum())
```

```text
fractional separation 1e-01    minimum eigenvalue 6.874e-04
fractional separation 1e-02    minimum eigenvalue 7.684e-06
fractional separation 1e-03    minimum eigenvalue 7.769e-08
fractional separation 1e-04    minimum eigenvalue 7.778e-10
fractional separation 1e-05    minimum eigenvalue 7.778e-12
fractional separation 1e-06    minimum eigenvalue 7.731e-14
AO count and retained rank 26 25
```

## 7 · Benzene and occupied-space invariance

Use an ideal planar ring with C–C distance 1.397 Å and radial C–H bonds of 1.08 Å. Mix the highest occupied orbital with another occupied orbital of different energy. If $`U_o^T U_o=I`$, the replacement $`C_o\rightarrow C_o U_o`$ leaves $D$ unchanged. In contrast, rotating an occupied orbital into an empty one changes the occupied subspace.

We measure the displacement in an orthonormal basis using the Frobenius norm. In this metric, the occupied–virtual rotation of one doubly occupied orbital gives $`2\sqrt{2}|\sin\theta|`$. Derive this by squaring the difference of two rank-one projectors.

```python
ring = [(atom,(r*np.cos(a),r*np.sin(a),0.))
        for atom,r in [('C',1.397),('H',2.477)]
        for a in np.arange(6)*np.pi/3]
benz = gto.M(atom=ring, basis='6-31g', verbose=0)
b = scf.RHF(benz).run(conv_tol=1e-10)
assert b.converged
Cb, Sb = b.mo_coeff, b.get_ovlp()
m = benz.nelectron//2
D0 = b.make_rdm1()
angles = np.linspace(0, np.pi/2, 61)
def change(theta, j):
    Ct = Cb[:,:m].copy()
    c, s = np.cos(theta), np.sin(theta)
    Ct[:,m-1] = c*Cb[:,m-1]+s*Cb[:,j]
    if j < m:
        Ct[:,j] = -s*Cb[:,m-1]+c*Cb[:,j]
    diff = mm([2*Ct, Ct.T])-D0
    return np.sqrt(max(0, np.trace(mm([diff, Sb, diff, Sb]))))
oo = np.array([change(a,m-3) for a in angles])
ov = np.array([change(a,m) for a in angles])
check(oo, 0)
check(ov, 2*np.sqrt(2)*np.sin(angles))
print('Largest occupied rotation error', oo.max())

fig = Figure(figsize=(10,3.4),layout='constrained')
left,right = fig.subplots(1,2)
left.loglog(ratios,small,'o-',color='#006781')
left.axhline(1e-8,ls='--',color='#b95820',label='Trial cutoff')
left.set(xlabel='Relative exponent separation',ylabel='Smallest overlap eigenvalue',title='Diffuse functions on water')
left.legend(frameon=False)
right.plot(np.degrees(angles),ov,color='#b95820',label='Occupied / virtual')
right.plot(np.degrees(angles),oo,color='#006781',label='Occupied / occupied')
right.set(xlabel='Rotation (degrees)',ylabel='Density matrix displacement',title='Benzene orbital rotations')
right.legend(frameon=False)
show(fig)
```

```text
Largest occupied rotation error 1.0743265133776846e-15
```

![Diffuse orbital conditioning on water and the effect of two kinds of benzene orbital rotation](figures/P01-molecular-linear-algebra-1.png)

## 8 · A derivative is a directional experiment

For a fixed quadrature and a simple exchange model $`E[n]=-C_x\sum_g w_g n_g^{4/3}`$, a small change in the entire function $n$ has first variation

```math
\left.\frac{d E[n+t u]}{dt}\right|_{t=0}
=\sum_g w_g \left(-\frac43 C_x n_g^{1/3}\right)u_g.
```

Choose $u$ proportional to the final water density, multiplied by a bounded function of z with its density-weighted mean removed. This preserves total charge. We vary a trial density here, without requiring it to be the density of an SCF determinant. A central difference should approach the analytical result quadratically until cancellation competes with truncation error.

```python
Cx = 0.75*(3/np.pi)**(1/3)
z = np.tanh(grid.coords[:,2])
u = n*(z - np.sum(q*z)/q.sum())
check(np.sum(grid.weights*u),0)
def exchange(v):
    return -Cx*np.sum(grid.weights*v*np.cbrt(v))
exact = np.sum(grid.weights*(-4*Cx/3)*np.cbrt(n)*u)
for step in [0.1,0.01,0.001,0.0001]:
    numerical = (exchange(n+step*u)-exchange(n-step*u))/(2*step)
    print(f'step {step:.0e}    derivative {numerical:.9f}    error {abs(numerical-exact):.2e}')
check(numerical,exact,2e-7)
```

```text
step 1e-01    derivative 0.526433310    error 3.43e-05
step 1e-02    derivative 0.526467303    error 3.43e-07
step 1e-03    derivative 0.526467642    error 3.42e-09
step 1e-04    derivative 0.526467646    error 4.15e-11
```

**Worked extension.** Can a charge-preserving perturbation change the dipole? The nuclear positions are fixed. Differentiate the electronic first moment to obtain $`-\sum_g w_g\mathbf r_g u_g`$. The sign of its z component follows from moving negative charge toward positive z. A zero integral of $u$ imposes no constraint on this first moment.

## 9 · Worked investigation — polarize the density without adding charge

The operator $z$ is unbounded, but the trial displacement uses a bounded function of the real-space coordinate. A small $t$ therefore keeps the perturbed grid density nonnegative. A reader might guess that the density rearrangement cannot alter the dipole because it leaves the integrated charge unchanged. Test that prediction with an actual perturbation.

For a normalized density weight, the z derivative is $`-N\,\mathrm{Cov}(r_z,\tanh r_z)`$. The covariance of a variable and an increasing function of that variable cannot be negative. The electronic response points toward negative z under our sign convention.

```python
def first_moment(v):
    return -np.einsum('g,g,gx->x', grid.weights,v,grid.coords)

delta = .01
nplus,nminus = n+delta*u,n-delta*u
assert nplus.min() > -1e-12 and nminus.min() > -1e-12
check(np.sum(grid.weights*(nplus-nminus)),0.)
derivative = (first_moment(nplus)-first_moment(nminus))/(2*delta)
print('Change of electronic dipole per unit perturbation', derivative)
check(derivative,first_moment(u),1e-9)
assert derivative[2] < 0
```

```text
Change of electronic dipole per unit perturbation [-0.        -0.        -3.9527056]
```

The x and y components cancel by symmetry. This constructed perturbation tests the charge and moment formulas. A physical polarizability would require differentiating a self-consistent solution with respect to a specified electric field.

## References and source code

- [Löwdin, 1950](https://doi.org/10.1063/1.1747632) gives the symmetric orthogonalization behind section 2. [SciPy's generalized Hermitian solver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html) specifies the metric and normalization used in our checks.
- [Helgaker, Jørgensen and Olsen, Molecular Electronic-Structure Theory](https://doi.org/10.1002/9781119019572) develops basis transformations, operators and orbital optimization.
- Follow PySCF from [generalized diagonalization](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py#L1408) to [density construction](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py#L879) and [Coulomb and exchange](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py#L987). The source links use a fixed snapshot so that line numbers remain meaningful.

[Continue to P02 · Electrons and correlation](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P02-electrons-and-correlation.md) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path)

[Reading guide](../REFERENCES.md) · [BibTeX](../REFERENCES.bib)
