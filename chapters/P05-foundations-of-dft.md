# P05 · From a density variational principle to practical DFT

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P05-foundations-of-dft.ipynb) · [Inside DFT](https://github.com/Dilawars9/inside-dft) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P05-foundations-of-dft.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/P05-foundations-of-dft.ipynb)

**What can a density determine, and what does an approximate calculation actually recover?** Use the one-electron hydrogen atom as an exact cancellation test, H₂⁺ as a charge-sharing experiment, water to separate quadrature from approximation, and the three charge states of fluorine to compare a total-energy gap with an orbital gap.

Read sections 1–4 for the variational argument. Then make predictions before running the four molecular and atomic experiments. The distinction between a universal functional, its approximation, a finite basis and a numerical integral matters throughout.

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

## 1 · Why three spatial variables can be enough

Integrating the squared wavefunction over all spin variables and over the coordinates of all but one electron gives a nonnegative number density $`n(\mathbf r)`$ with integral $N$. In a local external potential, its coupling to the electrons is exactly $`\int v(\mathbf r)n(\mathbf r)d^3r`$. Kinetic energy and pair repulsion still have to be determined.

A starting approximation is the uniform Fermi gas. Fill momentum states inside a sphere, with two spin projections and one state per volume $`(2\pi)^3`$ of phase space in atomic units. Integrating $1$ and $k^2/2$ over the sphere gives

```math
n=\frac{k_F^3}{3\pi^2},\qquad
t=\frac{k_F^5}{10\pi^2},\qquad
T_{\rm TF}[n]=\frac{3}{10}(3\pi^2)^{2/3}\int n^{5/3}\,d^3r .
```

The Thomas–Fermi expression applies this **unpolarized** local kinetic model at each position. A sharp density variation contains information that this local model misses. We will integrate it for water and compare with the occupied-orbital kinetic energy at exactly the same density.

### A uniqueness argument

Fix the electron interaction and particle number. In the elementary nondegenerate Hohenberg–Kohn proof, assume two potentials $v,v'$ give the same density but distinct ground states. The strict variational inequalities are

```math
E_v\lt E_{v'}+\int(v-v')n\,d^3r,\qquad
E_{v'}\lt E_v+\int(v'-v)n\,d^3r.
```

Adding them gives a contradiction. A shared ground state requires separate consideration. For ordinary local scalar potentials, subtracting the two Schrödinger equations on the support of the wavefunction leaves only an additive constant under the usual uniqueness conditions. Degenerate ground states require a more careful formulation. This argument does not provide a practical approximation for the energy.

## 2 · The constrained search and the reference system

Group all normalized antisymmetric wavefunctions with the same density. Minimize within a group first, then search over densities.

```math
F[n]=\min_{\Psi\to n}\langle\Psi|\hat T+\hat V_{ee}|\Psi\rangle,
\qquad E_v=\min_{n\to N}\left(F[n]+\int vn\,d^3r\right).
```

The admissible set is important. **N-representable** means that an allowed state has the specified density. **Ground-state v-representable** means it comes from a ground state of some allowed external potential. The constrained search makes the first condition central. For ensembles the inner minimization can instead range over density operators.

Introduce a noninteracting kinetic functional $`T_s[n]`$ by minimizing the kinetic energy over noninteracting reference states producing $n$. Use fractional occupations where the ensemble construction requires them. Define

```math
E_H[n]=\frac12\iint\frac{n(\mathbf r)n(\mathbf r')}{|\mathbf r-\mathbf r'|}\,d^3r\,d^3r',
\qquad
E_{xc}[n]=F[n]-T_s[n]-E_H[n].
```

Correlation includes a **kinetic** contribution because the interacting and reference kinetic energies can differ even when the densities agree. The total energy at fixed nuclei includes $`E_{\rm nuc}`$ in addition to the electronic minimum.

### Where the exchange–correlation hole enters

For a state with a fixed number of electrons $N$, let $`P(\mathbf r,\mathbf r')`$ count ordered electron pairs. Fix one electron at a point where $`n(\mathbf r)\gt 0`$. Divide the pair density by $`n(\mathbf r)`$ to obtain the conditional density of the remaining electrons. Subtracting the full density gives the exchange–correlation hole,

```math
h_{xc}(\mathbf r,\mathbf r')=P(\mathbf r,\mathbf r')/n(\mathbf r)-n(\mathbf r'),
\qquad \int h_{xc}(\mathbf r,\mathbf r')\,d^3r'=-1 .
```

The conditional density integrates to $N-1$. Its difference from $n$ integrates to $-1$. The physical hole yields the interaction correction. For the full XC energy introduce $`F_\lambda[n]`$ by replacing $`\hat V_{ee}`$ with $`\lambda\hat V_{ee}`$ in the constrained search. Along the density-preserving path the energy derivative is the interaction expectation at that coupling. Integrating from zero to one gives the adiabatic connection,

```math
E_{xc}[n]=\int_0^1\left(\langle\hat V_{ee}\rangle_{\lambda,n}-E_H[n]\right)d\lambda .
```

Thus the coupling-constant averaged hole carries the kinetic correction as well. For one electron the pair density vanishes at every coupling. Predict the required XC energy before continuing.

## 3 · Derive the Kohn–Sham operator

Vary the two densities in the Hartree expression. Symmetry under swapping the two positions cancels its one-half. If the XC approximation is local, $`E_{xc}=\int e(n)d^3r`$ gives $`v_{xc}=de/dn`$. For a GGA let $`\sigma=\nabla n\cdot\nabla n`$.

```math
\delta E_{xc}=\int\left(e_n\delta n+2e_\sigma\nabla n\cdot\nabla\delta n\right)d^3r,
\quad v_{xc}=e_n-\nabla\cdot(2e_\sigma\nabla n).
```

The last equality follows by integration by parts for variations with vanishing boundary term. Now set $`n=\sum_i f_i|\phi_i|^2`$. Varying the orbital energy under orthonormality constraints and diagonalizing the Hermitian multiplier matrix yields the canonical equations for a multiplicative potential,

```math
\left[-\frac12\nabla^2+v_{\rm ext}(\mathbf r)+
\int\frac{n(\mathbf r')}{|\mathbf r-\mathbf r'|}d^3r'+v_{xc}(\mathbf r)\right]\phi_i
=\epsilon_i\phi_i .
```

To see where the density enters, take one real orbital variation $`\delta\phi_i`$. Then $`\delta n=2f_i\phi_i\delta\phi_i`$. The kinetic variation is $`2f_i\langle\delta\phi_i|-\nabla^2/2|\phi_i\rangle`$ by Hermiticity. All three potential terms combine into $`2f_i\langle\delta\phi_i|v_{\rm eff}|\phi_i\rangle`$. The factor $`2f_i`$ cancels for equally occupied orbitals against the corresponding orthonormality multipliers. This is the same constrained variation used in P04 with a different operator.

In a finite basis this is $`FC=SC\varepsilon`$. A generalized Kohn–Sham formulation can include orbital-dependent operators such as nonlocal exchange. For PBE0 the exact-exchange part is a nonlocal matrix in addition to the semilocal terms. The orbital energies therefore have to be interpreted with the operator in mind.

| Ingredients | Example | Extra computational requirement |
|---|---|---|
| Density | LDA | Values on a grid |
| Density and gradient | PBE | First derivatives of basis functions |
| Kinetic energy density as well | SCAN | Orbital gradient products |
| Nonlocal exact exchange | PBE0 | Exchange matrix |
| Unoccupied orbitals in a perturbative term | Double hybrids | Additional correlation calculation |

## 4 · Compute three kinetic energies on the same water density

For a real, doubly occupied single spatial orbital, substituting $`\phi=\sqrt{n/2}`$ into the kinetic integral yields the von Weizsäcker expression $`T_W=\int |\nabla n|^2/(8n)`$. In a many-orbital system the Cauchy–Schwarz inequality bounds it by the orbital kinetic energy. No comparable universal ordering is assumed here for Thomas–Fermi.

Use the same occupied orbitals for every grid. To isolate the quadrature error, compare the numerical integral of $`\tau`$ with the analytical kinetic matrix trace. The low-density mask removes far-tail divisions by very small numbers.

```python
from pyscf import dft
water = gto.M(atom='O 0 0 0; H 0 -.757 .587; H 0 .757 .587',
              basis='cc-pvdz',verbose=0)
ks = dft.RKS(water)
ks.xc = 'PBE'
ks.grids.level = 3
ks.conv_tol = 1e-12
ks.conv_tol_grad = 1e-8
ks.kernel()
assert ks.converged
D = ks.make_rdm1()
kinetic = np.einsum('ij,ji',D,water.intor('int1e_kin'))
CF = 0.3*(3*np.pi**2)**(2/3)
print('Orbital kinetic energy (Eh)',kinetic)
print('Grid    electrons        integral tau        TF            W')
for level in [0,1,2,3]:
    grid = dft.gen_grid.Grids(water)
    grid.level = level
    grid.build()
    ao = dft.numint.eval_ao(water,grid.coords,deriv=1)
    rho = dft.numint.eval_rho(water,ao,D,xctype='MGGA',with_lapl=False)
    valid = rho[0]>1e-14
    n,dx,dy,dz,tau = rho[:,valid]
    w = grid.weights[valid]
    Tgrid = np.sum(w*tau)
    TW = np.sum(w*(dx**2+dy**2+dz**2)/(8*n))
    TTF = CF*np.sum(w*n**(5/3))
    print(f'{level:3d}   {np.sum(w*n):12.8f}    {Tgrid:13.8f}   {TTF:11.6f}   {TW:11.6f}')
check(Tgrid,kinetic,1e-4)
assert TW <= Tgrid + 1e-7
```

```text
Orbital kinetic energy (Eh) 76.01363382441846
Grid    electrons        integral tau        TF            W
  0    10.00385096      75.57032197     69.100927     57.109489
  1     9.99995102      76.01389809     69.095483     57.580283
  2     9.99999885      76.01364655     69.095618     57.579998
```

```text
  3    10.00000016      76.01363871     69.095629     57.579981
```

The residual $`T_s-T_W`$ for this determinant reflects orbital structure. Grid refinement can improve the numerical integration of a fixed approximate expression. It cannot supply the shape information absent from a local kinetic approximation.

### A second route to the total energy

For this pure GGA, summing the occupied eigenvalues gives $`\mathrm{Tr}(Dh)+2E_H+\mathrm{Tr}(D V^{xc})`$. To undo the double counting, subtract $`E_H`$ and the potential expectation, add back $`E_{xc}`$ and finally add nuclear repulsion. Use the same integration grid as the SCF calculation.

```python
_,Exc,Vxc = ks._numint.nr_rks(water,ks.grids,ks.xc,D)
EH = .5*np.sum(D*ks.get_j(dm=D))
# Rebuild F at the final D. Stored energies can come from the preceding iteration.
F = ks.get_fock(dm=D)
sum_eps = np.sum(D*F)
stored = np.dot(ks.mo_occ,ks.mo_energy)
print('Stored eigenvalue sum minus Tr(DF)',stored-sum_eps)
check(stored,sum_eps,5e-6)
rebuilt = sum_eps - EH - np.sum(D*Vxc) + Exc + water.energy_nuc()
print('Occupied eigenvalue sum',sum_eps)
print('Corrected total and SCF total',rebuilt,ks.e_tot)
check(rebuilt,ks.e_tot,1e-8)
```

```text
Stored eigenvalue sum minus Tr(DF) -3.677035920190974e-08
Occupied eigenvalue sum -41.25546560103005
Corrected total and SCF total -76.33345762425901 -76.33345762425898
```

## 5 · Hydrogen and exact self-interaction cancellation

One electron has no partner. $`E_H+E_{xc}=0`$ must hold at integer occupation. Compute the lowest eigenstate of the one-electron Hamiltonian in aug-cc-pVTZ. Holding that orbital fixed keeps finite-basis error separate from the failure to cancel self-interaction. Work with a spin-up density and an empty spin-down block.

For fractional occupation $q$ let $`D_\alpha=qcc^T`$. Then $`E_H(q)=q^2 E_H(1)`$. The exact zero-to-one ensemble in the given potential has energy $q E(1)$. Compare both the residual relative to the one-electron reference and the bowing relative to each approximation's own endpoints.

```python
H = gto.M(atom='H 0 0 0',basis='aug-cc-pvtz',spin=1,verbose=0)
def one_electron(mol,level=3):
    h = mol.intor('int1e_kin')+mol.intor('int1e_nuc')
    e,C = eigh(h,mol.intor('int1e_ovlp'))
    grid = dft.gen_grid.Grids(mol)
    grid.level = level
    grid.build()
    return h,e,C,grid

def fixed_energy(mol,h,grid,c,q,xc):
    d = q*np.outer(c,c)
    spins = np.stack([d,np.zeros_like(d)])
    J,K = scf.hf.get_jk(mol,d)
    EH = .5*np.sum(d*J)
    exact_x = -.5*np.sum(d*K)
    check(EH+exact_x,0,1e-10)
    if xc == 'HF' or q == 0:
        Egrid,hyb = 0.,1.
    else:
        ni = dft.numint.NumInt()
        count,Egrid,_ = ni.nr_uks(mol,grid,xc,spins)
        check(count,[q,0],2e-5)
        hyb = dft.libxc.hybrid_coeff(xc)
    return np.sum(d*h)+EH+Egrid+hyb*exact_x, EH, Egrid+hyb*exact_x

h,e,C,grid = one_electron(H)
print('Hydrogen one-body eigenvalue (Eh)',e[0],'  basis error relative to −0.5',e[0]+.5)
qvals = np.linspace(0,1,11)
curves = {}
for name in ['HF','LDA_X,LDA_C_VWN','PBE','PBE0']:
    vals = np.array([fixed_energy(H,h,grid,C[:,0],q,name) for q in qvals])
    energy,EH,Exc = vals[-1]
    curves[name] = vals[:,0]-qvals*energy
    print(f'{name:17s}  EH {EH:.8f}  Exc {Exc:.8f}  sum {EH+Exc:+.8f}  bowing(½) {curves[name][5]:+.8f}')
check(curves['HF'],0)
```

```text
Hydrogen one-body eigenvalue (Eh) -0.4998211760239595   basis error relative to −0.5 0.0001788239760405208
HF                 EH 0.31229206  Exc -0.31229206  sum -0.00000000  bowing(½) +0.00000000
LDA_X,LDA_C_VWN    EH 0.31229206  Exc -0.29000153  sum +0.02229053  bowing(½) -0.04934734
PBE                EH 0.31229206  Exc -0.31173467  sum +0.00055739  bowing(½) -0.05103406
```

```text
PBE0               EH 0.31229206  Exc -0.31336934  sum -0.00107728  bowing(½) -0.03800590
```

The HF label here denotes exact exchange for this single occupied spin orbital. It cancels self-repulsion for any $q$ in this fixed-orbital expression. An approximate endpoint can be close to the correct value while the curve still bends significantly between endpoints. The calculation tests a specified density path. A fully relaxed fractional-occupation calculation would allow the orbital to change as well.

## 6 · H₂⁺ — convert fractional charge into a bond problem

For the one-electron molecular ion, diagonalization of $h$ gives bonding $g$ and antibonding $u$ orbitals. Build $`L=(g+u)/\sqrt2`$, a state localized on one side at long distance. The sign selects a side in this symmetric system. The exact one-body penalty for localization is $`(\epsilon_u-\epsilon_g)/2`$. Nuclear repulsion cancels at fixed distance.

Compare the energy of $L$ with $g$ using the same orbitals for all methods. A positive excess penalty favors spreading the electron too strongly. We retain the exact orbital splitting at each finite separation instead of assuming perfect degeneracy. The localized trial state is meaningful as a fragment model only at large separation.

```python
def sharing(R):
    ion = gto.M(atom=f'H 0 0 0; H 0 0 {R}',basis='cc-pvdz',charge=1,spin=1,verbose=0)
    h,e,C,grid = one_electron(ion,2)
    g,u = C[:,:2].T
    L = (g+u)/np.sqrt(2)
    def penalty(name):
        return (fixed_energy(ion,h,grid,L,1.,name)[0]
                - fixed_energy(ion,h,grid,g,1.,name)[0])
    exact = (e[1]-e[0])/2
    check(penalty('HF'),exact)
    return R,exact,penalty('PBE'),penalty('PBE0')

scan = np.array([sharing(r) for r in [2.,2.5,3.,3.5,4.,5.,6.]])
print('R / Å     one-body        PBE          PBE0    (localization costs in Eh)')
for row in scan:
    print('%4.1f    % .8f   % .8f   % .8f'%tuple(row))
```

```text
R / Å     one-body        PBE          PBE0    (localization costs in Eh)
 2.0     0.05645624    0.08788018    0.07966182
 2.5     0.02712949    0.07010029    0.05886483
 3.0     0.01274354    0.06609566    0.05221455
 3.5     0.00575905    0.06738595    0.05142572
 4.0     0.00249903    0.07020822    0.05273072
 5.0     0.00042394    0.07585891    0.05645764
 6.0     0.00005652    0.08013587    0.05957534
```

Plot the two experiments in the same energy units. The hydrogen calculation uses a different basis from the ion, so compare the physical trends. Near infinite separation an additive semilocal functional on two nonoverlapping half densities explains the connection between negative bowing and an excessive localization penalty.

```python
fig = Figure(figsize=(10,3.6),layout='constrained')
left,right = fig.subplots(1,2)
colors = ['#163c5d','#8863a1','#bd5020','#007969']
for (name,y),color in zip(curves.items(),colors):
    left.plot(qvals,1000*y,'o-',color=color,label=name.split('_')[0],ms=3)
for j,label,color in [(1,'One-body',colors[0]),(2,'PBE',colors[2]),(3,'PBE0',colors[3])]:
    right.plot(scan[:,0],1000*scan[:,j],'o-',ms=4,label=label,color=color)
left.set(title='Hydrogen at fixed orbital',xlabel='Electron number',ylabel='Departure from chord (mEh)')
right.set(title='One electron, two protons',xlabel='H–H distance (Å)',ylabel='Localization cost (mEh)')
for ax in [left,right]:
    ax.legend(frameon=False,fontsize=8)
show(fig)
```

![Fractional charge in hydrogen and the cost of localizing the electron in H₂⁺](figures/P05-foundations-of-dft-1.png)

## 7 · Three charge states of fluorine

Use a common diffuse basis to compute $I=E(N-1)-E(N)$ and $A=E(N)-E(N+1)$. The fundamental gap is $I-A$. For the exact ground-state ensemble the slopes on the two sides of integer $N$ are $-I$ and $-A$. In the familiar multiplicative KS description under the appropriate ensemble conditions, the gap can include a discontinuity of the XC potential in addition to an orbital gap.

Test a concrete spin channel. For F⁺, F and F⁻ use the high-spin $2p^4$, $2p^5$, $2p^6$ configurations with spin projections 1, 1/2 and 0. The alpha electron count stays fixed. Compare the **beta** orbital gap of the neutral atom with the three-energy difference. The difference obtained with approximate PBE is a diagnostic of the approximation and relaxation. It is not a measurement of the exact discontinuity.

Use an explicit spin density matrix for each run. Here `mol.spin` means twice the spin projection. The atomic p shell is degenerate, so the orientation of an open-shell density may differ between implementations.

```python
def fluorine(charge,spin):
    m = gto.M(atom='F 0 0 0',charge=charge,spin=spin,basis='aug-cc-pvdz',verbose=0)
    calc = dft.UKS(m)
    calc.xc = 'PBE'
    calc.grids.level = 3
    calc.conv_tol = 1e-10
    calc.max_cycle = 100
    calc.kernel()
    assert calc.converged
    counts = np.einsum('sij,ji->s',calc.make_rdm1(),calc.get_ovlp())
    check(counts,m.nelec)
    print(f'charge {charge:+d}   spins {counts}   E {calc.e_tot:.10f} Eh')
    return calc

cation,neutral,anion = [fluorine(q,s) for q,s in [(1,2),(0,1),(-1,0)]]
from pyscf.data import nist
eV = nist.HARTREE2EV
IP = (cation.e_tot-neutral.e_tot)*eV
EA = (neutral.e_tot-anion.e_tot)*eV
beta = neutral.mo_energy[1]
filled = neutral.mo_occ[1]>0
gap = (beta[~filled].min()-beta[filled].max())*eV
print(f'ΔSCF I {IP:.5f} eV   A {EA:.5f} eV   I-A {IP-EA:.5f} eV')
print(f'Neutral beta gap {gap:.5f} eV   difference {IP-EA-gap:.5f} eV')
```

```text
charge +1   spins [5. 3.]   E -98.9889069285 Eh
charge +0   spins [5. 4.]   E -99.6392531514 Eh
charge -1   spins [5. 5.]   E -99.7746285084 Eh
ΔSCF I 17.69682 eV   A 3.68375 eV   I-A 14.01307 eV
Neutral beta gap 0.89476 eV   difference 13.11832 eV
```

## 8 · How to diagnose a disagreement

**Worked exercise.** Your water electron count is stable to six decimals but the Thomas–Fermi estimate differs from the orbital result. Should you double the grid again? Compare $`T_{\rm grid}`$ with the AO trace first. Their agreement at a common density checks quadrature. The remaining difference from Thomas–Fermi is a model difference.

**Independent investigation.** Repeat the fluorine calculation with aug-cc-pVTZ and then vary only grid level. Record $I$ and $A$ separately, the spin populations, orbital ordering and energy convergence. An anion can be sensitive to diffuse functions and an apparently converged finite-basis calculation does not establish binding in the complete basis. Neither an optical excitation nor a vibrational correction is included in these gaps.

The next chapter opens the pointwise PBE evaluator and builds the actual AO potential. Keep the distinction between $e$, $`\epsilon=e/n`$ and the functional derivative close at hand.

## 9 · Worked investigation — derive a scaling constraint

For $`\gamma\gt 0`$ define $`n_\gamma(\mathbf r)=\gamma^3 n(\gamma\mathbf r)`$. Compressing all coordinates by the same factor preserves particle number. Substitute $`\mathbf u=\gamma\mathbf r`$ in the integrals. The volume element contributes $`\gamma^{-3}`$ and the density gradient contributes $`\gamma^4`$. Thus $`T_{\rm TF}`$ and $`T_W`$ scale as $`\gamma^2`$, while Dirac exchange scales as $`\gamma`$. The reduced gradient $`s=|\nabla n|/(2k_F n)`$ is invariant at corresponding points because $`k_F`$ scales linearly.

Use the **original** grid points as the transformed coordinates and divide the volume weights by $`\gamma^3`$. This tests the change of variables algebraically at the same quadrature accuracy. Keep the original tail mask so the retained domain also scales.

```python
grad2 = dx**2+dy**2+dz**2
def scaled(gamma):
    density = gamma**3*n
    weights = w/gamma**3
    squared = gamma**8*grad2
    tf = CF*np.sum(weights*density**(5/3))
    tw = np.sum(weights*squared/(8*density))
    ex = -.75*(3/np.pi)**(1/3)*np.sum(weights*density**(4/3))
    return np.array([np.sum(weights*density),tf,tw,ex])

baseline = scaled(1.)
print('Scale   ratios for N, TF, W and LDA exchange')
for scale in (.5,1.2,2.):
    ratios = scaled(scale)/baseline
    check(ratios,[1.,scale**2,scale**2,scale])
    print(scale,ratios)
```

```text
Scale   ratios for N, TF, W and LDA exchange
0.5 [1.   0.25 0.25 0.5 ]
1.2 [1.   1.44 1.44 1.2 ]
2.0 [1. 4. 4. 2.]
```

The same scaling argument applies to a GGA exchange enhancement that depends only on the reduced gradient. Correlation follows a different coupling-constant scaling relation. When reading the PBE formulas next, identify exactly which inputs carry units and which are invariant.

## References and source code

- [Hohenberg and Kohn, 1964](https://doi.org/10.1103/PhysRev.136.B864), [Kohn and Sham, 1965](https://doi.org/10.1103/PhysRev.140.A1133) and [Levy, 1979](https://doi.org/10.1073/pnas.76.12.6062) provide the variational foundations.
- [Perdew, Parr, Levy and Balduz, 1982](https://doi.org/10.1103/PhysRevLett.49.1691) treats fractional particle number. [Cohen, Mori-Sánchez and Yang, 2008](https://doi.org/10.1126/science.1158722) explains how approximate density functionals fail in charge-sharing problems.
- [Becke, 1988](https://doi.org/10.1063/1.454033) develops multicenter integration. Follow [grid construction](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/gen_grid.py#L647), [density derivatives](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L116) and [electronic energy assembly](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/rks.py#L228) in PySCF.

[Continue to 01 · From density to PBE](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path)

[Reading guide](../REFERENCES.md) · [BibTeX](../REFERENCES.bib)
