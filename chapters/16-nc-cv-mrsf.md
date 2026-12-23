# 16 · Spin-complete closed–virtual response with a noncollinear kernel

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/16-nc-cv-mrsf.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/16-nc-cv-mrsf.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/16-nc-cv-mrsf.ipynb)

**How does a spin-complete closed–virtual space couple to the remaining response?** Work through Eqs. (1)–(10) of [Lashkaripour, Mazaherifar and Choi, version 1](https://doi.org/10.26434/chemrxiv.15012024/v1) on four active LiH orbitals. CV here means closed–virtual. Core spectroscopy is a separate application in Chapter 19.

**Scope.** This is an equation and block audit. We evaluate the LSDA kernel, construct spin functions explicitly and check the correction terms. We use a molecular projected Hamiltonian as an independent test of block assembly. It has a different physical definition from the inherited response in Eq. (10). No eigenvalue of that combined diagnostic matrix is a prediction from the authors' program. Chapter 15 provides a separate native validation for conventional MRSF.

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

## 0. PySCF setup

Restricted open-shell Kohn–Sham (ROKS) theory gives the triplet references a common set of spatial orbitals. PySCF returns the $`M_S=+1`$ reference density as two AO matrices, $`D^\alpha`$ and $`D^\beta`$. We keep these **full-reference densities** for XC integration. For the response examples we extract one closed orbital, both singly occupied molecular orbitals (SOMOs), and one virtual orbital. Within the active model the local labels are $i=0$, $`O_1=1`$, $`O_2=2`$, and $a=3$.

| Array | Meaning |
|---|---|
| `C[mu,p]` | Coefficient of AO $`\mu`$ in active MO $p$ |
| `F_mo[spin,p,q]` | Spin-resolved MO Fock matrix $`F^\sigma_{pq}`$ |
| `eri[p,q,r,s]` | Chemist's two-electron integral $`(pq\vert rs)`$ |
| `phi[g,p]` | Active orbital $`\phi_p`$ at grid point $g$ |
| `rho[spin,g]`, `v`, `fxc` | Reference spin densities, semilocal potentials, and XC Hessian on the grid |

We use real molecular orbitals. All energies and integrals are in atomic units.

```python
from itertools import combinations, product
import numpy as np
from numpy.testing import assert_allclose
from pyscf import ao2mo, dft, gto
from pyscf.dft import numint

mol = gto.M(atom="Li 0 0 0; H 0 0 1.6", basis="sto-3g", spin=2, verbose=0)
mf = dft.ROKS(mol, xc="LDA,VWN").run()
assert mf.converged

closed_full, somo_full, virtual_full = (
    np.flatnonzero(mf.mo_occ == n) for n in (2, 1, 0)
)
assert len(closed_full) == 1 and len(somo_full) == 2
active = [int(closed_full[0]), *map(int, somo_full), int(virtual_full[-1])]
C = mf.mo_coeff[:, active]
i, o1, o2, a = range(4)
somo = (o1, o2)
names = ("i", "O1", "O2", "a")
dm_plus = mf.make_rdm1()
E_ref = mf.e_tot

F_ao = mf.get_hcore()[None, :, :] + mf.get_veff(mol, dm_plus)
F_mo = np.einsum("up,suv,vq->spq", C, F_ao, C, optimize=True)
eri = ao2mo.kernel(mol, C, compact=False).reshape(4, 4, 4, 4)
c_hf = dft.libxc.hybrid_coeff(mf.xc, spin=mol.spin)

ni = numint.NumInt()
ao = ni.eval_ao(mol, mf.grids.coords)
weights = mf.grids.weights
phi = np.einsum("gu,up->gp", ao, C)
rho = np.array([ni.eval_rho(mol, ao, dm, xctype="LDA", hermi=1) for dm in dm_plus])
_, v, fxc, _ = ni.eval_xc_eff(mf.xc, rho, deriv=2, spin=1)

assert_allclose(C.T @ mf.get_ovlp() @ C, np.eye(4), atol=1e-12)
assert_allclose(F_mo, F_mo.swapaxes(1, 2), atol=1e-12)
print("Full MO occupations:", mf.mo_occ)
print("Active MO columns:", active)
print("c_HF =", c_hf, "| Fock:", F_mo.shape, "| ERIs:", eri.shape)
```

```text
Full MO occupations: [2. 1. 1. 0. 0. 0.]
Active MO columns: [0, 1, 2, 5]
c_HF = 0.0 | Fock: (2, 4, 4) | ERIs: (4, 4, 4, 4)
```

### Under the hood — Follow one number from the AO basis to the response

PySCF optimizes the triplet over the full AO basis. Choosing four columns of $C$ defines the response model **after** that optimization. In particular, you still evaluate the reference density with the entire PySCF density matrix. For real orbitals,
```math
\phi_p(\mathbf r_g)=\sum_\mu\chi_\mu(\mathbf r_g)C_{\mu p},
\qquad
\rho_\sigma(\mathbf r_g)=
\sum_{\mu\nu}\chi_\mu(\mathbf r_g)D^\sigma_{\mu\nu}\chi_\nu(\mathbf r_g).
```
These are different contractions. One gives an orbital amplitude and the other gives a spin density that determines the XC potential and its derivatives. Expand one of each below. The AO overlap $S$ also enters the electron count, $`N_\sigma=\mathrm{Tr}(D^\sigma S)`$. Here `mol.spin` is $`N_\alpha-N_\beta=2`$.

The grid weights already include the molecular quadrature. Every term formed from a product of local features and a local XC derivative gets **one** factor of the grid weight.

```python
S_ao = mf.get_ovlp()
electron_counts = np.einsum("suv,vu->s", dm_plus, S_ao)
assert_allclose(electron_counts, [3, 1], atol=1e-11)
g_demo = int(np.argmax(weights * np.abs(phi[:, i] * phi[:, a])**2))
phi_by_sum = sum(ao[g_demo, mu] * C[mu, a] for mu in range(C.shape[0]))
rho_by_sum = sum(ao[g_demo, mu] * dm_plus[0, mu, nu] * ao[g_demo, nu]
                 for mu, nu in product(range(C.shape[0]), repeat=2))
assert_allclose(phi_by_sum, phi[g_demo, a])
assert_allclose(rho_by_sum, rho[0, g_demo])
print(f"Electron counts alpha/beta: {electron_counts}")
print(f"One grid point g={g_demo}: phi_a={phi_by_sum:+.8f}, rho_alpha={rho_by_sum:.8f}")
```

```text
Electron counts alpha/beta: [3. 1.]
One grid point g=10360: phi_a=-0.13159746, rho_alpha=0.65502473
```

## Eq. (1) — Mixed-reference density

```math
\rho_0^{\mathrm{MR}}(x,x')
=\frac12\left[\rho_0^{M_S=+1}(x,x')+\rho_0^{M_S=-1}(x,x')\right].
\tag{1}
```

Here $`x=(\mathbf r,\omega)`$ includes position and spin. The two references share the same spatial orbitals. Swapping the alpha and beta density blocks gives the spin-complementary $`M_S=-1`$ reference. Then take the mean of the two arrays, entry by entry. The check verifies that the average has equal alpha and beta blocks and the same total density. Keep `dm_plus` for the kernel calculation at the magnetized triplet reference.

```python
dm_minus = dm_plus[::-1]
dm_mr = 0.5 * (dm_plus + dm_minus)

assert_allclose(dm_mr[0], dm_mr[1], atol=1e-13)
assert_allclose(dm_mr.sum(axis=0), dm_plus.sum(axis=0), atol=1e-13)
print("Eq. (1): equal spin blocks and preserved total density.")
```

```text
Eq. (1): equal spin blocks and preserved total density.
```

### Under the hood — Why the average has half occupations at the SOMOs

| Orbital class | $`M_S=+1`$ occupations $`(\alpha,\beta)`$ | $`M_S=-1`$ | Equal average |
|---|---|---|---|
| Closed | $(1,1)$ | $(1,1)$ | $(1,1)$ |
| SOMO | $(1,0)$ | $(0,1)$ | $(1/2,1/2)$ |
| Virtual | $(0,0)$ | $(0,0)$ | $(0,0)$ |

In a nonorthogonal AO basis, recover this table with $`C^\mathsf{T} S D^\sigma S C`$. The factors of $S$ differ from the transformation of a Fock matrix because the AO density is built from $`C n^\sigma C^\mathsf{T}`$. Multiplying by $`C^\mathsf{T}S`$ and $SC$ uses $`C^\mathsf{T}SC=I`$ to recover $`n^\sigma`$.

The averaged density in this cell describes the reference mixture in the ordinary alpha/beta representation. The response-space construction later works with the spin-complementary determinants and their CSFs. The multicollinear kernel is evaluated about a **magnetized** reference so that it can describe rotations of that magnetization.

```python
def active_occupations(dm):
    dual = S_ao @ C
    return np.einsum("up,suv,vp->sp", dual, dm, dual)

plus_occ = active_occupations(dm_plus)
mixed_occ = active_occupations(dm_mr)
assert_allclose(plus_occ, [[1, 1, 1, 0], [1, 0, 0, 0]], atol=1e-12)
assert_allclose(mixed_occ, [[1, .5, .5, 0], [1, .5, .5, 0]], atol=1e-12)
for label, plus, mixed in zip(names, plus_occ.T, mixed_occ.T):
    print(f"{label:>2}: plus=({plus[0]:.1f}, {plus[1]:.1f}), mixed=({mixed[0]:.1f}, {mixed[1]:.1f})")
```

```text
 i: plus=(1.0, 1.0), mixed=(1.0, 1.0)
O1: plus=(1.0, -0.0), mixed=(0.5, 0.5)
O2: plus=(1.0, 0.0), mixed=(0.5, 0.5)
 a: plus=(0.0, -0.0), mixed=(-0.0, -0.0)
```

## Eq. (2) — Turn the transverse XC integral into a grid sum

```math
\eta_{pq}(\mathbf r)=\phi_p(\mathbf r)\phi_q(\mathbf r),\qquad
k_{pq,rs}=\iint
\eta_{pq}(\mathbf r)\,W_{\mathrm{SF}}(\mathbf r,\mathbf r')\,
\eta_{rs}(\mathbf r')\,d\mathbf r\,d\mathbf r'.
\tag{2}
```

For this LDA example, $`W_{\mathrm{SF}}`$ is local. The double integral reduces to
$`\sum_g w_g\,\eta_{pq}(g) W_g\eta_{rs}(g)`$, with $`w_g`$ the PySCF grid weight. In the paper's normalization the local kernel is $`W_g=(v^\alpha_g-v^\beta_g)/m_g`$, where $`m_g=\rho^\alpha_g-\rho^\beta_g`$. At $m=0$ use the derivative of the potential difference at fixed total density,
$`\tfrac12(f_{\alpha\alpha}-f_{\alpha\beta}-f_{\beta\alpha}+f_{\beta\beta})`$.

First compute $`k_{ia,ia}`$ with a loop. Then use `einsum` to apply the same arithmetic to every quartet. The index `g` is absent after the arrow because it is summed away. The four orbital labels remain.

```python
m = rho[0] - rho[1]
w_sf = 0.5 * (fxc[0, 0, 0, 0] - fxc[0, 0, 1, 0]
              - fxc[1, 0, 0, 0] + fxc[1, 0, 1, 0])
np.divide(v[0, 0] - v[1, 0], m, out=w_sf, where=np.abs(m) > 1e-12)

k_iaia = 0.0
for g in range(len(weights)):
    transition = phi[g, i] * phi[g, a]
    k_iaia += weights[g] * transition * w_sf[g] * transition

eta = phi[:, :, None] * phi[:, None, :]
k = np.einsum("g,g,gpq,grs->pqrs", weights, w_sf, eta, eta, optimize=True)
assert_allclose(k[i, a, i, a], k_iaia, atol=1e-13)
assert_allclose(k, k.transpose(2, 3, 0, 1), atol=1e-13)
print(f"Eq. (2): direct loop and full tensor give k_ia,ia = {k_iaia:.10f} Eh.")
```

```text
Eq. (2): direct loop and full tensor give k_ia,ia = -0.0084899435 Eh.
```

### Under the hood — Derive the LDA kernel and trace a contraction

Write the spin densities as $`\rho_\alpha=(n+m)/2`$ and $`\rho_\beta=(n-m)/2`$. The chain rule at fixed total density gives
```math
\frac{\partial E_{\rm xc}^{\rm sl}}{\partial m}
=\frac12(v^\alpha-v^\beta),\qquad
\frac{\partial(v^\alpha-v^\beta)}{\partial m}
=\frac12(f_{\alpha\alpha}-f_{\alpha\beta}-f_{\beta\alpha}+f_{\beta\beta}).
```
For a local spin-rotation-invariant energy depending on $`|\mathbf m|`$, a small transverse component changes $`|\mathbf m|`$ at second order. Its curvature is proportional to $`(v^\alpha-v^\beta)/m`$, with the factor fixed here by the paper's kernel normalization. At $m=0$, use the derivative in the formula above. Dividing numerically by an almost zero $m$ would magnify roundoff.

In the loop, one contribution to $`k_{ia,ia}`$ is $`w_g W_g\eta_{ia}(g)^2`$. In the tensor expression each pair of labels can differ, so the final two factors are $`\eta_{pq}(g)\eta_{rs}(g)`$. This matters for off-diagonal response couplings.

**Going from LDA to GGA.** The transition-density feature vector becomes $`(\eta,\partial_x\eta,\partial_y\eta,\partial_z\eta)`$, with $`\nabla(\phi_p\phi_q)=\phi_q\nabla\phi_p+\phi_p\nabla\phi_q`$. The contribution of grid point $g$ becomes

```math
w_g \sum_{xy}\eta^x_{pq}(g) W^{xy}_{g}\eta^y_{rs}(g).
```

Chapter 13 constructs that GGA kernel matrix. The LDA ratio covers just the scalar density feature.

```python
g = g_demo
eta_ia = eta[g, i, a]
grid_term = weights[g] * w_sf[g] * eta_ia**2
off_diag_terms = weights * eta[:, i, a] * w_sf * eta[:, o1, o1]
assert_allclose(off_diag_terms.sum(), k[i, a, o1, o1], atol=1e-13)
print(f"g={g}: weight={weights[g]:.6g}, eta_ia={eta_ia:+.6g}, W={w_sf[g]:+.6g}")
print(f"That grid point contributes {grid_term:+.6e} Eh to k_ia,ia.")
print(f"Sum of all terms for k_ia,11: {off_diag_terms.sum():+.6e} Eh")
```

```text
g=10360: weight=0.00240488, eta_ia=-0.104625, W=-0.480175
That grid point contributes -1.264047e-05 Eh to k_ia,ia.
Sum of all terms for k_ia,11: -1.367108e-03 Eh
```

## Eq. (3) — Apply the exchange index permutation

```math
c_{\mathrm{HF}}(pq|rs)\longrightarrow c_{\mathrm{HF}}(pq|rs)-k_{ps,rq},
\qquad (pq|rs)=\iint\frac{\eta_{pq}(\mathbf r)\eta_{rs}(\mathbf r')}
{|\mathbf r-\mathbf r'|}\,d\mathbf r\,d\mathbf r'.
\tag{3}
```

Compare the index lists. The output uses $p,q,r,s$, while its correction reads $p,s,r,q$, so swap axes 1 and 3 in Python. Use this replacement for exact exchange. In the response term $`-c_{\mathrm{HF}}(ij|ab)`$, the leading minus sign turns the correction into $`+k_{ia,jb}`$.

The first check uses a tensor containing distinct integers, so a wrong permutation cannot hide behind a symmetry of the molecular integrals. The second check uses the PySCF arrays to verify the exchange sign.

```python
def exchange_replacement(eri, k, c_hf):
    return c_hf * eri - k.swapaxes(1, 3)

sentinel = np.arange(4**4).reshape(4, 4, 4, 4)
p, q, r, s = 0, 1, 2, 3
trial = exchange_replacement(eri, sentinel, 0.25)
assert_allclose(trial[p, q, r, s], 0.25 * eri[p, q, r, s] - sentinel[p, s, r, q])

replaced = exchange_replacement(eri, k, c_hf)
assert_allclose(-replaced[i, i, a, a], -c_hf * eri[i, i, a, a] + k[i, a, i, a])
print("Eq. (3): index permutation and negative-exchange sign verified.")
```

```text
Eq. (3): index permutation and negative-exchange sign verified.
```

### Under the hood — Why the Coulomb and exchange arrays have different indices

For the response element indexed by the transitions $`i\to a`$ and $`j\to b`$, the Hartree term couples the two transition densities and therefore uses $(ia|jb)$. The exact-exchange term uses $(ij|ab)$. Those are different entries of the same `eri` array. Applying the rule in Eq. (3) to the latter gives
```math
-c_{\rm HF}(ij|ab)
\;\longmapsto\;
-\left[c_{\rm HF}(ij|ba)-k_{ia,bj}\right]
=-c_{\rm HF}(ij|ab)+k_{ia,jb}.
```
The operator contraction orders the bare integral as $(ij|ba)$ before applying the replacement. Set $(p,q,r,s)=(i,j,b,a)$ in Eq. (3) to see the crossed pairs directly. The bare Coulomb integral is symmetric in $a,b$ and the kernel is symmetric in $b,j$. For an off-diagonal response element, preserve the operator ordering **before** applying the replacement.

This distinction disappears on the diagonal used in the first notebook example, where $a=b$ and $i=j$. With several virtual orbitals, preserve the operator ordering **before** applying the replacement. The sentinel check below makes the two choices distinguishable.

```python
# Arbitrary distinct indices make the two crossed kernel entries easy to see.
sentinel_i, sentinel_j, sentinel_a, sentinel_b = range(4)
ordered = -exchange_replacement(eri, sentinel, 0.25)[
    sentinel_i, sentinel_j, sentinel_b, sentinel_a
]
expected = (-0.25 * eri[sentinel_i, sentinel_j, sentinel_b, sentinel_a]
            + sentinel[sentinel_i, sentinel_a, sentinel_b, sentinel_j])
assert_allclose(ordered, expected)
print("Exchange contraction order (i,j,b,a) selects kernel indices (i,a,b,j).")
```

```text
Exchange contraction order (i,j,b,a) selects kernel indices (i,a,b,j).
```

## Build the determinant basis and the fermion operators

A determinant is a list of occupied spin orbitals. Encode that list as a bit mask, with bit $2p$ for $`p\alpha`$ and bit $2p+1$ for $`p\beta`$. Four orbitals, four electrons, and $`M_S=0`$ mean two alpha and two beta electrons, so there are $`\binom42^2=36`$ determinants. The $`M_S=+1`$ reference bit mask is built separately by doubly occupying $i$ and putting one alpha electron in each SOMO.

An operator string acts from right to left. Its sign at bit $u$ is $(-1)$ to the power of the number of occupied bits **below** $u$. The result becomes a matrix entry with the destination determinant as the row and the input determinant as the column. To check one example, remove $`i\alpha`$ and then insert $`a\alpha`$ in the test determinant below. Count the occupied bits below each operation to predict the phase.

```python
def mask(occupied):
    return sum(1 << int(x) for x in occupied)

def occupied_bits(det, n_bits=8):
    return [p for p in range(n_bits) if det & (1 << p)]

def occupation(det):
    return tuple(sum(bool(det & (1 << (2*p + s))) for s in (0, 1)) for p in range(4))

determinants = sorted(
    mask([*(2*p for p in alpha), *(2*p + 1 for p in beta)])
    for alpha, beta in product(combinations(range(4), 2), repeat=2)
)
det_index = {det: j for j, det in enumerate(determinants)}
reference_plus = mask((2*i, 2*i + 1, 2*o1, 2*o2))
assert len(determinants) == 36
assert occupation(reference_plus) == (2, 1, 1, 0)
print(f"Reference bit mask: {reference_plus:08b}")
print("First 3 M_S=0 determinants:", [occupied_bits(d) for d in determinants[:3]])

def _normal_order(word, reference):
    """Normal-order a fermion string in the particle-hole vacuum.

    Each operator is (spin_orbital, creates_electron). Creation in an empty
    reference orbital and annihilation in an occupied one both create a
    quasiparticle. Normal ordering moves those operators left with fermion
    signs, dropping contractions.
    """
    reference = int(reference)
    creators = []
    annihilators = []
    phase = 1
    for orbital, creates_electron in word:
        occupied = bool(reference & (1 << int(orbital)))
        if creates_electron != occupied:
            phase *= (-1) ** len(annihilators)
            creators.append((orbital, creates_electron))
        else:
            annihilators.append((orbital, creates_electron))
    return creators + annihilators, phase


def fermion_word_matrix(determinants, word, reference=None):
    """Project a whole ordered fermion string onto determinant bit masks.

    Bit 2*p is p-alpha and bit 2*p+1 is p-beta. The rightmost operator
    acts first. Intermediate determinants need not belong to the basis.
    """
    phase = 1
    if reference is not None:
        word, phase = _normal_order(word, reference)
    index = {int(det): row for row, det in enumerate(determinants)}
    matrix = np.zeros((len(determinants), len(determinants)))
    for col, det in enumerate(determinants):
        state, sign = int(det), phase
        for orbital, creates_electron in reversed(word):
            bit = 1 << int(orbital)
            if bool(state & bit) == creates_electron:
                break
            sign *= (-1) ** bin(state & (bit - 1)).count("1")
            state ^= bit
        else:
            if state in index:
                matrix[index[state], col] = sign
    return matrix


def spin_dot(determinants, p, q, r, s, reference=None):
    """Build S_pq dot S_rs, optionally with reference normal ordering."""
    matrix = np.zeros((len(determinants), len(determinants)))
    for sigma, tau, lam, kap in np.ndindex(2, 2, 2, 2):
        # Sum over the three Pauli components using their completeness identity.
        weight = (2 * (sigma == kap and tau == lam)
                  - (sigma == tau and lam == kap)) / 4
        if weight:
            word = ((2 * p + sigma, True), (2 * q + tau, False),
                    (2 * r + lam, True), (2 * s + kap, False))
            matrix += weight * fermion_word_matrix(determinants, word, reference)
    return matrix


def project(operator, bra, ket):
    """Transform an operator into the supplied real bra and ket bases."""
    applied = np.einsum("de,ej->dj", operator, ket)
    return np.einsum("di,dj->ij", bra, applied)

# Check the phase by hand: the move crosses only the occupied i-beta bit.
ket = mask((2*i, 2*i + 1, 2*o1 + 1, 2*o2))
bra = mask((2*i + 1, 2*o1 + 1, 2*o2, 2*a))
transfer_alpha = fermion_word_matrix(determinants, ((2*a, True), (2*i, False)))
assert transfer_alpha[det_index[bra], det_index[ket]] == -1
print("Chosen alpha transfer has fermion phase -1.")
```

```text
Reference bit mask: 00010111
First 3 M_S=0 determinants: [[0, 1, 2, 3], [0, 1, 3, 4], [1, 2, 3, 4]]
Chosen alpha transfer has fermion phase -1.
```

### Select occupation patterns and diagonalize $`\hat S^2`$

In the paper, $`P=OO\oplus CO\oplus OV`$ and $Q$ is the completed CV space.

- $OO$ leaves $i$ doubly occupied, $a$ empty, and two electrons distributed over the SOMOs.
- $CO$ leaves $i$ singly occupied and doubly occupies one SOMO.
- $OV$ moves an electron from one SOMO to $a$, with $i$ still doubly occupied.
- $CV$ leaves $i$ and $a$ singly occupied and retains all allowed configurations of the two remaining SOMO electrons in $Q$.

In our determinant basis we construct
```math
\hat S^2=\sum_p \hat{\mathbf s}_p^2+
2\sum_{p\lt q}\hat{\mathbf s}_p\cdot\hat{\mathbf s}_q.
```
A singly occupied orbital contributes $3/4$ to the first sum. Diagonalize the operator in each occupation group and keep eigenvectors with eigenvalue $S(S+1)$: 0 for a singlet, 2 for a triplet, and 6 for a quintet. Each eigenvector is a **CSF**, a linear combination of determinants with definite total spin. We fix the overall sign of each displayed vector for readability. Degenerate CSFs admit rotations, so line up their phases and basis ordering before comparing elements against another implementation.

```python
S2 = np.diag([0.75 * occupation(d).count(1) for d in determinants])
for p, q in combinations(range(4), 2):
    S2 += 2 * spin_dot(determinants, p, p, q, q)

p_groups = [
    ("OO", None, (2, 2, 0, 0)),
    ("OO", None, (2, 1, 1, 0)),
    ("OO", None, (2, 0, 2, 0)),
    ("CO", o1, (1, 2, 1, 0)),
    ("CO", o2, (1, 1, 2, 0)),
    ("OV", o1, (2, 0, 1, 1)),
    ("OV", o2, (2, 1, 0, 1)),
]
q_groups = [
    ("CV", None, (1, 1, 1, 1)),
    ("CV", None, (1, 2, 0, 1)),
    ("CV", None, (1, 0, 2, 1)),
]

def make_csfs(groups, spin):
    columns, labels = [], []
    for kind, orbital, pattern in groups:
        rows = [idx for idx, d in enumerate(determinants) if occupation(d) == pattern]
        eigenvalues, eigenvectors = np.linalg.eigh(S2[np.ix_(rows, rows)])
        for vec in eigenvectors[:, np.isclose(eigenvalues, spin * (spin + 1))].T:
            column = np.zeros(len(determinants))
            column[rows] = vec
            column *= np.sign(column[np.argmax(np.abs(column))])
            columns.append(column)
            labels.append((kind, orbital, pattern))
    return np.column_stack(columns), labels

P = {spin: make_csfs(p_groups, spin) for spin in (0, 1)}
Q = {spin: make_csfs(q_groups, spin) for spin in (0, 1, 2)}
assert [P[s][0].shape[1] for s in (0, 1)] == [7, 5]
assert [Q[s][0].shape[1] for s in (0, 1, 2)] == [4, 5, 1]
for spaces in (P, Q):
    for spin, (csfs, _) in spaces.items():
        assert_allclose(csfs.T @ csfs, np.eye(csfs.shape[1]), atol=1e-13)
        assert_allclose(np.einsum("de,ej->dj", S2, csfs), spin * (spin + 1) * csfs, atol=1e-13)
for spin in (0, 1):
    assert_allclose(P[spin][0].T @ Q[spin][0], 0, atol=1e-13)

print("Singlet dimensions P/Q:", P[0][0].shape[1], Q[0][0].shape[1])
print("Triplet dimensions P/Q:", P[1][0].shape[1], Q[1][0].shape[1])
print("Quintet dimension Q:", Q[2][0].shape[1])
print("Example four-open-shell singlet CSF:")
for det, coeff in zip(determinants, Q[0][0][:, 0]):
    if abs(coeff) > 1e-10:
        terms = [f"{names[j//2]}{'α' if j % 2 == 0 else 'β'}" for j in occupied_bits(det)]
        print(f"  {coeff:+.6f} |{' '.join(terms)}⟩")
```

```text
Singlet dimensions P/Q: 7 4
Triplet dimensions P/Q: 5 5
Quintet dimension Q: 1
Example four-open-shell singlet CSF:
  -0.143750 |iβ O1β O2α aα⟩
  +0.556129 |iβ O1α O2β aα⟩
  -0.412379 |iα O1β O2β aα⟩
  -0.412379 |iβ O1α O2α aβ⟩
  +0.556129 |iα O1β O2α aβ⟩
  -0.143750 |iα O1α O2β aβ⟩
```

### Under the hood — Why two single flips do not complete four open shells

With all four active orbitals singly occupied and $`M_S=0`$, there are six ways to choose which two carry alpha spins. A CV spin flip on the high-spin reference produces the spin pattern $`(\beta,\alpha,\alpha,\beta)`$ in orbital order $`(i,O_1,O_2,a)`$. The complementary reference produces $`(\alpha,\beta,\beta,\alpha)`$. These are two of the six.

Diagonalizing $`\hat S^2`$ in the six-dimensional space gives **two singlets, three triplets, and one quintet** at $`M_S=0`$. A spin-adapted state within the full space is a vector. Its weight in a total-spin sector is $`\|U_S^\mathsf{T}x\|^2`$, where the columns of $`U_S`$ span that sector.

The calculation below gives the actual weights of the two combinations accessible from the original spin flips. This illustrates the contamination the paper sets out to remove. The completed $Q$ also includes the two occupation patterns in which one SOMO is doubly occupied. The two remaining unpaired electrons in each pattern contribute one additional singlet and one additional triplet.

```python
d1 = mask((2*i+1, 2*o1, 2*o2, 2*a+1))
d2 = mask((2*i, 2*o1+1, 2*o2+1, 2*a))
e1, e2 = np.eye(len(determinants))[:, [det_index[d1], det_index[d2]]].T

for phase, label, expected in [
    (+1, "symmetric", [2/3, 0, 1/3]),
    (-1, "antisymmetric", [0, 1, 0]),
]:
    state = (e1 + phase * e2) / np.sqrt(2)
    spin_weights = [np.linalg.norm(Q[spin][0].T @ state)**2 for spin in (0, 1, 2)]
    assert_allclose(spin_weights, expected, atol=1e-13)
    print(label, "combination, S=0/1/2 weights:", np.round(spin_weights, 8))
```

```text
symmetric combination, S=0/1/2 weights: [0.6666667 0.        0.3333333]
antisymmetric combination, S=0/1/2 weights: [0. 1. 0.]
```

## Eq. (4) — Couple the CV open shells to the SOMOs

```math
\begin{aligned}
\Delta K_Q^O
&=\Pi_Q\left[
2\sum_{(G,G')\in\{(C,O),(V,O)\}}
\sum_{\substack{p,q\in G\\r,s\in G'}}
k_{pq,rs}\,\hat{\mathbf S}_{pq}\cdot\hat{\mathbf S}_{rs}
+\mathbf 1_{\mathrm{CV}}\otimes
\left(\Delta K_{OO}^{\mathrm{nc}}-\Delta K_{g,g}^{T}\right)
\right]\Pi_Q,\\[0pt]
\hat{\mathbf S}_{pq}
&=\frac12\sum_{\sigma,\tau}
a^\dagger_{p\sigma}\boldsymbol{\sigma}_{\sigma\tau}a_{q\tau},
\qquad \hat{\mathbf s}_{p}=\hat{\mathbf S}_{pp},\\[0pt]
\Delta K_{g,g}^{T}
&=\tfrac12\left(k_{11,11}+2k_{11,22}+k_{22,22}\right).
\end{aligned}
\tag{4}
```

Here $`\boldsymbol{\sigma}`$ is the vector of Pauli matrices and $`\Pi_Q`$ projects onto the CV space. With $p=q$ and $r=s$, the spin product reduces to a two-spin interaction whose eigenvalues are $-3/4$ for a singlet and $+1/4$ for a triplet. The cell checks this first. With one active closed and one active virtual orbital, the $C$ and $V$ sums each have just one diagonal orbital pair.

For the second term, build the CV–SOMO product basis with the correct fermion phases. Repeat the relative SOMO kernel across CV-spin channels and project it into each CSF sector. The first term uses the kernel computed in Eq. (2). For the SOMO term use the following explicit projection. In the two-orbital space label all four flips from the positive triplet by $`F_{pq}`$. The zero-projection kernel in those coordinates is $`k_{pq,rs}`$. Let $U$ map the flips with their fermion phases into determinant space, and $`P_0=I-S^2/2`$ select the SOMO singlets. Embed the singlet part as $`P_0 U k U^T P_0`$. The three triplet projections must share a scalar. Obtain that scalar by evaluating the normalized sum of the two diagonal flips, then subtract it from the complete space. This gives an explicit spin-scalar construction to audit the reference shift, independent of any numerical parent file.

```python
s_dot = spin_dot([mask((0, 3)), mask((1, 2))], 0, 0, 1, 1)
assert_allclose(s_dot @ [1, -1], -0.75 * np.array([1, -1]))
assert_allclose(s_dot @ [1,  1],  0.25 * np.array([1,  1]))

cv_somo = np.zeros_like(S2)
for p, r, s in product((i, a), somo, somo):
    cv_somo += 2 * k[p, p, r, s] * spin_dot(determinants, p, p, r, s)

# Product order: CV spin pair first, then a two-electron SOMO determinant.
oo_bits = [2*p + spin for p, spin in product(somo, (0, 1))]
oo_dets = list(combinations(oo_bits, 2))
q_product = np.zeros((len(determinants), 4 * len(oo_dets)))
for col, ((s_i, s_a), oo_occ) in enumerate(product(product((0, 1), repeat=2), oo_dets)):
    ordered = (2*i + s_i, 2*a + s_a, *oo_occ)
    det = mask(ordered)
    inversions = sum(x > y for x, y in combinations(ordered, 2))
    if det in det_index:
        q_product[det_index[det], col] = (-1) ** inversions
assert_allclose(q_product @ q_product.T, Q[0][0] @ Q[0][0].T
                + Q[1][0] @ Q[1][0].T + Q[2][0] @ Q[2][0].T, atol=1e-13)

oo_masks = [mask(occ) for occ in oo_dets]
oo_s2 = np.diag([0.75 * occupation(d).count(1) for d in oo_masks])
oo_s2 += 2 * spin_dot(oo_masks, o1, o1, o2, o2)
oo_singlet = np.eye(len(oo_masks)) - 0.5 * oo_s2
shift = 0.5 * (k[o1,o1,o1,o1] + 2*k[o1,o1,o2,o2] + k[o2,o2,o2,o2])
high_oo = mask((2*o1,2*o2))
oo_basis = oo_masks+[high_oo] if high_oo not in oo_masks else oo_masks
flips = list(product(somo,repeat=2))
U_flip = np.column_stack([
    fermion_word_matrix(oo_basis, ((2*q+1,True),(2*p,False)))[:,oo_basis.index(high_oo)]
    for p,q in flips
])
koo = np.array([[k[p,q,r,s] for r,s in flips] for p,q in flips])
tg = np.array([1.,0.,0.,1.])/np.sqrt(2)
assert_allclose(tg@koo@tg,shift,atol=1e-13)
assert_allclose(U_flip.T@U_flip,np.eye(4))
oo_triplet = np.eye(6)-oo_singlet
oo_nc = oo_singlet@U_flip@koo@U_flip.T@oo_singlet+shift*oo_triplet
oo_relative = oo_nc-shift*np.eye(6)
assert_allclose(oo_relative@oo_triplet,0,atol=1e-13)
assert_allclose(oo_nc@oo_s2,oo_s2@oo_nc,atol=1e-13)
print('Triplet reference shift',shift,'singlet norm',np.linalg.norm(oo_relative))

delta_k_somo = {}
for spin, (q_csf, _) in Q.items():
    U = q_product.T @ q_csf
    delta_k_somo[spin] = project(cv_somo, q_csf, q_csf) + project(
        np.kron(np.eye(4), oo_relative), U, U
    )
    assert_allclose(delta_k_somo[spin], delta_k_somo[spin].T, atol=1e-13)
print("Eq. (4): spin eigenvalues, complete Q embedding, subtraction and symmetry verified.")
```

```text
Triplet reference shift -0.13256575151679678 singlet norm 0.18108770975934405
Eq. (4): spin eigenvalues, complete Q embedding, subtraction and symmetry verified.
```

### Under the hood — Derive the factor of two and the reference subtraction

For two singly occupied orbitals, the operator that swaps their spins is
```math
\hat P_{\rm spin}=\tfrac12 I+2\hat{\mathbf s}_p\cdot\hat{\mathbf s}_q.
```
To see the factors, insert the eigenvalues of $`\mathbf s_p\cdot\mathbf s_q`$ into the right-hand side. It gives $+1$ for the symmetric triplet and $-1$ for the antisymmetric singlet, exactly the eigenvalues of a swap. The parent exchange interaction between those open shells is proportional to $`-c_{\rm HF}K_{pq}\hat P_{\rm spin}`$. Rule R1 adds $`+k_{pp,qq}\hat P_{\rm spin}`$ to it. That has a spin-free piece $`k_{pp,qq}/2`$ and a spin-dependent piece $`2k_{pp,qq}\mathbf s_p\cdot\mathbf s_q`$. The parent treatment of the semilocal potential already accounts for the spin-free piece in this block. Eq. (4) adds the spin-dependent piece and lets the general transition operators handle off-diagonal terms.

For the second term, $`\Delta K_{OO}^{\rm nc}`$ is measured relative to the reference triplet's own $`\Delta K_{g,g}^T`$. The subtraction puts the embedded parent SOMO kernel on the same energy origin. In determinant space, the embedding builds actual product states. In CSF space, the left and right factors of $U$ turn that product-space matrix into matrix elements on the chosen $Q$ states.

```python
spin_swap = np.array([[0., 1.], [1., 0.]])
assert_allclose(0.5 * np.eye(2) + 2 * s_dot, spin_swap)
somo_only_norm = np.linalg.norm(delta_k_somo[0] - project(cv_somo, Q[0][0], Q[0][0]))
print("SOMO-only term norm in the singlet Q block (projected OO kernel):", somo_only_norm)
print("Actual CV–SOMO term norm in the same block:",
      np.linalg.norm(project(cv_somo, Q[0][0], Q[0][0])))
```

```text
SOMO-only term norm in the singlet Q block (projected OO kernel): 0.18108770975934405
Actual CV–SOMO term norm in the same block: 0.17851803879155512
```

## Eq. (5) — Build the full interaction for a CV pair

```math
B_{ia,jb}^{\mathrm{nc-CV}}
=-c_{\mathrm{HF}}(ij|ab)+k_{ia,jb}
+P_s\left[2(ia|jb)+(ia|f_{\alpha\beta}+f_{\beta\alpha}|jb)\right].
\tag{5}
```
```math
P_s=\tfrac14-\hat{\mathbf s}_i\cdot\hat{\mathbf s}_a,\qquad
f_{\sigma\tau}(\mathbf r,\mathbf r')=
\frac{\delta^2 E_{\mathrm{xc}}^{\mathrm{sl}}}
{\delta\rho_\sigma(\mathbf r)\,\delta\rho_\tau(\mathbf r')}.
```
```math
(ia|f_{\sigma\tau}|jb)=
\iint\eta_{ia}(\mathbf r)\,f_{\sigma\tau}(\mathbf r,\mathbf r')\,
\eta_{jb}(\mathbf r')\,d\mathbf r\,d\mathbf r'.
```

For this one-pair example, set $j=i$ and $b=a$. The exchange and transverse terms act on every CV spin channel. The longitudinal kernel is contracted with the same transition densities as Eq. (2). The combined Coulomb and longitudinal term is multiplied by $`P_s`$, the projector onto the **singlet of the CV pair**. That pair can be singlet-coupled even when the total state is a triplet. The code projects $`P_s`$ into each total-spin sector and checks that its eigenvalues are 0 or 1 through the identity $`P_s^2=P_s`$.

```python
w_cross = fxc[0, 0, 1, 0] + fxc[1, 0, 0, 0]
L = np.einsum("g,g,gpq,grs->pqrs", weights, w_cross, eta, eta, optimize=True)
X, J, T, L_ia = eri[i,i,a,a], eri[i,a,i,a], k[i,a,i,a], L[i,a,i,a]
P_s_det = 0.25 * np.eye(len(determinants)) - spin_dot(determinants, i, i, a, a)

P_s, B_full = {}, {}
for spin, (q_csf, _) in Q.items():
    P_s[spin] = project(P_s_det, q_csf, q_csf)
    assert_allclose(P_s[spin] @ P_s[spin], P_s[spin], atol=1e-13)
    B_full[spin] = ((-c_hf * X + T) * np.eye(q_csf.shape[1])
                    + (2 * J + L_ia) * P_s[spin])

assert [round(np.trace(P_s[s])) for s in (0, 1, 2)] == [3, 1, 0]
assert_allclose(B_full[2], [[-c_hf * X + T]])
print("Eq. (5): CV-pair singlet ranks in total S=0,1,2:", [3, 1, 0])
```

```text
Eq. (5): CV-pair singlet ranks in total S=0,1,2: [3, 1, 0]
```

### Under the hood — Where the singlet charge term comes from

For a closed-shell excitation, use the two spin-conserving transitions $`\alpha\to\alpha`$ and $`\beta\to\beta`$ as a basis. At a spin-symmetric density, the same-spin and cross-spin matrix elements have the form
```math
D=\Delta\epsilon-c_{\rm HF}X+J+F_{\alpha\alpha},\qquad
U=J+F_{\alpha\beta},
```
where $X=(ij|ab)$, $J=(ia|jb)$, and $`F_{\sigma\tau}=(ia|f_{\sigma\tau}|jb)`$. The orbital gap term is diagonal in orbital-pair labels. Symmetry gives the spin block

```math
\begin{pmatrix}D&U\\U&D\end{pmatrix}.
```

The symmetric spin combination has $D+U$, and the antisymmetric one has $D-U$. The Hartree term is therefore $2J$ in the singlet and zero in the triplet. At this spin-symmetric limit, the transverse response is $`k=F_{\alpha\alpha}-F_{\alpha\beta}`$, while the extra longitudinal contribution is $`2F_{\alpha\beta}`$.

This is the reason Eq. (5) is structured as a **spin-independent base plus a charge correction times a singlet projector**. On LiH we can list the individual terms, but the simple closed-shell identity for $`D\pm U`$ is checked on an independent closed-shell calculation in the next section.

```python
for label, number in (
    ("-c_HF X", -c_hf * X), ("transverse k", T),
    ("full singlet Coulomb 2J", 2 * J), ("opposite-spin longitudinal", L_ia),
):
    print(f"{label:30s} {number:+.10f} Eh")
print("Triplet-pair channel:", -c_hf*X + T)
print("Singlet-pair channel:", -c_hf*X + T + 2*J + L_ia)
```

```text
-c_HF X                        -0.0000000000 Eh
transverse k                   -0.0084899435 Eh
full singlet Coulomb 2J        +0.0250907125 Eh
opposite-spin longitudinal     -0.0037405257 Eh
Triplet-pair channel: -0.008489943508066271
Singlet-pair channel: 0.012860243349614612
```

## Eq. (6) — Add the missing charge response

```math
\Delta J_Q=P_s\left[2(1-c_{\mathrm{HF}})(ia|jb)
+(ia|f_{\alpha\beta}+f_{\beta\alpha}|jb)\right].
\tag{6}
```

The parent CV pair interaction already contains $`2c_{\mathrm{HF}}(ia|jb)`$ on a singlet-coupled pair. Subtract that contribution from $2(ia|jb)$ to get $`2(1-c_{\mathrm{HF}})(ia|jb)`$. Check that the **parent pair interaction plus the transverse and charge corrections recovers Eq. (5)**. We also run the same algebra with a demonstration $`c_{\mathrm{HF}}=0.25`$, holding the LDA tensors fixed, to exercise the subtraction.

```python
def charge_increment(P_pair, fraction):
    return (2 * (1 - fraction) * J + L_ia) * P_pair

delta_j_q = {spin: charge_increment(projector, c_hf) for spin, projector in P_s.items()}
for fraction in (c_hf, 0.25):
    for spin, projector in P_s.items():
        eye = np.eye(projector.shape[0])
        parent = -fraction * X * eye + 2 * fraction * J * projector
        expected = (-fraction * X + T) * eye + (2 * J + L_ia) * projector
        assert_allclose(parent + T * eye + charge_increment(projector, fraction), expected)
assert_allclose(delta_j_q[2], 0, atol=1e-13)
print("Eq. (6): parent + R1 + R2 recovers the full pair interaction.")
```

```text
Eq. (6): parent + R1 + R2 recovers the full pair interaction.
```

### Independent check — Compare the closed-shell limit with PySCF TDA

The paper uses fragment separation as a strong test of the CV-pair structure. A smaller check is possible without building a dimer: use **isolated closed-shell H₂ in STO-3G**, where there is only one occupied–virtual pair and the TDA eigenvalue is the single response-matrix element. Evaluate the ingredients independently from the H₂ orbitals. First reconstruct the ordinary spin blocks $D$ and $U$, then rotate them into singlet/triplet form. Finally compare the two results with PySCF's TDA solver.

The LiH embedding remains the notebook's response example. This H₂ calculation checks the form of the **isolated closed-shell CV pair channel** in LDA. A full version of the paper's fragment test also checks the dimer spin multiplets and the size of their common offset at finite separation.

```python
from pyscf import tdscf

h2 = gto.M(atom="H 0 0 0; H 0 0 0.74", basis="sto-3g", verbose=0)
h2_mf = dft.RKS(h2, xc="LDA,VWN").run()
assert h2_mf.converged
ao_h2 = ni.eval_ao(h2, h2_mf.grids.coords)
phi_h2 = np.einsum("gu,up->gp", ao_h2, h2_mf.mo_coeff)
rho_total_h2 = ni.eval_rho(h2, ao_h2, h2_mf.make_rdm1(), xctype="LDA", hermi=1)
_, _, f_h2, _ = ni.eval_xc_eff(
    h2_mf.xc, np.stack([rho_total_h2 / 2] * 2), deriv=2, spin=1
)
pair_weights = h2_mf.grids.weights * (phi_h2[:, 0] * phi_h2[:, 1])**2
faa, fab, fba, fbb = [
    np.dot(pair_weights, f_h2[s, 0, t, 0]) for s, t in product((0, 1), repeat=2)
]
J_h2 = ao2mo.kernel(h2, h2_mf.mo_coeff, compact=False).reshape((2,) * 4)[0, 1, 0, 1]
gap_h2 = h2_mf.mo_energy[1] - h2_mf.mo_energy[0]
D_h2 = gap_h2 + J_h2 + faa
U_h2 = J_h2 + fab
rotate = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
transverse_h2 = (faa - fab - fba + fbb) / 2
expected = np.array([gap_h2 + transverse_h2 + 2 * J_h2 + fab + fba,
                     gap_h2 + transverse_h2])
assert_allclose(rotate.T @ [[D_h2, U_h2], [U_h2, D_h2]] @ rotate,
                np.diag(expected), atol=1e-12)
for label, singlet, energy in zip(("Singlet", "Triplet"), (True, False), expected):
    tda = tdscf.TDA(h2_mf)
    tda.singlet, tda.nstates = singlet, 1
    roots, _ = tda.kernel()
    assert tda.converged[0]
    assert_allclose(roots[0], energy, atol=1e-10)
    print(f"H2 {label:7s}: pair formula {energy:.10f} Eh | PySCF TDA {roots[0]:.10f} Eh")
```

```text
H2 Singlet: pair formula 0.9717624333 Eh | PySCF TDA 0.9717624333 Eh
H2 Triplet: pair formula 0.6491268183 Eh | PySCF TDA 0.6491268183 Eh
```

## Eq. (7) — Build the transverse coupling from $P$ to $Q$

```math
\begin{aligned}
\Delta K_{QP}[\mu,\nu]
&=w_{\mu\nu}
\left\langle\mu\left|
\sum_{i\in C,\,a\in V}\sum_{(p,q)\in\mathcal F}
k_{ia,pq}\,\mathcal N\left(
\hat{\mathbf S}_{ai}\cdot\hat{\mathbf S}_{pq}
+\hat{\mathbf S}_{pq}\cdot\hat{\mathbf S}_{ai}
\right)\right|\nu\right\rangle,\\[0pt]
\mathcal F&=(C\times O)\cup(O\times O)\cup(O\times V),\\[0pt]
w_{\mu\nu}&=\begin{cases}
1/\sqrt{2}&\nu\in OO,\\[0pt]
1&\text{otherwise},
\end{cases}
\qquad \mu\in Q,\quad \nu\in P.
\end{aligned}
\tag{7}
```

$`\mathcal N`$ normal-orders with respect to the $`M_S=+1`$ determinant. For an occupied reference orbital, $`\mathcal N(a^\dagger_u a_u)=a^\dagger_u a_u-1`$. The helper moves particle–hole creators to the left, records the fermion sign, and drops contractions. We check that convention on the number operator and on a four-operator product of distinct reference occupations.

Then add the two ordered spin products for each orbital-index combination. Project with $`Q^\mathsf{T}OP`$, so the bra comes from $Q$ and the ket from $P$. The $OO$ weight scales the **columns**, because it depends on the ket. The check compares the weighted and unweighted columns.

```python
number_word = ((2*i, True), (2*i, False))
ordinary_number = fermion_word_matrix(determinants, number_word)
normal_number = fermion_word_matrix(determinants, number_word, reference_plus)
assert_allclose(normal_number, ordinary_number - np.eye(len(determinants)))
second_word = ((2*o1, True), (2*o1, False))
second_normal = fermion_word_matrix(determinants, second_word, reference_plus)
normal_product = fermion_word_matrix(determinants, number_word + second_word, reference_plus)
assert_allclose(normal_product, np.einsum("ij,jk->ik", normal_number, second_normal))

F_pairs = (list(product((i,), somo)) + list(product(somo, somo))
           + list(product(somo, (a,))))
op_qp = np.zeros_like(S2)
for p, q in F_pairs:
    forward = spin_dot(determinants, a, i, p, q, reference_plus)
    reverse = spin_dot(determinants, p, q, a, i, reference_plus)
    op_qp += k[i, a, p, q] * (forward + reverse)

delta_k_qp, oo_columns = {}, {}
for spin, (p_csf, labels) in P.items():
    q_csf = Q[spin][0]
    oo_columns[spin] = np.array([kind == "OO" for kind, _, _ in labels])
    raw = project(op_qp, q_csf, p_csf)
    weights_p = np.where(oo_columns[spin], 1 / np.sqrt(2), 1)
    delta_k_qp[spin] = raw * weights_p
    assert delta_k_qp[spin].shape == (q_csf.shape[1], p_csf.shape[1])
    assert_allclose(delta_k_qp[spin][:, oo_columns[spin]] * np.sqrt(2),
                    raw[:, oo_columns[spin]], atol=1e-13)
    assert_allclose(delta_k_qp[spin][:, ~oo_columns[spin]], raw[:, ~oo_columns[spin]])
print("Eq. (7): reference normal ordering, QP shape, and OO column weight verified.")
```

```text
Eq. (7): reference normal ordering, QP shape, and OO column weight verified.
```

### Under the hood — Why the ordering and the $`1/\sqrt{2}`$ appear in different places

A spin product is a sum of four-operator fermion strings. In a determinant reference, creating an electron in an empty orbital creates a particle, and annihilating an electron in an occupied orbital creates a hole. Those are both **reference creators** and go to the left during normal ordering. Moving one past a reference annihilator changes the sign. Terms generated as contractions by anticommutation are dropped in the normal-ordered product. For an occupied bit, this is the step from $`a^\dagger_u a_u`$ to $`-a_u a^\dagger_u=a^\dagger_u a_u-1`$.

The $`1/\sqrt{2}`$ is a response-basis normalization from the inherited formulation. Apply it once, after accumulating the operator and projecting, to an $OO$ column. To see one element end to end, pick a nonzero singlet $OO$ column below and reconstruct that element as a sum of separate orbital-index terms. Each line is one value of $(p,q)$ from $`\mathcal F`$.

```python
q_csf, p_csf = Q[0][0], P[0][0]
oo_idx = np.flatnonzero(oo_columns[0])
row, local_col = np.unravel_index(
    np.abs(delta_k_qp[0][:, oo_idx]).argmax(), (q_csf.shape[1], len(oo_idx))
)
col = oo_idx[local_col]
terms = []
for p, q in F_pairs:
    Npq = (spin_dot(determinants, a, i, p, q, reference_plus)
           + spin_dot(determinants, p, q, a, i, reference_plus))
    scalar = np.einsum("d,de,e->", q_csf[:, row], Npq, p_csf[:, col])
    terms.append(k[i, a, p, q] * scalar / np.sqrt(2))
assert_allclose(sum(terms), delta_k_qp[0][row, col], atol=1e-13)
for (p, q), term in zip(F_pairs, terms):
    if abs(term) > 1e-10:
        print(f"({names[p]}, {names[q]}) -> {term:+.8e} Eh")
print(f"Sum for singlet QP[{row},{col}]: {sum(terms):+.8e} Eh")
```

```text
(O1, O1) -> -8.45649615e-04 Eh
(O2, O2) -> -1.63872763e-03 Eh
Sum for singlet QP[0,1]: -2.48437725e-03 Eh
```

## Eq. (8) — Add the spin-averaged semilocal mixed Fock term

```math
\begin{aligned}
C_{\mathrm{mix}}[\mu,\nu]
&=w_{\mu\nu}\left\langle\mu\left|
\tfrac12\sum_{i\in C,\,a\in V}\Sigma_{ia}
(\hat E_{ai}+\hat E_{ia})\right|\nu\right\rangle,\qquad
\mu\in Q,\ \nu\in OO,\\[0pt]
\hat E_{pq}&=\sum_{\sigma} a^\dagger_{p\sigma}a_{q\sigma},\\[0pt]
\Sigma_{ia}&=k_{ia,11}+k_{ia,22}=\langle i|v_{\mathrm{xc}}^\alpha-v_{\mathrm{xc}}^\beta|a\rangle,\\[0pt]
F^{\mathrm{nc-CV}}_{\mathrm{mix}}&=F_{ia}^\beta+\tfrac12\Sigma_{ia}.
\end{aligned}
\tag{8}
```

Check the scalar identity for $`\Sigma`$ by independently integrating the semilocal potentials in PySCF. Build $`\hat E_{ai}`$ by adding two transfers, one for alpha and one for beta. For each transfer the rightmost operator removes an electron at $i$, then the left operator creates an electron at $a$. The transpose gives $`\hat E_{ia}`$. The zero column weight outside $OO$ restricts the correction to the required couplings. In the assembly we use the response-matrix form of the correction.

```python
vxc_ao = ni.nr_uks(mol, mf.grids, mf.xc, dm_plus, hermi=1)[2]
delta_v_mo = np.einsum("up,uv,vq->pq", C, vxc_ao[0] - vxc_ao[1], C)
sigma = k[:, :, o1, o1] + k[:, :, o2, o2]
assert_allclose(sigma, delta_v_mo, atol=1e-10, rtol=0)
F_mix = F_mo[1, i, a] + 0.5 * sigma[i, a]

E_ai = sum(fermion_word_matrix(determinants, ((2*a + spin, True), (2*i + spin, False)))
           for spin in (0, 1))
op_mix = 0.5 * sigma[i, a] * (E_ai + E_ai.T)
c_mix_qp = {}
for spin, (p_csf, _) in P.items():
    c_mix_qp[spin] = project(op_mix, Q[spin][0], p_csf) * np.where(
        oo_columns[spin], 1 / np.sqrt(2), 0
    )
    assert_allclose(c_mix_qp[spin][:, ~oo_columns[spin]], 0)
print(f"Eq. (8): max kernel–potential difference = {np.max(np.abs(sigma-delta_v_mo)):.2e} Eh.")
```

```text
Eq. (8): max kernel–potential difference = 7.39e-13 Eh.
```

### Under the hood — Derive the kernel–potential identity in this example

The paired closed orbital contributes equal alpha and beta densities. Therefore the reference magnetization comes from the two SOMOs:
```math
m(\mathbf r)=\rho_\alpha(\mathbf r)-\rho_\beta(\mathbf r)
=\phi_{O_1}^2(\mathbf r)+\phi_{O_2}^2(\mathbf r).
```
Using the LDA kernel in Eq. (2),
```math
\begin{aligned}
\sum_{n=1}^2 k_{ia,O_nO_n}
&=\int\eta_{ia}(\mathbf r)W(\mathbf r)
\left[\phi_{O_1}^2(\mathbf r)+\phi_{O_2}^2(\mathbf r)\right]d\mathbf r\\[0pt]
&=\int\eta_{ia}(\mathbf r)(v^\alpha_{\rm xc}-v^\beta_{\rm xc})(\mathbf r)\,d\mathbf r.
\end{aligned}
```
The original mixed term uses the beta Fock element. Adding half the *semilocal* spin-potential difference sends $`v^\beta_{\rm xc}`$ to $`(v^\alpha_{\rm xc}+v^\beta_{\rm xc})/2`$. The Hartree, one-electron, and exact-exchange parts of the inherited Fock expression keep their original coefficients. This also explains why replacing the full beta Fock matrix by a spin average would be a different operation.

```python
magnetization_from_somos = phi[:, o1]**2 + phi[:, o2]**2
assert_allclose(m, magnetization_from_somos, atol=2e-10)
vxc_mo = np.einsum("up,suv,vq->spq", C, vxc_ao, C, optimize=True)
assert_allclose(vxc_mo[1, i, a] + sigma[i, a] / 2,
                0.5 * (vxc_mo[0, i, a] + vxc_mo[1, i, a]), atol=1e-10)
print("Beta mixed Fock element:", F_mo[1, i, a])
print("Semilocal correction:", sigma[i, a] / 2)
print("Corrected mixed element:", F_mix)
```

```text
Beta mixed Fock element: -0.0006410511297003096
Semilocal correction: 0.0006410594219907753
Corrected mixed element: 8.292290465611654e-09
```

## Eq. (9) — Build the inter-reference spin-pairing correction

```math
\begin{aligned}
\Delta C^{\mathrm{pair}}_{\mathrm{CO}(j,O_r),\,\mathrm{CO}(i,O_c)}
&=\varepsilon_{rc}\,k_{ji,O_{\bar c}O_{\bar r}},\\[0pt]
\Delta C^{\mathrm{pair}}_{\mathrm{OV}(O_r,b),\,\mathrm{OV}(O_c,a)}
&=\varepsilon_{rc}\,k_{ab,O_{\bar r}O_{\bar c}},\\[0pt]
\varepsilon_{rc}&=\begin{cases}+1&r=c,\\-1&r\ne c.\end{cases}
\end{aligned}
\tag{9}
```

A bar selects the other SOMO. In code this is a dictionary lookup. For a $CO$ row with $`O_1`$ and a column with $`O_2`$, the index sign is $-1$ and the kernel entry is $`k_{ii,O_1O_2}`$. The $OV$ expression uses the complementary labels in the order shown above. Since the loops fill only the CO–CO and OV–OV blocks, the mixed block remains zero. The separate sign for total singlets and triplets is applied in Eq. (10).

This exercise tabulates the correction in the paper's labeled slots. Use a common phase convention for this correction, the CSFs, and all parent blocks in a numerical reproduction.

```python
other = {o1: o2, o2: o1}
delta_c = {}
for spin, (p_csf, labels) in P.items():
    correction = np.zeros((p_csf.shape[1], p_csf.shape[1]))
    co = {orb: row for row, (kind, orb, _) in enumerate(labels) if kind == "CO"}
    ov = {orb: row for row, (kind, orb, _) in enumerate(labels) if kind == "OV"}
    for r, col_somo in product(somo, repeat=2):
        sign = 1 if r == col_somo else -1
        correction[co[r], co[col_somo]] = sign * k[i,i,other[col_somo],other[r]]
        correction[ov[r], ov[col_somo]] = sign * k[a,a,other[r],other[col_somo]]
    assert_allclose(correction[co[o1], co[o2]], -k[i,i,o1,o2], atol=1e-13)
    assert_allclose(correction[ov[o1], ov[o1]], k[a,a,o2,o2], atol=1e-13)
    assert_allclose(correction[np.ix_(list(co.values()), list(ov.values()))], 0)
    assert_allclose(correction, correction.T, atol=1e-13)
    delta_c[spin] = correction
print("Eq. (9): off-diagonal sign, other-SOMO lookup, and zero cross block verified.")
```

```text
Eq. (9): off-diagonal sign, other-SOMO lookup, and zero cross block verified.
```

### Under the hood — Where the opposite singlet and triplet signs come from

If the two reference channels have the same intra-reference response $A$ and inter-reference coupling $`C_{\rm pair}`$, the combined operator has the form
```math
\begin{pmatrix}A&C_{\rm pair}\\C_{\rm pair}&A\end{pmatrix}.
```
Passing to equal and opposite reference combinations gives $`A+C_{\rm pair}`$ and $`A-C_{\rm pair}`$, assigned respectively to the triplet and singlet in the paper's convention. Thus adding $`\Delta C_{\rm pair}`$ changes their separation in opposite directions. This sign is separate from the sign $`\varepsilon_{rc}`$ inside Eq. (9).

One way to see the semilocal pairing contribution is to expand the spin energy at fixed total density. If $`x=\phi_p^2`$ and $`y=\phi_q^2`$, compare magnetizations $x+y$ and $x-y$. At quadratic order, with magnetization Hessian $`\mathcal H_m`$,
```math
\tfrac12\langle x+y,\mathcal H_m(x+y)\rangle
-\tfrac12\langle x-y,\mathcal H_m(x-y)\rangle
=2\langle x,\mathcal H_m y\rangle.
```
The self terms cancel and the cross term survives. At the unmagnetized expansion point, $`W=2\mathcal H_m`$ in the normalization used here. This illustrates why there is a semilocal spin-pairing term even at $`c_{\mathrm{HF}}=0`$. The paper's inter-reference correction is a second-order approximation to this mechanism.

```python
A_scalar = F_mo[1,o1,o1]-F_mo[0,i,i]
first_co = next(j for j, (kind, _, _) in enumerate(P[0][1]) if kind == "CO")
C_scalar = delta_c[0][first_co, first_co]
reference_channels = np.array([[A_scalar, C_scalar], [C_scalar, A_scalar]])
reference_rotation = np.array([[1., 1.], [1., -1.]]) / np.sqrt(2)
separated = reference_rotation.T @ reference_channels @ reference_rotation
assert_allclose(separated, np.diag([A_scalar + C_scalar, A_scalar - C_scalar]), atol=1e-13)
assert_allclose(np.trace(separated), 2 * A_scalar)
print(f"Local reference rotation: triplet shift {C_scalar:+.8f}, singlet shift {-C_scalar:+.8f} Eh")
```

```text
Local reference rotation: triplet shift -0.01151871, singlet shift +0.01151871 Eh
```

## Eq. (10) — Assemble and solve the TDA matrix

```math
\begin{aligned}
A^\Gamma_{PP}
&=\Pi_P\left[A^\Gamma_{\mathrm{col}}+\Delta K^\Gamma\right]\Pi_P+\Delta C_{\mathrm{pair}}^\Gamma,\\[0pt]
A^\Gamma_{QQ}
&=A_{QQ}^{\Gamma,\mathrm{CV}}+\Delta K_Q^\Gamma+\Delta J_Q^\Gamma,\\[0pt]
A^\Gamma_{PQ}
&=A_{PQ}^{\Gamma,\mathrm{CV}}+\Delta K_{PQ}^\Gamma+C_{\mathrm{mix}}^\Gamma,\qquad
A^\Gamma_{QP}=(A^\Gamma_{PQ})^\mathsf{T},\\[0pt]
\Delta C_{\mathrm{pair}}^T&=+\Delta C_{\mathrm{pair}},\qquad
\Delta C_{\mathrm{pair}}^S=-\Delta C_{\mathrm{pair}}.
\end{aligned}
\tag{10}
```
```math
(\Delta K_Q^\Gamma)_{ia,jb}=(\Delta K_Q^{\Gamma,O})_{ia,jb}
+k_{ia,jb}\mathbf 1_\Gamma,\qquad
A^\Gamma=
\begin{pmatrix}
A^\Gamma_{PP} & A^\Gamma_{PQ}\\[0pt]
A^\Gamma_{QP} & A^\Gamma_{QQ}
\end{pmatrix},\qquad
A^\Gamma X_n^\Gamma=\omega_n^\Gamma X_n^\Gamma.
```

Here $`\Gamma`$ selects total singlet or triplet. Check the shapes before adding: $PQ$ has $`n_P`$ rows and $`n_Q`$ columns, while Eqs. (7) and (8) constructed $QP$ matrices. Transpose those corrections. With one CV pair the transition-density term is $`k_{ia,ia}`$ times the identity.

### An independent molecular control for the parent slots

The full method imports the collinear, nc-MRSF and CV-MRSF terms of its Table 1. We have no verified native export of those parent matrices in the same CSF convention. We can test every addition against a separate, exactly defined electronic-structure problem. In this control only, form the spin-free four-orbital Hamiltonian from the **bare** one-electron integrals and full Coulomb integrals of LiH. Sum ordered fermion words as in Chapter 10, using the same determinant ordering as our spin projectors. Reference it to the expectation in the lowered triplet built from the two open orbitals.

```math
H'=H_{\rm el}-\langle T_0|H_{\rm el}|T_0\rangle I,\qquad
B_{XY}=U_X^TH'U_Y,\qquad X,Y\in\{P,Q\}.
```

Nuclear repulsion cancels at this fixed geometry. The projected blocks must agree with a single projection on the concatenated basis. Check the unprojected electronic ground energy against PySCF FCI in **these four orbitals**. The control uses Coulomb interaction at full strength and omits dynamic response outside the selected space. Adding density-functional increments to this control can double count interactions. Use only differences of assembled blocks and residuals as tests.

```python
from pyscf import fci
h_active = C.T@mf.get_hcore()@C
H = np.zeros_like(S2)
for p,q in product(range(4),repeat=2):
    for t in (0,1):
        H += h_active[p,q]*fermion_word_matrix(determinants,((2*p+t,True),(2*q+t,False)))
    for r,s in product(range(4),repeat=2):
        for t,b in product((0,1),repeat=2):
            word = ((2*p+t,True),(2*r+b,True),(2*s+b,False),(2*q+t,False))
            H += .5*eri[p,q,r,s]*fermion_word_matrix(determinants,word)
assert_allclose(H,H.T,atol=1e-12)
assert_allclose(H@S2,S2@H,atol=1e-12)
efci,_ = fci.direct_spin1.kernel(h_active,eri,4,(2,2),tol=1e-12)
assert_allclose(np.linalg.eigvalsh(H)[0],efci,atol=1e-10,rtol=0)
T0 = P[1][0][:,0]
assert_allclose(S2@T0,2*T0,atol=1e-13)
H_relative = H-(T0@H@T0)*np.eye(len(H))
print('Active electronic FCI energy',efci,'triplet determinant energy',T0@H@T0)
```

```text
Active electronic FCI energy -8.873376467728066 triplet determinant energy -8.754489171593866
```

### Separate the assembly interface from the control

The function takes three parent blocks. Its inputs stand for the full inherited terms before the listed increments. In the loop below they are replaced by the independently computed control blocks. Verify the increments separately in each spin sector, including the transpose of the rectangular coupling.

```python
def assemble(spin, parent_pp, parent_qq, parent_pq):
    pair_sign = -1 if spin == 0 else +1
    pp = parent_pp + pair_sign * delta_c[spin]
    qq = parent_qq + delta_k_somo[spin] + T * np.eye(parent_qq.shape[0]) + delta_j_q[spin]
    pq = parent_pq + delta_k_qp[spin].T + c_mix_qp[spin].T
    return np.block([[pp, pq], [pq.T, qq]])

for spin in (0, 1):
    n_p, n_q = P[spin][0].shape[1], Q[spin][0].shape[1]
    Up,Uq = P[spin][0],Q[spin][0]
    parent_pp = Up.T@H_relative@Up
    parent_qq = Uq.T@H_relative@Uq
    parent_pq = Up.T@H_relative@Uq
    both = np.column_stack((Up,Uq))
    assert_allclose(both.T@both,np.eye(n_p+n_q),atol=1e-12)
    assert_allclose(both.T@H_relative@both,
                    np.block([[parent_pp,parent_pq],[parent_pq.T,parent_qq]]),atol=1e-12)
    A = assemble(spin, parent_pp, parent_qq, parent_pq)
    assert A.shape == (n_p + n_q, n_p + n_q)
    assert_allclose(A, A.T, atol=1e-13)
    assert_allclose(A[:n_p, n_p:] - parent_pq, delta_k_qp[spin].T + c_mix_qp[spin].T, atol=1e-13)
    assert_allclose(A[n_p:, n_p:] - parent_qq,
                    delta_k_somo[spin] + T * np.eye(n_q) + delta_j_q[spin], atol=1e-13)
    assert_allclose(A[:n_p, :n_p] - parent_pp, (-1 if spin == 0 else 1) * delta_c[spin], atol=1e-13)
    omega, vectors = np.linalg.eigh(A)
    assert_allclose(np.einsum("ij,jk->ik", A, vectors), vectors * omega, atol=1e-12)
    print(f"Eq. (10), total S={spin}: {A.shape} matrix, block signs and eigenpair verified.")
```

```text
Eq. (10), total S=0: (11, 11) matrix, block signs and eigenpair verified.
Eq. (10), total S=1: (10, 10) matrix, block signs and eigenpair verified.
```

### Under the hood — Trace the response corrections through one eigenvector

Write an eigenvector as $`(x_P,x_Q)`$. The matrix equation can be read as two coupled equations:
```math
A_{PP}x_P+A_{PQ}x_Q=\omega x_P,\qquad
A_{QP}x_P+A_{QQ}x_Q=\omega x_Q.
```
This makes the roles of the paper's terms visible. Eq. (9) enters $PP$. Eqs. (4)–(6) enter $QQ$. Eqs. (7) and (8) connect the two spaces through $PQ$ and $QP$. An eigenvector can feel a change in a different block when it contains components in both spaces.

For a normalized eigenvector, $`\omega=x^\mathsf{T}Ax`$. For these real matrices,
```math
\omega=
x_P^\mathsf{T}A_{PP}x_P+
x_Q^\mathsf{T}A_{QQ}x_Q+
2x_P^\mathsf{T}A_{PQ}x_Q.
```
The factor of two combines the transposed coupling blocks. This identity lets you check how the block assembly acts on a state, beyond checking the shape of $A$.

```python
# The previous loop ends with the control triplet sector.
state = vectors[:, 0]
x_p, x_q = state[:n_p], state[n_p:]
e_pp = np.einsum("i,ij,j->", x_p, A[:n_p, :n_p], x_p)
e_qq = np.einsum("i,ij,j->", x_q, A[n_p:, n_p:], x_q)
e_pq = 2 * np.einsum("i,ij,j->", x_p, A[:n_p, n_p:], x_q)
assert_allclose(e_pp + e_qq + e_pq, omega[0], atol=1e-12)
print(f"Control triplet root: P weight={x_p @ x_p:.6f}, Q weight={x_q @ x_q:.6f}")
print(f"PP {e_pp:+.8f} + QQ {e_qq:+.8f} + PQ/QP {e_pq:+.8f} = {omega[0]:+.8f} Eh")
```

```text
Control triplet root: P weight=0.999832, Q weight=0.000168
PP -0.00397318 + QQ +0.00039398 + PQ/QP -0.00078942 = -0.00436863 Eh
```

### View the signed corrections by matrix block

The heatmap uses the control triplet from the previous cell. Here we display the **change relative to the parent blocks**. Rows and columns up through $`n_P`$ belong to $P$ and the rest belong to $Q$. The top-left block shows the spin-pairing change. The bottom-right shows the kernel and charge changes inside the completed CV space. The other two blocks show the transverse and mixed Fock changes, which appear as matching transposes.

The figure cell is optional. The printed maximum in each block gives the same scale information in environments without Matplotlib.

```python
parent_full = np.block([[parent_pp, parent_pq], [parent_pq.T, parent_qq]])
correction = (A - parent_full) * 1000  # mEh
print("Max |correction|, PP/PQ/QQ (mEh):", [
    round(float(np.max(np.abs(block))), 4)
    for block in (correction[:n_p,:n_p], correction[:n_p,n_p:], correction[n_p:,n_p:])
])
try:
    from matplotlib.figure import Figure
    from IPython.display import Image, display
    from io import BytesIO
except ImportError:
    print("Install Matplotlib to display the optional heatmap.")
else:
    fig = Figure(figsize=(6, 5), layout="constrained")
    ax = fig.subplots()
    magnitude = np.max(np.abs(correction))
    im = ax.imshow(correction, cmap="RdBu_r", vmin=-magnitude, vmax=magnitude)
    ax.axhline(n_p - 0.5, color="0.25", linewidth=1)
    ax.axvline(n_p - 0.5, color="0.25", linewidth=1)
    centers = [(n_p - 1) / 2, n_p + (n_q - 1) / 2]
    ax.set_xticks(centers, ["P", "Q"])
    ax.set_yticks(centers, ["P", "Q"])
    ax.set(xlabel="Ket subspace", ylabel="Bra subspace",
           title="Control triplet: response-matrix correction")
    fig.colorbar(im, ax=ax, label="Change (mEh)")
    with BytesIO() as png:
        fig.savefig(png, format="png", dpi=135)
        display(Image(data=png.getvalue(), alt="Signed triplet corrections separated into PP, PQ, QP and QQ matrix blocks."))
```

```text
Max |correction|, PP/PQ/QQ (mEh): [97.3043, 4.793, 128.8735]
```

![Signed changes to the triplet response matrix by spin block](figures/16-nc-cv-mrsf-1.png)

### Covariance test on the assembled triplet

A change of coordinates within Q must leave the spectrum unchanged. Change every block consistently, including rectangular couplings. Then deliberately omit the coupling transformation.

```python
R_q,_ = np.linalg.qr(np.random.default_rng(7).normal(size=(n_q,n_q)))
Bpp,Bpq,Bqq = A[:n_p,:n_p],A[:n_p,n_p:],A[n_p:,n_p:]
rotated = np.block([[Bpp,Bpq@R_q],[R_q.T@Bpq.T,R_q.T@Bqq@R_q]])
assert_allclose(np.linalg.eigvalsh(rotated),omega,atol=1e-12)
broken = np.block([[Bpp,Bpq],[Bpq.T,R_q.T@Bqq@R_q]])
print('Largest error after inconsistent rotation (Eh)',max(abs(np.linalg.eigvalsh(broken)-omega)))
```

```text
Largest error after inconsistent rotation (Eh) 0.061589221483130174
```

### Interpretation and source audit

The spin operators, closed-shell pair limit, reference subtraction, projected Hamiltonian, block increments and eigenpair residuals test different pieces of the implementation. Orthogonality does not prove the relative phases of independently supplied matrices. A production comparison must use a matched phase convention for all CSFs, including Eq. (9), and matched inherited blocks. Compare [PySCF's numerical integration](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py), [spin operator](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/spin_op.py) and [FCI solver](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/fci/direct_spin1.py) with Eqs. (1)–(10) and Table 1 of the [preprint](https://doi.org/10.26434/chemrxiv.15012024/v1).

**Investigation.** Right-multiply the Q basis by an orthogonal matrix. Transform the QQ terms on both sides and PQ on the right. Check unchanged eigenvalues and sector weights. Repeat with one term left untransformed to expose the danger of a hidden basis mismatch.

[Continue to 17 · Relaxed MRSF gradients and the adjoint equation](https://github.com/Dilawars9/inside-dft/blob/main/chapters/17-mrsf-gradients.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
