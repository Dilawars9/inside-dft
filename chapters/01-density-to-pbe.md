# From molecular orbitals to a working PBE functional
**A numerical walkthrough in PySCF** &nbsp; • &nbsp; H₂ at 0.74 Å &nbsp; • &nbsp; 6-31G &nbsp; • &nbsp; real, closed-shell restricted Kohn–Sham (RKS)

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-density-to-pbe.ipynb) · [Course home](https://github.com/Dilawars9/inside-dft) · [Read chapter](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-density-to-pbe.ipynb)

How does changing a molecular orbital change the energy and then the orbital itself? Follow one calculation around the loop.

```math
C, f_i \longrightarrow D \longrightarrow n,\nabla n
\longrightarrow E_{xc},V^{xc} \longrightarrow F \longrightarrow C_{\rm new}.
```

First we take converged orbitals to inspect actual numbers. Then we implement both parts of PBE with NumPy, reconstruct the Kohn–Sham matrix, and start from a core Hamiltonian guess.

**Run in order.** Sections 1–4 explain the density. Section 5 gives a complete exchange-only LDA example. Sections 6–9 build full PBE. Sections 10–12 close the loop. Sections 13–15 cover hybrids, source code and a numerical challenge. We use atomic units unless labelled otherwise. Dependencies are PySCF, NumPy, SciPy, Matplotlib and IPython.

**In Colab**, connect a CPU runtime and choose **Runtime → Run all**. The first cell installs PySCF in Colab if necessary. For a local kernel, follow the [setup guide](https://github.com/Dilawars9/inside-dft#run-locally) first.

```python
import sys
from importlib.metadata import version, PackageNotFoundError

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ:
    import subprocess
    try:
        installed = version('pyscf')
    except PackageNotFoundError:
        installed = None
    if installed != '2.15.0':
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pyscf==2.15.0'])
```

```python
import numpy as np
from scipy.linalg import eigh
from IPython.display import display, Image
from io import BytesIO
from matplotlib.figure import Figure
import pyscf
from pyscf import gto, dft, lib
from pyscf.dft import numint, libxc

np.set_printoptions(precision=7, suppress=True)
def check(a, b, tol=1e-10):
    np.testing.assert_allclose(a, b, atol=tol, rtol=0)

mol = gto.M(atom='H 0 0 -0.37; H 0 0 0.37', unit='Angstrom',
            basis='6-31g', spin=0, charge=0, verbose=0)

def setup(xc):
    m = dft.RKS(mol)
    m.xc = xc
    m.grids.level = 2
    m.small_rho_cutoff = 0
    m.conv_tol = 1e-12
    m.conv_tol_grad = 1e-9
    m.chkfile = None
    return m

mf = setup('PBE').run()
assert mf.converged
xyz, w = mf.grids.coords, mf.grids.weights
print('PySCF', pyscf.__version__, '   Libxc', libxc.__version__)
print('AO labels', mol.ao_labels())
print('Grid points', len(w), '   PBE total energy (Eh)', mf.e_tot)
```

```text
PySCF 2.15.0    Libxc 7.1.2
AO labels ['0 H 1s    ', '0 H 2s    ', '1 H 1s    ', '1 H 2s    ']
Grid points 10744    PBE total energy (Eh) -1.1619043740635837
```

## 1 · From Gaussian primitives to atomic orbitals

The four basis functions here are contracted $s$ functions. At a center $`\mathbf R_A`$,

```math
g_p(\mathbf r)=\left(\frac{2\alpha_p}{\pi}\right)^{3/4}
 e^{-\alpha_p |\mathbf r-\mathbf R_A|^2},\qquad
\chi_\mu(\mathbf r)=\sum_p d_{\mu p}g_p(\mathbf r).
```

The basis supplies exponents $`\alpha_p`$ and contraction coefficients $`d_{\mu p}`$. SCF determines a different set of coefficients $`C_{\mu i}`$, mixing these contracted functions into molecular orbitals. Higher angular momentum needs angular factors too.

The integration grid has coordinates $`\mathbf r_g`$ in bohr and weights $`w_g`$ in bohr³. PySCF combines atom-centered radial and angular grids and partitions their contributions. Here we reproduce the first AO on the entire grid.

```python
A = numint.eval_ao(mol, xyz)  # A[g, mu]
alpha = mol.bas_exp(0)
d = mol.bas_ctr_coeff(0)[:, 0]
R = mol.atom_coord(mol.bas_atom(0))
r2 = np.sum((xyz - R)**2, axis=1)
primitives = (2*alpha/np.pi)**0.75 * np.exp(-r2[:, None]*alpha)
chi0 = np.sum(primitives*d, axis=1)
print('Exponents', alpha, '\nContraction coefficients', d)
print('AO array shape', A.shape)
print('Largest AO error', np.max(abs(chi0 - A[:, 0])))
check(chi0, A[:, 0])
```

```text
Exponents [18.731137   2.8253937  0.6401217]
Contraction coefficients [0.0334946 0.2347269 0.8137573]
AO array shape (10744, 4)
Largest AO error 1.1102230246251565e-16
```

## 2 · How orbitals become density

In an AO basis the Kohn–Sham equation is $`FC=SC\varepsilon`$, where $`S_{\mu\nu}=\int\chi_\mu\chi_\nu\,d^3r`$ and $C^TSC=I$. Each **column** of $C$ represents one MO. Each **row** of $A$ contains the AO values at one point.

```math
\psi_i(\mathbf r_g)=\sum_\mu A_{g\mu} C_{\mu i},
\qquad n_g=\sum_i f_i |\psi_i(\mathbf r_g)|^2.
```

Here $`f_i`$ counts electrons in spatial orbital $i$. In H₂ the occupations are $(2,0,0,0)$, so $`n_g=2|\psi_1(\mathbf r_g)|^2`$. Within an MO we add amplitudes **before** squaring. Across MOs we add occupied densities. Expanding the square explains the density matrix,

```math
n_g=\sum_{\mu\nu} A_{g\mu}
\underbrace{\left(\sum_i C_{\mu i}f_i C_{\nu i}\right)}_{D_{\mu\nu}}
A_{g\nu},\qquad D=C\,\mathrm{diag}(f)C^T .
```

The off-diagonal terms include interference between basis functions. $D$ has two AO indices. The density $n$ has one grid index. PySCF's RKS density matrix already includes both spins.

```python
C, occ = mf.mo_coeff, mf.mo_occ
S = mf.get_ovlp()
psi = np.einsum('gm,mi->gi', A, C)  # A @ C
n_mo = np.sum(occ * psi**2, axis=1)
D = np.einsum('mi,i,ni->mn', C, occ, C)  # (C * occ) @ C.T
n = np.einsum('gm,mn,gn->g', A, D, A)
check(C.T @ S @ C, np.eye(C.shape[1]))
check(D, mf.make_rdm1())
check(n, n_mo)
check(n, numint.eval_rho(mol, A, D, xctype='LDA'))
print('MO coefficients (columns are MOs)\n', C)
print('Occupations', occ, '\nDensity matrix\n', D)
print('Maximum density difference', np.max(abs(n_mo-n)))
print('Tr(D) = %.9f    Tr(DS) = %.9f    grid integral = %.9f' %
      (np.trace(D), np.einsum('ij,ji', D, S), np.sum(w*n)))
check(np.sum(w*n), mol.nelectron, 1e-5)
```

```text
MO coefficients (columns are MOs)
 [[ 0.3328695  0.196578   0.7637557  1.1120738]
 [ 0.2664746  1.6219585 -0.68834   -1.4598226]
 [ 0.3328695 -0.196578   0.7637557 -1.1120738]
 [ 0.2664746 -1.6219585 -0.68834    1.4598226]]
Occupations [2. 0. 0. 0.]
Density matrix
 [[0.2216042 0.1774025 0.2216042 0.1774025]
 [0.1774025 0.1420175 0.1774025 0.1420175]
 [0.2216042 0.1774025 0.2216042 0.1774025]
 [0.1774025 0.1420175 0.1774025 0.1420175]]
Maximum density difference 2.220446049250313e-16
Tr(D) = 0.727243272    Tr(DS) = 2.000000000    grid integral = 1.999999944
```

**Why $`\mathrm{Tr}(DS)`$?** Integrating the product of two AOs gives $`S_{\mu\nu}`$. Thus $`N=\int n\,d^3r=\sum_{\mu\nu}D_{\mu\nu}S_{\nu\mu}`$. The grid integral has a small quadrature error.

### One point you can calculate by hand

At the bond midpoint add the four contributions to the occupied MO. Then square and multiply by two. Reversing the sign of the entire MO leaves the density unchanged.

```python
mid = numint.eval_ao(mol, np.zeros((1, 3)))[0]
terms = mid*C[:, 0]
print('AO                  value          C         value × C')
for label, a, c, term in zip(mol.ao_labels(), mid, C[:, 0], terms):
    print(f'{label:14s} {a:11.7f} {c:11.7f} {term:13.7f}')
print(f'Occupied MO = {sum(terms):.9f}')
print(f'Density = 2 × ({sum(terms):.9f})² = {2*sum(terms)**2:.9f} electrons/bohr³')
check(2*sum(terms)**2, np.einsum('i,ij,j', mid, D, mid))
```

```text
AO                  value          C         value × C
0 H 1s           0.3951480   0.3328695     0.1315327
0 H 2s           0.1676289   0.2664746     0.0446689
1 H 1s           0.3951480   0.3328695     0.1315327
1 H 2s           0.1676289   0.2664746     0.0446689
Occupied MO = 0.352403142
Density = 2 × (0.352403142)² = 0.248375949 electrons/bohr³
```

## 3 · A slice through the bond

Dashed lines mark the nuclei. The orange orbital is empty. Its node at the midpoint does not remove electrons from the ground-state density. Electron counts use the full three-dimensional grid.

```python
z = np.linspace(-2, 2, 501)  # angstrom
line = np.zeros((len(z), 3))
line[:, 2] = z/lib.param.BOHR
line_mo = np.einsum('gm,mi->gi', numint.eval_ao(mol, line), C)
fig = Figure(figsize=(10, 3.2), layout='constrained')
left, right = fig.subplots(1, 2)
for ax in (left, right):
    for center in mol.atom_coords()[:, 2]*lib.param.BOHR:
        ax.axvline(center, color='#9caab6', lw=1, ls='--')
    ax.axhline(0, color='#bfc8cf', lw=.7)
    ax.set(xlabel='Position along the bond (Å)', xlim=(-2, 2))
    ax.spines[['top', 'right']].set_visible(False)
left.plot(z, line_mo[:, 0], color='#006985', label='Occupied MO')
left.plot(z, line_mo[:, 1], color='#ce631a', label='First empty MO')
left.set_ylabel('Amplitude (bohr$^{-3/2}$)')
left.legend(frameon=False, fontsize=9)
dens_line = np.sum(line_mo**2 * occ, axis=1)
right.fill_between(z, dens_line, color='#d2eee6')
right.plot(z, dens_line, color='#007a62', label='Total density')
right.set_ylabel('Density (electrons/bohr³)')
right.legend(frameon=False, fontsize=9)
buf = BytesIO()
fig.savefig(buf, format='png', dpi=130, bbox_inches='tight')
display(Image(data=buf.getvalue()))
```

![Occupied and empty orbitals and electron density along the H₂ bond](figures/01-density-to-pbe-1.png)

## 4 · What a GGA and a meta-GGA need

For a primitive $s$ Gaussian, $`\nabla g_p=-2\alpha_p(\mathbf r-\mathbf R_A)g_p`$. The MO coefficients are independent of position. Differentiate the AOs and reuse $C$,

```math
\nabla\psi_i=\sum_\mu C_{\mu i}\nabla\chi_\mu,\quad
\nabla n=2\sum_i f_i\psi_i\nabla\psi_i,\quad
\sigma=\nabla n\cdot\nabla n.
```

The factor 2 here comes from differentiating a square. Occupations still appear. A common meta-GGA input is the positive kinetic energy density $`\tau=\tfrac12\sum_i f_i|\nabla\psi_i|^2`$. It depends on the orbital gradients individually.

`eval_ao(deriv=1)` stacks the value and three Cartesian derivatives. PySCF passes the four rows $`[n,n_x,n_y,n_z]`$ to the GGA evaluator, which can form $`\sigma`$.

```python
ao1 = numint.eval_ao(mol, xyz, deriv=1)
dA = ao1[1:]  # (3, grid, AO)
dpsi = np.einsum('agm,mi->agi', dA, C)
grad = 2*np.einsum('gi,agi,i->ag', psi, dpsi, occ)
sigma = np.sum(grad**2, axis=0)
tau = 0.5*np.einsum('agi,agi,i->g', dpsi, dpsi, occ)
rho = np.vstack((n, grad))
check(rho, numint.eval_rho(mol, ao1, D, xctype='GGA'))
mgga = numint.eval_rho(mol, ao1, D, xctype='MGGA', with_lapl=False)
check(tau, mgga[4])
print('AO values and derivatives', ao1.shape, '   GGA inputs', rho.shape)
print('Integral of tau (Eh)', np.sum(w*tau))
print('AO kinetic energy (Eh)', np.einsum('ij,ji', D, mol.intor('int1e_kin')))
check(np.sum(w*tau), np.einsum('ij,ji', D, mol.intor('int1e_kin')), 1e-5)
```

```text
AO values and derivatives (4, 10744, 4)    GGA inputs (4, 10744)
Integral of tau (Eh) 1.1452925459729966
AO kinetic energy (Eh) 1.145292714381151
```

## 5 · A complete first functional, Dirac LDA exchange

The [uniform electron gas exchange formula](https://journals.aps.org/pra/abstract/10.1103/PhysRevA.108.052803) supplies a local estimate. For spin-unpolarized density let $`C_x=\frac34(3/\pi)^{1/3}`$.

| Quantity | Formula | Role |
|---|---|---|
| Energy per electron | $`\epsilon_x=-C_x n^{1/3}`$ | `exc` at each point |
| Energy per volume | $`e_x=n\epsilon_x=-C_x n^{4/3}`$ | integrand |
| Potential | $`v_x=de_x/dn=-\frac43 C_x n^{1/3}`$ | `vrho` |

For each ordered AO pair, $`\partial n_g/\partial D_{\mu\nu}=A_{g\mu}A_{g\nu}`$. The chain rule gives

```math
E_x=\sum_g w_g n_g\epsilon_{x,g},\qquad
V^x_{\mu\nu}=\sum_g w_g v_{x,g} A_{g\mu}A_{g\nu}.
```

We hold the PBE density fixed to isolate the formula. The empty correlation side of `LDA_X,` selects exchange alone.

```python
Cx = 0.75*(3/np.pi)**(1/3)
eps_lda = -Cx*np.cbrt(n)
vx = (4/3)*eps_lda
Ex_lda = np.sum(w*n*eps_lda)
Vx_lda = np.einsum('g,gm,gn->mn', w*vx, A, A)
ni = dft.numint.NumInt()
_, Ex_ref, Vx_ref = ni.nr_rks(mol, mf.grids, 'LDA_X,', D)
check(Ex_lda, Ex_ref)
check(Vx_lda, Vx_ref)
print(f'LDA exchange on PBE density = {Ex_lda:.12f} Eh')
print('LDA exchange matrix (Eh)\n', Vx_lda)
check(np.einsum('ij,ji', D, Vx_lda), (4/3)*Ex_lda)
```

```text
LDA exchange on PBE density = -0.566231094468 Eh
LDA exchange matrix (Eh)
 [[-0.4625128 -0.2516218 -0.2161287 -0.2020824]
 [-0.2516218 -0.2452657 -0.2020824 -0.2203183]
 [-0.2161287 -0.2020824 -0.4625128 -0.2516218]
 [-0.2020824 -0.2203183 -0.2516218 -0.2452657]]
```

## 6 · PBE exchange adds a dimensionless gradient

A GGA evaluates $`e(n,\sigma)=n\epsilon(n,\sigma)`$. [Perdew, Burke and Ernzerhof](https://www.chem.uci.edu/~kieron/dft/pubs/PBE96.pdf) multiply local exchange by an enhancement factor. Write $q=s^2$ to avoid differentiating a square root at zero gradient.

```math
k_F=(3\pi^2 n)^{1/3},\quad q=\frac{\sigma}{4 k_F^2 n^2},\quad
F(q)=1+\kappa-\frac{\kappa}{1+\mu q/\kappa},\qquad
\epsilon_x=-C_x n^{1/3}F(q).
```

At constant density in space, $q=0$ and $F=1$. At large $q$ it saturates at $`1+\kappa`$. Because $`q\propto \sigma n^{-8/3}`$,

```math
F'=\frac{\mu}{(1+\mu q/\kappa)^2},\quad q_n=-\frac{8q}{3n},\quad q_\sigma=\frac1{4 k_F^2 n^2}.
```

Differentiate the **energy per volume** $`e_x=-C_x n^{4/3}F`$ with each other variable fixed,

```math
v_n^x=-C_x n^{1/3}\left(\frac43 F-\frac83 qF'\right),
\qquad v_\sigma^x=-C_x n^{4/3}F'q_\sigma.
```

```python
def pbe_x(n, sigma):   # positive n
    mu, kappa = 0.2195149727645171, 0.804
    kF = (3*np.pi**2*n)**(1/3)
    dq_ds = 1/(4*kF**2*n**2)  # derivative w.r.t. sigma
    q = sigma*dq_ds
    b = 1 + mu*q/kappa
    F = 1 + kappa - kappa/b
    Fp = mu/b**2
    lda = -Cx*np.cbrt(n)
    return lda*F, lda*(4*F-8*q*Fp)/3, n*lda*Fp*dq_ds
```

## 7 · PBE correlation from the same density

For unpolarized electrons PBE starts with a uniform-gas correlation energy per electron $u$ from the [Perdew–Wang parametrization](https://doi.org/10.1103/PhysRevB.45.13244). Here we use the modified precision of the leading coefficient in Libxc's PBE implementation. Let

```math
r_s=
\left(\frac{3}{4\pi n}\right)^{1/3},\quad
Q=2a\left(b_1\sqrt{r_s}+b_2r_s+b_3r_s^{3/2}+b_4r_s^2\right),
```

```math
u=-2a(1+a_1r_s)\ln(1+1/Q).
```

[The PBE gradient correction](https://www.chem.uci.edu/~kieron/dft/pubs/PBE96.pdf) uses a different scale from exchange. With $`\gamma=(1-\ln 2)/\pi^2`$, $`B=\beta/\gamma`$,

```math
k_s^2=4k_F/\pi,\quad y=t^2=\frac{\sigma}{4k_s^2 n^2},\qquad
L=\frac{B}{\exp(-u/\gamma)-1},\quad z=Ly,
```

```math
R(z)=\frac{1+z}{1+z+z^2},\qquad H=\gamma\ln(1+B y R),\qquad
\epsilon_c=u+H.
```

At zero gradient $H=0$. As the reduced gradient becomes very large $H$ approaches $-u$. The correction therefore cancels the uniform-gas correlation in this limit.

**Chain rule for the code below.** For either variable $`p=n,\sigma`$,

```math
r_{s,n}=-r_s/(3n),\qquad
u_n=-2a\left[a_1\ln(1+1/Q)-(1+a_1r_s)\frac{Q'}{Q(Q+1)}\right]r_{s,n},\quad u_\sigma=0,
```

```math
y_n=-7y/(3n),\quad y_\sigma=1/(4k_s^2 n^2),\quad
L_p=L(1+L/B)u_p/\gamma,\quad z_p=L_p y+L y_p,
```

```math
R'=-\frac{z(2+z)}{(1+z+z^2)^2},\qquad
H_p=\frac{\beta(R y_p+y R'z_p)}{1+B y R}.
```

Finally, $`v_n^c=\epsilon_c+n(u_n+H_n)`$ and $`v_\sigma^c=nH_\sigma`$. The function returns the energy per electron followed by these two partial derivatives.

```python
def pbe_c(n, sigma):
    a, a1 = 0.0310907, 0.21370
    b1, b2, b3, b4 = 7.5957, 3.5876, 1.6382, 0.49294
    r = (3/(4*np.pi*n))**(1/3)
    Q = 2*a*(b1*np.sqrt(r) + b2*r + b3*r**1.5 + b4*r**2)
    Qp = 2*a*(b1/(2*np.sqrt(r)) + b2 + 1.5*b3*np.sqrt(r) + 2*b4*r)
    logterm = np.log1p(1/Q)
    u = -2*a*(1+a1*r)*logterm
    un = -2*a*(a1*logterm - (1+a1*r)*Qp/(Q*(Q+1)))*(-r/(3*n))

    beta, gamma = 0.06672455060314922, (1-np.log(2))/np.pi**2
    B = beta/gamma
    ks2 = 4*(3*np.pi**2*n)**(1/3)/np.pi
    ys = 1/(4*ks2*n**2)
    y = sigma*ys
    yn = -7*y/(3*n)
    L = B/np.expm1(-u/gamma)
    Ln = L*(1+L/B)*un/gamma
    z = L*y
    den = 1+z+z*z
    ratio = (1+z)/den
    Rp = -z*(2+z)/den**2
    H = gamma*np.log1p(B*y*ratio)
    pref = beta/(1+B*y*ratio)
    Hn = pref*(ratio*yn + y*Rp*(Ln*y+L*yn))
    Hs = pref*(ratio*ys + y*Rp*L*ys)
    return u+H, u+H+n*(un+Hn), n*Hs
```

## 8 · Check the pointwise formulas before integration

Use a few densities and gradients, including a locally flat density. Compare each derivative separately with `libxc.eval_xc` and with a central difference of $`n\epsilon`$. We vary $`\sigma`$ only where it is positive. At very low densities the analytical expressions contain large intermediate factors. The teaching implementation skips $`n\le10^{-14}`$ on the molecular grid.

```python
nt = np.array([0.02, 0.10, 0.25, 0.5])
st = np.array([0.0, 0.035, 0.002, 0.6])
test_rho = np.vstack([nt, np.sqrt(st), np.zeros((2, len(nt)))])
for name, formula in [('GGA_X_PBE,', pbe_x), (',GGA_C_PBE', pbe_c)]:
    eps, vn, vs = formula(nt, st)
    ref, vref, _, _ = libxc.eval_xc(name, test_rho, deriv=1)
    err = np.max(np.abs(np.array([eps, vn, vs])-np.array([ref, *vref])), axis=1)
    print(name, 'max errors in exc, vrho, vsigma', ['%.3e'%x for x in err])
    check(err, 0, 1e-9)
    def e(n0, s0):
        return n0*formula(n0, s0)[0]
    h = 1e-6
    check((e(nt+h, st)-e(nt-h, st))/(2*h), vn, 1e-8)
    check((e(nt[1:], st[1:]+h)-e(nt[1:], st[1:]-h))/(2*h), vs[1:], 1e-8)

def on_grid(rho, formula):
    n0 = rho[0]
    s0 = np.sum(rho[1:4]**2, axis=0)
    mask = n0 > 1e-14
    out = np.zeros((3, n0.size))
    out[:, mask] = formula(n0[mask], s0[mask])
    return out

X = on_grid(rho, pbe_x)
Corr = on_grid(rho, pbe_c)
eps, vn, vs = X + Corr
Ex, Ec = np.sum(w*n*X[0]), np.sum(w*n*Corr[0])
print(f'PBE exchange {Ex:.12f}   correlation {Ec:.12f}   sum {Ex+Ec:.12f} Eh')
```

```text
GGA_X_PBE, max errors in exc, vrho, vsigma ['1.110e-16', '1.665e-16', '3.331e-16']
,GGA_C_PBE max errors in exc, vrho, vsigma ['1.388e-17', '2.776e-17', '3.331e-16']
PBE exchange -0.647549240413   correlation -0.043166524626   sum -0.690715765039 Eh
```

## 9 · How derivatives become the GGA matrix

For $`e=n\epsilon_{xc}(n,\sigma)`$, the first variation is

```math
\delta E_{xc}=\int [v_n\,\delta n +2v_\sigma\nabla n\cdot\nabla\delta n]\,d^3r.
```

Here $`v_n=\partial e/\partial n`$ and $`v_\sigma=\partial e/\partial\sigma`$. Integrating by parts with a vanishing boundary term gives the real-space potential $`v_{xc}=v_n-\nabla\cdot(2v_\sigma\nabla n)`$. **Using only `vrho` would miss the gradient term.**

For AO matrix elements we can work directly with the first variation. Substitute $`\delta n=\chi_\mu\chi_\nu\,\delta D_{\mu\nu}`$ for one ordered pair and expand the product derivative,

```math
V^{xc}_{\mu\nu}=\sum_g w_g\left[
 v_n\chi_\mu\chi_\nu+
 2v_\sigma\nabla n\cdot
 (\chi_\mu\nabla\chi_\nu+\chi_\nu\nabla\chi_\mu)
 \right]_g.
```

`eval_xc_eff` converts the $`\sigma`$ derivative into Cartesian derivatives $`2v_\sigma\nabla n`$. Below, `T + T.T` supplies both product-rule terms. PySCF performs analogous contractions in blocks.

```python
def integrate(rho, xc):
    eps, vn, vs = xc
    energy = np.sum(w*rho[0]*eps)
    local = np.einsum('g,gm,gn->mn', w*vn, A, A)
    weighted_grad = 2*w*vs*rho[1:4]
    T = np.einsum('ag,gm,agn->mn', weighted_grad, A, dA)
    return energy, local + T + T.T

Exc, Vxc = integrate(rho, X+Corr)
_, Eref, Vref = ni.nr_rks(mol, mf.grids, 'PBE', D)
print(f'Energy difference {Exc-Eref:.3e} Eh')
print(f'Largest matrix difference {np.max(abs(Vxc-Vref)):.3e} Eh')
print('PBE XC matrix (Eh)\n', Vxc)
check(Exc, Eref, 1e-9)
check(Vxc, Vref, 1e-9)
```

```text
Energy difference 0.000e+00 Eh
Largest matrix difference 2.442e-15 Eh
PBE XC matrix (Eh)
 [[-0.5450984 -0.2950261 -0.2526813 -0.2366115]
 [-0.2950261 -0.2895683 -0.2366115 -0.2593402]
 [-0.2526813 -0.2366115 -0.5450984 -0.2950261]
 [-0.2366115 -0.2593402 -0.2950261 -0.2895683]]
```

## 10 · Assemble the full matrix and total energy

The one-electron matrix contains kinetic energy and attraction to the nuclei. The Hartree matrix $J$ contains classical electron repulsion. In the chemists' convention,

```math
h_{\mu\nu}=\left\langle\chi_\mu\left|-\frac12\nabla^2-\sum_A\frac{Z_A}{|\mathbf r-\mathbf R_A|}\right|\chi_\nu\right\rangle,
```

```math
(\mu\nu|\lambda\eta)=\iint\frac{\chi_\mu(1)\chi_\nu(1)\chi_\lambda(2)\chi_\eta(2)}{r_{12}}\,d^3r_1d^3r_2,\qquad
J_{\mu\nu}=\sum_{\lambda\eta}D_{\lambda\eta}(\mu\nu|\lambda\eta).
```

For PBE, $F=h+J+V^{xc}$. The energy is

```math
E_{\rm tot}=\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}(DJ)+E_{xc}+
\sum_{A \lt B}\frac{Z_A Z_B}{R_{AB}}.
```

The half prevents counting each Coulomb pair twice. $`E_{xc}`$ comes from the energy integral. For example, $`\mathrm{Tr}(D V_x^{\rm LDA})=4 E_x^{\rm LDA}/3`$, so a trace with the potential would give the wrong exchange energy. We can afford all four-index integrals here because there are only four AOs.

```python
hcore = mol.intor('int1e_kin') + mol.intor('int1e_nuc')
eri = mol.intor('int2e', aosym='s1')
Enuc = mol.energy_nuc()
def trace_product(a, b):
    return np.einsum('ij,ji', a, b)

def coulomb(dm):
    return np.einsum('mnls,ls->mn', eri, dm)

J = coulomb(D)
F = hcore + J + Vxc
E1 = trace_product(D, hcore)
EJ = 0.5*trace_product(D, J)
Etot = E1+EJ+Exc+Enuc
check(hcore, mf.get_hcore())
check(J, mf.get_j(dm=D))
check(F, mf.get_fock(dm=D))
check(Etot, mf.e_tot)
for label, term in [('One-electron', E1), ('Hartree', EJ), ('Exchange', Ex),
                    ('Correlation', Ec), ('Nuclear repulsion', Enuc), ('Total', Etot)]:
    print(f'{label:20s} {term: .12f} Eh')
```

```text
One-electron         -2.497145754242 Eh
Hartree               1.310852806137 Eh
Exchange             -0.647549240413 Eh
Correlation          -0.043166524626 Eh
Nuclear repulsion     0.715104339081 Eh
Total                -1.161904374064 Eh
```

## 11 · Where did the first MOs come from?

For our own loop we first solve $`hC^{(0)}=SC^{(0)}\varepsilon^{(0)}`$. Then we fill the lowest orbital with two electrons, construct $D$, recompute $F[D]$, and solve $`FC=SC\varepsilon`$ again. The generalized eigenproblem accounts for AO overlap. Equivalently, diagonalize $S^{-1/2}FS^{-1/2}$ and transform the eigenvectors back with $S^{-1/2}$.

Here we use plain iteration, which works for this small example. PySCF also offers atomic guesses and convergence accelerators such as DIIS. Each printed energy belongs to the density **entering** that iteration. We compare density matrices to avoid arbitrary MO signs.

```python
def occupy(matrix):
    orbital_energies, coeff = eigh(matrix, S)
    occupied = coeff[:, :mol.nelectron//2]
    return 2*np.einsum('mi,ni->mn', occupied, occupied)

def pbe_step(dm):
    n0 = np.einsum('gm,mn,gn->g', A, dm, A)
    grad0 = 2*np.einsum('agm,mn,gn->ag', dA, dm, A)  # real symmetric D
    rho0 = np.vstack((n0, grad0))
    xc = on_grid(rho0, pbe_x) + on_grid(rho0, pbe_c)
    energy_xc, matrix_xc = integrate(rho0, xc)
    j = coulomb(dm)
    energy = trace_product(dm, hcore + 0.5*j) + energy_xc + Enuc
    return energy, hcore+j+matrix_xc

dm = occupy(hcore)
print('Cycle       Total energy (Eh)     ||D_new - D||')
for cycle in range(1, 61):
    energy, matrix = pbe_step(dm)
    new_dm = occupy(matrix)
    change = np.linalg.norm(new_dm-dm)
    print(f'{cycle:4d}        {energy: .12f}      {change:.3e}')
    if change < 1e-10:
        break
    dm = new_dm
else:
    raise RuntimeError('Plain iteration did not converge')
check(energy, mf.e_tot, 1e-9)
check(dm, D, 1e-7)
check(eigh(matrix, S, eigvals_only=True), mf.mo_energy, 1e-7)
print('Largest density matrix difference', np.max(abs(dm-D)))
```

```text
Cycle       Total energy (Eh)     ||D_new - D||
   1        -1.114399086104      4.722e-01
   2        -1.158727944054      1.144e-01
   3        -1.161713907673      2.845e-02
   4        -1.161892438716      7.095e-03
   5        -1.161903633591      1.769e-03
   6        -1.161904328007      4.410e-04
   7        -1.161904371201      1.100e-04
   8        -1.161904373886      2.742e-05
   9        -1.161904374053      6.836e-06
  10        -1.161904374063      1.705e-06
```

```text
  11        -1.161904374064      4.250e-07
  12        -1.161904374064      1.060e-07
  13        -1.161904374064      2.642e-08
```

```text
  14        -1.161904374064      6.588e-09
  15        -1.161904374064      1.643e-09
```

```text
  16        -1.161904374064      4.095e-10
  17        -1.161904374064      1.021e-10
```

```text
  18        -1.161904374064      2.546e-11
Largest density matrix difference 8.026912468039882e-12
```

## 12 · Install the formula as a PySCF callback

Now let PySCF run its own SCF driver. `define_xc_` installs a Python function on this calculation's numerical integrator. It receives a block of grid values and returns `exc, vxc, fxc, kxc`. For a spin-unpolarized GGA, `vxc` is the pair $`(v_n,v_\sigma)`$. PySCF supplies the weights and assembles the matrix outside the callback.

This implementation supports unpolarized ground-state energies and first derivatives. A response calculation requiring the XC kernel also needs second derivatives. For unrestricted spin one needs $`n_\alpha,n_\beta`$ and the three gradient products $`\sigma_{\alpha\alpha},\sigma_{\alpha\beta},\sigma_{\beta\beta}`$, along with spin-dependent formulas.

```python
def my_pbe(xc_code, rho, spin=0, relativity=0, deriv=1, omega=None, verbose=None):
    if spin != 0 or deriv > 1:
        raise NotImplementedError('Unpolarized GGA through first derivatives only')
    exc, vrho, vsigma = on_grid(rho, pbe_x) + on_grid(rho, pbe_c)
    return exc, (vrho, vsigma) if deriv else None, None, None

custom = setup('PBE')
custom.define_xc_(my_pbe, 'GGA', hyb=0.0)
custom.kernel()
assert custom.converged
check(custom.e_tot, mf.e_tot, 1e-9)
check(custom.make_rdm1(), D, 1e-7)
print(f'Built-in PBE     {mf.e_tot:.12f} Eh')
print(f'Python callback  {custom.e_tot:.12f} Eh')
```

```text
Built-in PBE     -1.161904374064 Eh
Python callback  -1.161904374064 Eh
```

## 13 · How a hybrid recipe changes the calculation

PBE0 replaces a quarter of PBE exchange with orbital-dependent exact exchange, keeping all PBE correlation. In real closed-shell RKS, with spin-summed $D$,

```math
K_{\mu\nu}=\sum_{\lambda\eta}D_{\lambda\eta}(\mu\lambda|\nu\eta),\qquad E_x^{\rm HF}=-\tfrac14\mathrm{Tr}(DK),
```

```math
E_{xc}^{\rm PBE0}=0.75E_x^{\rm PBE}+E_c^{\rm PBE}+0.25E_x^{\rm HF},
```

```math
F^{\rm PBE0}=h+J+0.75V_x^{\rm PBE}+V_c^{\rm PBE}-\tfrac{0.25}{2}K.
```

In [PySCF's XC syntax](https://pyscf.org/user/dft.html), the comma separates exchange and correlation for the explicit expression below. PySCF handles the nonlocal exchange matrix separately from the grid. First compare at the original PBE density, then reoptimize the orbitals for PBE0.

```python
recipe = '0.25*HF + 0.75*GGA_X_PBE, GGA_C_PBE'
K = np.einsum('mlns,ls->mn', eri, D)
check(K, mf.get_k(dm=D))
Ex_hf = -0.25*trace_product(D, K)
Egrid, Vgrid = integrate(rho, 0.75*X+Corr)
hybrid = setup('PBE0')
veff = hybrid.get_veff(mol, D)
check(veff, J+Vgrid-0.125*K, 1e-9)
check(veff.exc, Egrid+0.25*Ex_hf, 1e-9)
hybrid.kernel()
explicit = setup(recipe).run()
assert hybrid.converged and explicit.converged
check(hybrid.e_tot, explicit.e_tot, 1e-9)
print(f'PBE0 at PBE density     {E1+EJ+veff.exc+Enuc:.12f} Eh')
print(f'Self-consistent PBE0    {hybrid.e_tot:.12f} Eh')
print(f'Explicit recipe         {explicit.e_tot:.12f} Eh')
```

```text
PBE0 at PBE density     -1.163873664727 Eh
Self-consistent PBE0    -1.163878465468 Eh
Explicit recipe         -1.163878465468 Eh
```

## 14 · Read the implementation in PySCF

These locations refer to PySCF 2.15.0, checkout `deb0662`. The numerical examples run through the installed CPU package. The normal path uses compiled Libxc for standard formulas. The Python callback in section 12 replaces the pointwise evaluator.

| Step | Source | What to look for |
|---|---|---|
| Iterate, diagonalize, occupy | [`pyscf/scf/hf.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py#L50) lines 50, 1408, 1172 | `kernel`, `eig`, `get_occ` |
| Build $D$ | [`pyscf/scf/hf.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/hf.py#L879) line 879 | `make_rdm1` scales occupied columns by occupation |
| Sample AOs and density | [`pyscf/dft/numint.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L51) lines 51, 116, 328 | `eval_ao`, `eval_rho`, `eval_rho2` |
| Build effective potential | [`pyscf/dft/rks.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/rks.py#L81) lines 81–134 | `nr_rks`, Coulomb and exact exchange |
| Parse the recipe | [`pyscf/dft/libxc.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L485) line 485 | `parse_xc` |
| Evaluate standard expressions | [`pyscf/dft/libxc.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L1088) line 1088 and [`pyscf/lib/dft/libxc_itrf.c`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/lib/dft/libxc_itrf.c#L968) line 968 | compiled Libxc interface |
| Change derivative variables | [`pyscf/dft/numint.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L2763) line 2763 and [`pyscf/dft/xc_deriv.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/xc_deriv.py#L539) line 539 | `eval_xc_eff` and `transform_xc` |
| Integrate energy and matrix | [`pyscf/dft/numint.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L1131) lines 1131–1157 | `den` includes the density, `wv` contains weighted derivatives |
| Sum electronic energy | [`pyscf/dft/rks.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/rks.py#L248) line 248 | one-electron, Coulomb and XC |
| Install the callback | [`pyscf/dft/libxc.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L1191) lines 1191–1235 | `define_xc_` and derivative packing |

**Two experiments.** Change the bond length symmetrically and rerun to see how the midpoint density changes. Then keep the geometry fixed and increase `m.grids.level` from 2 to 3 to see which electron count changes. The manual SCF loop assumes a closed shell, and its convergence can depend on geometry.

## 15 · Challenge — test an off-diagonal matrix element

A correct integrated energy can hide an incorrect derivative. Test $`V^{xc}_{01}`$ without using the matrix assembly procedure a second time.

Pick a real symmetric direction $P$ with $`P_{01}=P_{10}=1`$ and zeros elsewhere. Both entries vary when we evaluate $`D\pm hP`$. Predict the slope before you run the test. Should it be $`V^{xc}_{01}`$ or twice that value?

```math
\frac{E_{xc}[D+hP]-E_{xc}[D-hP]}{2h}
\simeq \mathrm{Tr}(V^{xc}P)=2V^{xc}_{01}.
```

This probes the functional at a fixed grid. The perturbed matrices need not describe normalized ground states. Use the small steps shown and keep the orbitals fixed. No new SCF calculation is involved.

```python
P = np.zeros_like(D)
P[0,1] = P[1,0] = 1.0

def grid_energy(dm):
    density = numint.eval_rho(mol, ao1, dm, xctype='GGA')
    values = on_grid(density, pbe_x) + on_grid(density, pbe_c)
    return np.sum(w * density[0] * values[0])

slope = trace_product(Vxc, P)
for step in (1e-3, 1e-4, 1e-5):
    fd = (grid_energy(D+step*P) - grid_energy(D-step*P))/(2*step)
    print(f'h = {step:.0e}    finite difference = {fd:.10f}    error = {abs(fd-slope):.2e}')
check(fd, 2*Vxc[0,1], 1e-7)
```

```text
h = 1e-03    finite difference = -0.5900521753    error = 2.75e-08
h = 1e-04    finite difference = -0.5900522025    error = 2.76e-10
h = 1e-05    finite difference = -0.5900522028    error = 4.22e-12
```

Both ordered pairs contribute. Missing a transpose in the product rule can give the wrong slope even when the scalar energy is right. Next, [build B3LYP with Libxc](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-b3lyp-and-libxc.md).

[Return to the course](../README.md) · [Practice problems](../STUDY.md)
