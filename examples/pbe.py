"""From molecular orbitals to a working PBE functional.

Run with python examples/pbe.py
The companion notebook includes typeset equations and a plot.
This script uses the same checks and omits the plotting cell.
"""

import numpy as np
from scipy.linalg import eigh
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

# %% 1 · From Gaussian primitives to atomic orbitals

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

# %% 2 · How orbitals become density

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

mid = numint.eval_ao(mol, np.zeros((1, 3)))[0]
terms = mid*C[:, 0]
print('AO                  value          C         value × C')
for label, a, c, term in zip(mol.ao_labels(), mid, C[:, 0], terms):
    print(f'{label:14s} {a:11.7f} {c:11.7f} {term:13.7f}')
print(f'Occupied MO = {sum(terms):.9f}')
print(f'Density = 2 × ({sum(terms):.9f})² = {2*sum(terms)**2:.9f} electrons/bohr³')
check(2*sum(terms)**2, np.einsum('i,ij,j', mid, D, mid))

# %% 4 · What a GGA and a meta-GGA need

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

# %% 5 · A complete first functional, Dirac LDA exchange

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

# %% 6 · PBE exchange adds a dimensionless gradient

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

# %% 7 · PBE correlation from the same density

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

# %% 8 · Check the pointwise formulas before integration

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

# %% 9 · How derivatives become the GGA matrix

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

# %% 10 · Assemble the full matrix and total energy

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

# %% 11 · Where did the first MOs come from?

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

# %% 12 · Install the formula as a PySCF callback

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

# %% 13 · How a hybrid recipe changes the calculation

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
