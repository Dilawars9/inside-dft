# 03 · Spin-polarized PBE and unrestricted Kohn–Sham theory

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/03-spin-pbe.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/03-spin-pbe.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/03-spin-pbe.ipynb)

**What changes when two electrons occupy separate antibonding orbitals with the same spin?** Build both PBE potentials of triplet O₂ from the occupied orbitals, including the easily missed cross-gradient term. Test a spin flip, rotate one orbital and contrast a second radical, OH. Chapter 01's scalar PBE is the zero-magnetization limit.

**Suggested background** · Chapter 01, sections 2–5 and chapter 02, section 11. Each part uses the variables constructed in earlier cells.

- 1–6 · From the two occupied spaces to all five GGA inputs
- 7–10 · Assemble and test both potentials
- 11–15 · Spin contamination, restricted limit and PBE0

**Run independently** with a fresh CPU kernel and **Run all**. In Colab the first cell installs PySCF if needed. See the [local setup](https://github.com/Dilawars9/inside-dft#run-locally) for Jupyter. Molecular input distances are in Å. Integrals, derivatives and energies use atomic units unless labelled. We use real orbitals at fixed nuclear coordinates.

```python
import os, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault('OMP_NUM_THREADS', '1')
if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ:
    try:
        installed = version('pyscf')
    except PackageNotFoundError:
        installed = None
    if installed != '2.15.0':
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pyscf==2.15.0'])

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
PySCF 2.15.0 Libxc 7.1.2
```

## 1 · Specify a spin sector

With collinear spin we choose a common axis and two real sets of spatial coefficients. PySCF's `spin` fixes $`N_\alpha-N_\beta=2M_S`$. The highest-weight component of a triplet has $`M_S=1`$. The nuclear charges sum to 16, so we occupy nine alpha and seven beta orbitals. A single unrestricted determinant need not be an eigenfunction of total spin.

Use an molecular grid without density screening throughout so a change of occupation cannot silently change the numerical integral. The angular grids still use the default radial-shell pruning.

```python
def radical(atom, spin):
    mol = gto.M(atom=atom, spin=spin, basis='cc-pvdz', verbose=0)
    mf = dft.UKS(mol)
    mf.xc = 'PBE'
    mf.grids.level = 2
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-11
    mf.kernel()
    assert mf.converged
    return mf

mf = radical('O 0 0 -.604; O 0 0 .604', 2)
mol = mf.mol
print(mol.nelec, mf.e_tot, mf.spin_square())
print('ID, weight', xc.parse_xc('PBE')[1])
```

```text
(9, 7) -150.1932809984692 (2.002974490572135, 3.0019823387702567)
ID, weight ((101, 1), (130, 1))
```

## 2 · Two projectors in a nonorthogonal basis

For spin $s$, write $`\psi_{is}=\sum_\mu C^s_{\mu i}\chi_\mu`$. Multiplying each occupied function by its conjugate and summing gives

```math
D^s=C^s f^s C^{sT},\qquad
n_s=\sum_{\mu\nu}D^s_{\mu\nu}\chi_\mu\chi_\nu,\qquad
\int n_s=\mathrm{Tr}(D^s S)=N_s.
```

The occupation matrix is diagonal with entries zero or one. Inserting $C^{sT}SC^s=I$ between projectors gives $D^s S D^s=D^s$. A factor of two here would double both the Coulomb source and the exchange input.

```python
C, occ = np.array(mf.mo_coeff), np.array(mf.mo_occ)
D = (C * occ[:, None, :]) @ C.transpose(0, 2, 1)
S = mf.get_ovlp()
tr = lambda a, b: np.einsum('...ij,...ji->...', a, b)
check(D, mf.make_rdm1(), atol=1e-12)
check(D @ S @ D, D, atol=1e-11)
check(tr(D, S), mol.nelec)
print('D axes spin, AO, AO', D.shape, tr(D,S))
```

```text
D axes spin, AO, AO (2, 28, 28) [9. 7.]
```

## 3 · Differentiate both AO factors

At grid point $g$ call the row of basis values $`A_g`$ and its derivative $`B_{kg}`$. Since $D$ is real symmetric, the derivative on the second factor equals the derivative on the first after interchanging dummy indices.

```math
n_{sg}=A_gD^s A_g^T,\qquad
q_{skg}=\partial_k n_s=2B_{kg}D^s A_g^T .
```

The following two routes start from different arrays. One works with the density matrix, the other squares molecular orbitals. Check the gradient independently against PySCF.

```python
grid = mf.grids
w = grid.weights
ao = ni.eval_ao(mol, grid.coords, deriv=1)
A, B = ao[0], ao[1:]
def densities(dm):
    AD = A @ dm
    n = np.einsum('sgm,gm->sg', AD, A)
    q = 2*np.einsum('sgm,kgm->skg', AD, B)
    return np.concatenate([n[:,None], q], axis=1)

rho = densities(D)
check(rho[:,0], np.einsum('sgi,si->sg', (A @ C)**2, occ), atol=1e-11)
for s in range(2):
    check(rho[s], ni.eval_rho(mol, ao, D[s], xctype='GGA'), atol=1e-10)
print('spin, (n,x,y,z), points', rho.shape, 'electrons', rho[:,0] @ w)
check(rho[:,0] @ w, mol.nelec, atol=2e-4)
```

```text
spin, (n,x,y,z), points (2, 4, 22416) electrons [9.        7.0000002]
```

## 4 · Why five scalar inputs?

A common rotation of both gradients cannot affect a scalar energy. The two vectors have three independent entries in their Gram matrix. Together with the two densities they form Libxc's polarized GGA coordinates.

```math
\sigma_{aa}=\mathbf q_a^2,\quad \sigma_{ab}=\mathbf q_a\cdot\mathbf q_b,\quad
\sigma_{bb}=\mathbf q_b^2,\qquad
|\nabla n|^2=\sigma_{aa}+2\sigma_{ab}+\sigma_{bb}.
```

The mixed entry may be negative. Its magnitude cannot exceed the geometric mean of the two diagonal entries. Libxc stores it once, without doubling. The Python wrapper takes Cartesian components and the C bridge builds these invariants.

```python
dot = lambda a,b: (a*b).sum(axis=0)
qa, qb = rho[:,1:]
aa, ab, bb = dot(qa,qa), dot(qa,qb), dot(qb,qb)
check(aa + 2*ab + bb, dot(qa+qb,qa+qb), atol=1e-9)
print('negative cross terms at occupied grid points',
      np.count_nonzero((ab < 0) & (rho[:,0].sum(0)>1e-5)))
eps, (vn, vs), _, _ = xc.eval_xc('PBE', rho, spin=1, deriv=1)
print('per electron, density partials, sigma partials', eps.shape, vn.shape, vs.shape)
```

```text
negative cross terms at occupied grid points 0
per electron, density partials, sigma partials (22416,) (22416, 2) (22416, 3)
```

## 5 · Implement exchange by spin scaling

Exchange connects like spins. The unpolarized functional has two identical channels, so evaluating it at twice a single spin density and dividing by two reproduces that channel. The gradient doubles too. Define $`p=|\nabla n|^2/[4(3\pi^2)^{2/3}n^{8/3}]`$.

```math
e_x[n_a,n_b]=\tfrac12\sum_s e_x^{(0)}(2n_s,4\sigma_{ss}),\quad
e_x^{(0)}(n,\sigma)=-C_x n^{4/3}
\left(1+\kappa-\frac{\kappa}{1+\mu p/\kappa}\right).
```

This equation uses energy **per volume**. The density input doubles and the squared gradient quadruples. Applying the chain rule at the scaled inputs gives

```math
v_{n_s}=e^{(0)}_n,\qquad v_{\sigma_{ss}}=2e^{(0)}_\sigma,\qquad
v_{\sigma_{ab}}=0 .
```

The last equality expresses the absence of opposite-spin exchange. In the next test avoid the low-density numerical cutoffs by selecting interior points only.

```python
core = np.min(rho[:,0], axis=0)>1e-5
r = rho[:,:,core]
def exchange(n, sig):
    k, mu = .804, .2195149727645171
    scale = 4*(3*np.pi**2)**(2/3)*n**(8/3)
    p = sig/scale
    den = 1 + mu*p/k
    F, Fp = 1+k-k/den, mu/den**2
    L = -.75*(3/np.pi)**(1/3)*n**(4/3)
    return L*F, L/n*(4*F/3 - 8*p*Fp/3), L*Fp/scale

ex, (nx, sx), *_ = xc.eval_xc('GGA_X_PBE', r, spin=1)
e0, en, es = exchange(2*r[:,0], 4*(r[:,1:]**2).sum(1))
check(ex*r[:,0].sum(0), e0.sum(0)/2, atol=2e-11)
check(nx, en.T, atol=2e-10)
check(sx[:,[0,2]], 2*es.T, atol=1e-8)
check(sx[:,1], 0)
print('largest exchange density partial error', abs(nx-en.T).max())
```

```text
largest exchange density partial error 5.329070518200751e-15
```

## 6 · Correlation couples the spin gradients

PBE correlation starts with the polarized uniform gas, then adds a gradient correction. Write $`\zeta=(n_a-n_b)/n`$, $`\phi=[(1+\zeta)^{2/3}+(1-\zeta)^{2/3}]/2`$, $`k_s^2=4(3\pi^2n)^{1/3}/\pi`$ and $`u=|\nabla n|^2/(2\phi k_s n)^2`$. With $`\epsilon_c^0`$ the PW92 local correlation per electron, the gradient correction is

```math
A_c=\frac{\beta/\gamma}{\exp[-\epsilon_c^0/(\gamma\phi^3)]-1},\qquad
H=\gamma\phi^3\ln\left[1+\frac{\beta}{\gamma}u
\frac{1+A_c u}{1+A_c u+(A_c u)^2}\right].
```

At fixed densities all three gradient derivatives flow through the same $u$. Their ratio is $1:2:1$. For the density derivative $`\partial\zeta/\partial n_a=(1-\zeta)/n`$ and $`\partial\zeta/\partial n_b=-(1+\zeta)/n`$, so equality of the two density derivatives is generally lost. Use the modified PW92 constants that PBE uses.

```python
def correlation(r):
    n = r[:,0].sum(0)
    z = (r[0,0]-r[1,0])/n
    phi = ((1+z)**(2/3)+(1-z)**(2/3))/2
    ks2 = 4*(3*np.pi**2*n)**(1/3)/np.pi
    u = (r[:,1:].sum(0)**2).sum(0)/(4*phi**2*ks2*n**2)
    local = xc.eval_xc('LDA_C_PW_MOD', r[:,0], spin=1, deriv=0)[0]
    beta, gamma = .06672455060314922, (1-np.log(2))/np.pi**2
    a = (beta/gamma)/np.expm1(-local/(gamma*phi**3))
    y = a*u
    return local + gamma*phi**3*np.log1p(beta/gamma*u*(1+y)/(1+y+y*y))

ec, (_, sc), *_ = xc.eval_xc('GGA_C_PBE', r, spin=1)
print('correlation max error', abs(correlation(r)-ec).max())
check(correlation(r), ec, atol=1e-10)
check(sc[:,1], 2*sc[:,0], atol=1e-9)
check(sc[:,2], sc[:,0], atol=1e-9)
```

```text
correlation max error 6.938893903907228e-17
```

## 7 · Vary one spin at a time

Hold $D^b$ fixed. Differentiating the mixed dot product gives $`\mathbf q_b\cdot\delta\mathbf q_a`$, while differentiating the square gives $`2\mathbf q_a\cdot\delta\mathbf q_a`$. Thus the gradient coefficients are

```math
\mathbf t_a=2e_{aa}\mathbf q_a+e_{ab}\mathbf q_b,\qquad
\mathbf t_b=2e_{bb}\mathbf q_b+e_{ab}\mathbf q_a .
```

Here $`e_{ab}`$ means the **first** derivative of $`e=n\epsilon_{xc}`$ with respect to the mixed invariant. Varying the basis products now gives the weak form

```math
V^s_{\mu\nu}=\sum_g w_g\left[e_{n_s}A_{g\mu}A_{g\nu}
+\sum_k t_{skg}(B_{kg\mu}A_{g\nu}+A_{g\mu}B_{kg\nu})\right].
```

There are two different factors of two. The invariant derivative supplies one. The two terms of the product rule lead to a transpose addition in the code.

```python
def matrices(cross=1):
    result = []
    for s in range(2):
        t = 2*vs[:,2*s]*rho[s,1:] + cross*vs[:,1]*rho[1-s,1:]
        G = np.einsum('kg,kgm->gm', w*t, B)
        L = A.T @ G
        result.append(A.T @ ((w*vn[:,s])[:,None]*A) + L + L.T)
    return np.array(result)

V = matrices()
Exc = w @ (rho[:,0].sum(0)*eps)
counts, refE, refV = ni.NumInt().nr_uks(mol, grid, 'PBE', D)
check(Exc, refE, atol=1e-9)
check(V, refV, atol=2e-9)
print('XC energy', Exc, 'max matrix error', abs(V-refV).max())
print('error without mixed term', np.linalg.norm(V-matrices(0),axis=(1,2)))
```

```text
XC energy -16.912192970946634 max matrix error 3.907985046680551e-14
error without mixed term [0.0664991 0.0851908]
```

## 8 · The common electrostatic term

The classical interaction only sees $D^a+D^b$. The two Fock matrices share $h$ and $J$, with different XC contributions. A single Hartree half factor removes repeated electron pairs in the energy.

```math
F_s=h+J[D^a+D^b]+V^s,\quad
E=\mathrm{Tr}[(D^a+D^b)(h+J/2)]+E_{xc}+E_{\rm nuc}.
```

```python
total = D.sum(0)
J = mf.get_j(mol, total)
h = mf.get_hcore()
F = h + J + V
check(F, mf.get_fock(dm=D), atol=3e-9)
E = tr(total,h+J/2) + Exc + mol.energy_nuc()
check(E, mf.e_tot, atol=1e-8, rtol=0)
print('energy and stationarity residual', E, abs(F@D@S-S@D@F).max())
```

```text
energy and stationarity residual -150.19328099846913 1.5492241378645133e-09
```

## 9 · A test that preserves the electron count

Rotate occupied $i$ toward virtual $a$ in the alpha space by angle $`\theta`$. Its replacement is $`u\cos\theta+v\sin\theta`$. The derivative of its projector at zero is $uv^T+vu^T$, so the XC slope is $2u^TV^a v$. Choose the pair with the largest omitted mixed contribution. A symmetry-forbidden pair could make even a broken implementation look correct.

```python
O, U = C[0][:,occ[0]>0], C[0][:,occ[0]==0]
def pair(M): return O.T @ M[0] @ U
lost = pair(V-matrices(0))
i,j = np.unravel_index(abs(lost).argmax(), lost.shape)
u,v = O[:,i], U[:,j]
def energy(t):
    d = D.copy()
    p = u*np.cos(t)+v*np.sin(t)
    d[0] += np.outer(p,p)-np.outer(u,u)
    rr = densities(d)
    return w @ (rr[:,0].sum(0)*xc.eval_xc('PBE',rr,spin=1,deriv=0)[0])

target = 2*pair(V)[i,j]
for dt in [1e-2,1e-3,1e-4]:
    fd = (energy(dt)-energy(-dt))/(2*dt)
    print(i,j,dt,fd, 'error',fd-target)
check(fd,target,atol=1e-7)
print('slope error without cross term', -2*lost[i,j])
```

```text
6 4 0.01 -0.5205860080234714 error 4.1228949744565035e-05
6 4 0.001 -0.5206268246134016 error 4.123598144056828e-07
6 4 0.0001 -0.5206272321345295 error 4.838686451513752e-09
slope error without cross term -0.013072604671272685
```

## 10 · Reverse the spin axis and inspect the bond

Swapping channels changes the sign of the magnetization. With no external spin field the energy is invariant and the potentials exchange places. The plot samples a line displaced by 0.7 bohr from the molecular axis to see the antibonding π orbitals. The axis itself contains their node.

```python
_, Er, Vr = ni.NumInt().nr_uks(mol,grid,'PBE',D[::-1].copy())
check(Er,Exc,atol=1e-9)
check(Vr,V[::-1],atol=2e-8)
z = np.linspace(-4,4,401)
line = ni.eval_ao(mol,np.column_stack([0*z+.7,0*z,z]))
ns = np.einsum('gm,smn,gn->sg',line,D,line)
fig, ax = plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for y,label in zip([*ns,ns[0]-ns[1]],['α','β','α − β']):
    ax[0].plot(z,y,label=label)
ax[0].set(xlabel='z (bohr)',ylabel='Density (bohr⁻³)',title='O₂ off-axis cut')
ax[0].legend()
im=ax[1].imshow(abs(lost)*2e3,aspect='auto',cmap='magma')
ax[1].set(xlabel='Virtual index',ylabel='Occupied index',title='Missing α slope (mEh/radian)')
fig.colorbar(im,ax=ax[1])
show(fig)
```

![Spin densities along triplet oxygen and the effect of omitting the mixed gradient](figures/03-spin-pbe-1.png)

## 11 · Transfer the spin diagnostic to hydroxyl

The single-determinant spin diagnostic uses $`M=C_{a,o}^T S C_{b,o}`$. For $`N_a\ge N_b`$,

```math
\langle S^2\rangle=M_S(M_S+1)+N_b-\sum_{ij}|M_{ij}|^2 .
```

Each beta orbital can project at most one unit into the occupied alpha subspace. The deficit measures spin contamination of the auxiliary determinant. It does not measure the error of the many-electron energy.

```python
oh = radical('O 0 0 0; H 0 0 .970',1)
for label,m in [('O2',mf),('OH',oh)]:
    a,b = [c[:,f>0] for c,f in zip(m.mo_coeff,m.mo_occ)]
    M = a.T @ m.get_ovlp() @ b
    ms = m.mol.spin/2
    excess = b.shape[1]-(M*M).sum()
    check(ms*(ms+1)+excess,m.spin_square()[0],atol=1e-10)
    print(label,'energy',m.e_tot,'spin excess',excess)
```

```text
O2 energy -150.1932809984692 spin excess 0.002974490572136723
OH energy -75.64490647002735 spin excess 0.0014786881732997692
```

## 12 · Vary the mixed invariant in isolation

Changing just one Cartesian component usually changes two invariants. Design a cleaner test. At a real point of O₂ take $`A=|\mathbf q_a|`$, $`B=|\mathbf q_b|`$ and choose coordinates where the first gradient points along $x$. Keep both lengths fixed and rotate the other gradient,

```math
\mathbf q_a=(A,0,0),\qquad \mathbf q_b=B(\cos\theta,\sin\theta,0).
```

Only $`\sigma_{ab}`$ changes. Its derivative is $`-AB\sin\theta`$, so the predicted slope of the **volume** energy is $`-AB\sin\theta\,e_{ab}`$. This construction covers negative mixed invariants even if the sampled molecular gradients nearly align. The rotated configurations probe a local function and need not be a self-consistent molecular field.

```python
ix=np.argmin(abs(rho[:,0].sum(0)-.25))
ga,gb=np.sqrt(aa[ix]),np.sqrt(bb[ix])
def rotate_gradient(theta,code):
    point=rho[:,:,ix:ix+1].copy()
    point[0,1:,0]=[ga,0,0]
    point[1,1:,0]=[gb*np.cos(theta),gb*np.sin(theta),0]
    val,(_,ds),*_=xc.eval_xc(code,point,spin=1)
    return point[:,0].sum()*val[0],-ga*gb*np.sin(theta)*ds[0,1]
angle=2.
for code in ['GGA_X_PBE','GGA_C_PBE','PBE']:
    t=1e-5
    minus=rotate_gradient(angle-t,code)[0]
    plus=rotate_gradient(angle+t,code)[0]
    slope=rotate_gradient(angle,code)[1]
    print(code,'analytic and FD',slope,(plus-minus)/(2*t))
    check(slope,(plus-minus)/(2*t),atol=1e-9)
```

```text
GGA_X_PBE analytic and FD -0.0 0.0
GGA_C_PBE analytic and FD -0.0035930645557933107 -0.003593064555607039
PBE analytic and FD -0.0035930645557933107 -0.003593064555607039
```

The exchange row is invariant. The correlation row supplies the entire angular slope. A factor of two error here identifies the packing of the mixed invariant before any AO integration enters the test.

## 13 · Reduce UKS to the restricted limit

At zero magnetization choose $`D^a=D^b=D_{\rm tot}/2`$. This is a diagnostic ensemble, not a triplet oxygen determinant. The exchange spin scaling and the unpolarized limit of the correlation formula must yield the scalar PBE energy on the same grid. A variation of the total density corresponds to half the variation in each spin. Therefore

```math
V_{\rm restricted}=\tfrac12(V^\alpha+V^\beta),\qquad
V_{\rm magnetic}=\tfrac12(V^\alpha-V^\beta).
```

The magnetic derivative vanishes at zero magnetization. Its second derivative generally survives. One can separate numerical spin asymmetry from the energy gained by allowing the measured spin polarization.

```python
unpol=np.stack([total/2,total/2])
N=ni.NumInt()
_,Eu,Vu=N.nr_uks(mol,grid,'PBE',unpol)
_,Es,Vs=N.nr_rks(mol,grid,'PBE',total)
check(Eu,Es,atol=1e-9)
check(Vu.mean(0),Vs,atol=1e-9)
check(Vu[0]-Vu[1],0,atol=1e-10)
print('XC change at fixed charge density',Exc-Eu)
m0=(D[0]-D[1])/2
for t in [0,.25,.5,.75,1]:
    Dt=unpol+t*np.array([m0,-m0])
    _,Et,Vt=N.nr_uks(mol,grid,'PBE',Dt)
    print(f'{t:4.2f}  E_xc={Et:14.8f}  slope={tr(Vt[0]-Vt[1],m0): .8f}')
```

```text
XC change at fixed charge density -0.04452525296333931
0.00  E_xc=  -16.86766772  slope=-0.00000000
0.25  E_xc=  -16.87043477  slope=-0.02214476
0.50  E_xc=  -16.87874849  slope=-0.04439023
0.75  E_xc=  -16.89264673  slope=-0.06683797
1.00  E_xc=  -16.91219297  slope=-0.08959180
```

Along this path the total density matrix is fixed. The kinetic, nuclear attraction and Hartree energies therefore remain constant. The spin count varies continuously, so interpreting the endpoint difference as a spectroscopic singlet–triplet gap would be incorrect.

## 14 · Extend the matrix to unrestricted PBE0

Use the same determinant for a controlled comparison with a global hybrid. Exact exchange contracts only the density of the same spin. For hybrid fraction $c$, the energy contribution and both derivatives are

```math
E_K=-\frac c2\sum_s\mathrm{Tr}(D^sK[D^s]),\qquad
\delta E_K=-c\sum_s\mathrm{Tr}(K[D^s]\delta D^s).
```

The restricted $-cK/2$ matrix follows only after substituting $D^s=D/2$. Carrying that factor into UKS would halve the exact exchange. Compare the reconstructed energy and both matrices at the PBE density, then separately let the hybrid orbitals relax.

```python
hy=dft.UKS(mol)
hy.xc='PBE0'
hy.grids=grid
hy.small_rho_cutoff=0
hy.conv_tol=1e-10
coef=xc.hybrid_coeff(hy.xc)
_,Epart,Vpart=N.nr_uks(mol,grid,hy.xc,D)
K=hy.get_k(mol,D)
Ehy=mol.energy_nuc()+tr(total,h+.5*J)+Epart-.5*coef*tr(D,K).sum()
check(hy.get_fock(dm=D),h+J+Vpart-coef*K,atol=1e-8)
check(hy.energy_tot(dm=D),Ehy,rtol=0,atol=1e-8)
hy.kernel(dm0=D)
assert hy.converged
print('fixed and relaxed PBE0',Ehy,hy.e_tot)
print('relaxation in mEh',1000*(hy.e_tot-Ehy),'spin',hy.spin_square()[0])
```

```text
fixed and relaxed PBE0 -150.18077162144715 -150.1817830145235
relaxation in mEh -1.0113930763395729 spin 2.006985038654536
```

The difference at fixed $D$ measures a change of energy model. The subsequent difference measures the change of determinant. In the [UKS hybrid branch](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/uks.py#L30), locate the common Coulomb sum and the separate exchange arrays. Compare the corresponding [restricted branch](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/rks.py#L37) to see where the occupation convention enters.

## 15 · Read the implementation

Start from [UKS effective potential](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/uks.py#L30). Follow [two spin blocks in nr_uks](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L1192) to the [wrapper](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L715) and [native bridge](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/lib/dft/libxc_itrf.c#L968). In Libxc compare the [PBE exchange function](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_x_pbe.mpl) with [PBE correlation](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_c_pbe.mpl). Look for the dependence on the total gradient in the latter. The installed function names below locate the actual copy used by your kernel.

```python
for f in [dft.uks.get_veff, ni.nr_uks, xc.eval_xc]:
    print(f.__module__,f.__name__,inspect.getsourcelines(f)[1])
print(xc.xc_reference('PBE'))
```

```text
pyscf.dft.uks get_veff 30
pyscf.dft.numint nr_uks 1192
pyscf.dft.libxc eval_xc 715
['J. P. Perdew, K. Burke, and M. Ernzerhof,  Phys. Rev. Lett. 77, 3865 (1996)', 'J. P. Perdew, K. Burke, and M. Ernzerhof,  Phys. Rev. Lett. 78, 1396 (1997)', 'J. P. Perdew, K. Burke, and M. Ernzerhof,  Phys. Rev. Lett. 77, 3865 (1996)', 'J. P. Perdew, K. Burke, and M. Ernzerhof,  Phys. Rev. Lett. 78, 1396 (1997)']
```

**Worked extension.** Set the two spin inputs equal to half the same closed-shell GGA array. Then all three invariants equal a quarter of the scalar invariant and the two density partials must coincide. The derivative along a common change of density averages the two spin potentials. This is why summing the two matrices would give twice the restricted result.

[Perdew, Burke and Ernzerhof (1996)](https://doi.org/10.1103/PhysRevLett.77.3865) gives the enhancement and spin dependence. [Perdew and Wang (1992)](https://doi.org/10.1103/PhysRevB.45.13244) supplies the uniform-gas input. Compare the packed derivatives with the [Libxc manual](https://libxc.gitlab.io/manual/).

[Continue to 04 · Inside a meta-GGA with r²SCAN](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-r2scan.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
