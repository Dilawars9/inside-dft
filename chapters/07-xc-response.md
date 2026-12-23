# 07 · From the XC kernel to static polarizability

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/07-xc-response.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/07-xc-response.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/07-xc-response.ipynb)

**What changes when the density itself responds?** Starting with PBE on CO, turn Libxc's three scalar second derivatives into a Cartesian kernel. Apply it to trial densities, solve the occupied–virtual response equation for three electric fields, and recover the polarizability independently from relaxed dipoles and energies. All fields are static and the nuclei are clamped.

**Suggested background** · Chapter 01, section 15 and chapter 02, section 5. Each part uses the variables constructed in earlier cells.

- 1–6 · Scalar partials, Cartesian Hessian and AO action
- 7–11 · Orbital equations and independent finite fields
- 12–15 · Channel analysis, hybrids and iterative solution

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

## 1 · Define the response problem

The molecular dipole in electronic charge units is $`\boldsymbol\mu=\sum_A Z_A\mathbf R_A-\mathrm{Tr}(D\mathbf r)`$. An external field $`\mathbf F`$ adds $`-\mathbf F\cdot\boldsymbol\mu`$ to the energy. This gives a **positive** electronic perturbation $`+F_z z`$. In a neutral system a rigid origin shift cancels between nuclear and electronic terms. We put the CO axis along $z$ and use a diffuse polarized basis.

```python
from pyscf import ao2mo, tdscf
mol=gto.M(atom='C 0 0 0; O 0 0 1.128',basis='6-31+g*',verbose=0)
def model():
    m=dft.RKS(mol)
    m.xc='PBE'
    m.grids.level=2
    m.small_rho_cutoff=0
    m.conv_tol=1e-12
    m.conv_tol_grad=1e-9
    return m
mf=model().run()
assert mf.converged
C,e,f=mf.mo_coeff,mf.mo_energy,mf.mo_occ
O,U=C[:,f>0],C[:,f==0]
D=2*O@O.T
gap=e[f==0][None,:]-e[f>0][:,None]
grid=mf.grids
ao=ni.eval_ao(mol,grid.coords,deriv=1)
w=grid.weights
r=mol.intor_symmetric('int1e_r',comp=3)
print(mf.e_tot, 'gaps shape',gap.shape,'minimum',gap.min())
```

```text
-113.18839572924115 gaps shape (7, 29) minimum 0.2585650612919478
```

## 2 · Distinguish three derivatives

Write $`R=(n,q_x,q_y,q_z)`$, $`\mathbf q=\nabla n`$, $`\sigma=\mathbf q^T\mathbf q`$ and $`e=n\epsilon_{xc}`$. The ground-state density map $`D\mapsto R`$ is linear for a fixed AO basis and grid. The change of variables $`R\mapsto(n,\sigma)`$ is nonlinear. Finally the Libxc model maps those two invariants to the volume energy.

```math
\delta R=(u,\mathbf v),\qquad
\delta\sigma=2\mathbf q^T\mathbf v,\qquad
\delta e=e_nu+2e_\sigma\mathbf q^T\mathbf v .
```

Keep directional densities signed. Even though the ground-state density is nonnegative, an occupied–virtual rotation redistributes electrons with both signs.

```python
A,B=ao[0],ao[1:]
def density(d):
    t=A@d
    return np.vstack([(A*t).sum(1),2*np.einsum('kgm,gm->kg',B,t)])
R=density(D)
q=R[1:]
eps,(vn,vs),(nn,ns,ss),_=xc.eval_xc('PBE',R,deriv=2)
print('rho, v, f shapes',R.shape,vn.shape,np.array([nn,ns,ss]).shape)
check(R,ni.eval_rho(mol,ao,D,xctype='GGA'),atol=1e-10)
```

```text
rho, v, f shapes (4, 22416) (22416,) (3, 22416)
```

## 3 · Derive the Cartesian Hessian

Differentiate $`e_n`$ once and $`2e_\sigma\mathbf q`$ by the product rule. The latter has both the change of scalar coefficient and the explicit change of the gradient vector. For two directions $`(u,\mathbf v)`$ and $`(a,\mathbf b)`$,

```math
\delta^2e=e_{nn}ua+2e_{n\sigma}(u\mathbf q^T\mathbf b+a\mathbf q^T\mathbf v)
+4e_{\sigma\sigma}(\mathbf q^T\mathbf v)(\mathbf q^T\mathbf b)
+2e_\sigma\mathbf v^T\mathbf b .
```

The last term survives even at $`\mathbf q=0`$. In block form the point Hessian is

```math
H=\begin{pmatrix}
e_{nn} & 2e_{n\sigma}\mathbf q^T\\[0pt]
2e_{n\sigma}\mathbf q & 4e_{\sigma\sigma}\mathbf q\mathbf q^T+2e_\sigma I_3
\end{pmatrix}.
```

This matrix has four Cartesian rows, although the scalar functional has only two arguments. Compare to the transformed PySCF interface pointwise before doing any quadrature.

```python
H=np.empty((4,4,len(w)))
H[0,0]=nn
H[0,1:]=H[1:,0]=2*ns*q
H[1:,1:]=4*ss*q[:,None]*q[None,:]+2*vs*np.eye(3)[:,:,None]
N=ni.NumInt()
library=N.eval_xc_eff('PBE',R,deriv=2,xctype='GGA')[2]
check(H,library,atol=1e-8,rtol=2e-10)
check(H,H.swapaxes(0,1),atol=1e-9)
print('H axes input, input, point',H.shape)
```

```text
H axes input, input, point (4, 4, 22416)
```

## 4 · Design a perturbation that exposes the product rule

At a point with nonzero gradient choose a perpendicular direction $`\mathbf v`$. Then $`\sigma(t)=\sigma(0)+t^2|\mathbf v|^2`$ has zero first derivative and nonzero second derivative. The entire curvature is $`2e_\sigma|\mathbf v|^2`$. A calculation using only Libxc's second derivatives gives zero here.

```python
k=np.argmax(abs(vs)*(R[0]>.2)*(np.linalg.norm(q[:2],axis=0)>.05))
p=np.array([0.,-q[1,k],q[0,k],0.])
p/=np.linalg.norm(p)
def point(t):
    y=R[:,k]+t*p
    return y[0]*xc.eval_xc('PBE',y[:,None],deriv=0)[0][0]
for h in [.003,.001,.0003]:
    fd=(point(h)+point(-h)-2*point(0))/h**2
    print(h,fd,p@H[:,:,k]@p)
check(fd,2*vs[k],atol=2e-7)
```

```text
0.003 -0.03033245942690104 -0.03033233204900291
0.001 -0.03033234621807601 -0.03033233204900291
0.0003 -0.030332333558449585 -0.03033233204900291
```

## 5 · Push the Hessian back to the AO basis

Define $`L_{0,\mu\nu}=\chi_\mu\chi_\nu`$ and $`L_{k,\mu\nu}=\partial_k(\chi_\mu\chi_\nu)`$. Applying $L$ to a matrix creates its four density rows. Its quadrature-weighted adjoint assembles the potential. Since $L$ itself is fixed, the kernel action is

```math
\mathcal K_{\rm xc}[d]=\sum_g w_g L_g^T H_g L_g d.
```

Here $`L_g^T`$ acts on the flattened AO-pair space. Avoid storing it by differentiating the two AO factors explicitly. Build a first-order density from an arbitrary rectangular array $`Z_{ia}`$. The term $2UZ^TO^T$ changes occupied ket coefficients. Its transpose changes the bras.

```python
def tangent(Z):
    part=2*U@Z.T@O.T
    return part+part.T
def push(y):
    half=A.T@np.einsum('kg,kgm->gm',w*y[1:],B)
    return A.T@((w*y[0])[:,None]*A)+half+half.T
def response(d,kernel=H):
    return push(np.einsum('xyg,yg->xg',kernel,density(d)))

rng=np.random.default_rng(72)
Z=rng.normal(size=gap.shape)
Z/=np.linalg.norm(Z)
d=tangent(Z)
check(np.trace(d@mf.get_ovlp()),0,atol=1e-11)
V1=response(d)
native=N.nr_rks_fxc(mol,grid,'PBE',D,d,hermi=1)
print('maximum kernel action error',abs(V1-native).max())
check(V1,native,atol=1e-8)
```

```text
maximum kernel action error 1.3357370765021415e-16
```

## 6 · Verify the derivative without calling the kernel

Take an exactly orthonormal path $`C(t)=C\exp(tG)`$ with an antisymmetric generator. Its occupied derivative is $UZ^T$. For any smooth path with this tangent, the derivative of the XC **potential** is the same. A second derivative of the energy along the path would also include the curvature of $D(t)$.

```python
from scipy.linalg import expm
no,nv=gap.shape
G=np.zeros((no+nv,no+nv))
G[:no,no:]=-Z
G[no:,:no]=Z.T
def potential(t):
    Ct=C@expm(t*G)
    dm=(Ct*f)@Ct.T
    return N.nr_rks(mol,grid,'PBE',dm)[2]
steps=np.logspace(-2,-6,5)
errors=[]
for h in steps:
    diff=(potential(h)-potential(-h))/(2*h)
    errors.append(abs(diff-V1).max())
print('step, max potential derivative error')
for h,err in zip(steps,errors): print(f'{h:.0e} {err:.2e}')
assert min(errors)<1e-7
bad=H.copy()
bad[1:,1:]-=2*vs*np.eye(3)[:,:,None]
print('omission error',abs(response(d,bad)-V1).max())
```

```text
step, max potential derivative error
1e-02 1.55e-05
1e-03 1.56e-07
1e-04 1.56e-09
1e-05 7.91e-10
1e-06 2.40e-09
omission error 0.006963823925631033
```

## 7 · Project the static equation

Differentiate $`FC_i=SC_i\epsilon_i`$ at fixed overlap and multiply by a virtual bra. The term containing $`\delta\epsilon_i`$ vanishes by orthogonality. Write $`Z_{ia}=\langle a|\partial i/\partial F_z\rangle`$, and set occupied–occupied rotations to zero, since they do not change a closed-shell projector.

```math
(\epsilon_a-\epsilon_i)Z_{ia}+
\langle i|J[d]+\mathcal K_{\rm xc}[d]|a\rangle=-\langle i|z|a\rangle.
```

For pure PBE there is no Fock exchange response. On the grid $`Ld=4\sum_{ia}Z_{ia}T_{ia}`$ where $`T_{ia}=(\psi_i\psi_a,\nabla(\psi_i\psi_a))`$. One factor of two comes from occupations and one from differentiating both ends. This gives the explicit Hessian in the nonredundant rotation space,

```math
M_{ia,jb}=\Delta_{ia}\delta_{ij}\delta_{ab}+4(ia|jb)
+4\sum_g w_g T_{ia,g}^T H_g T_{jb,g}.
```

## 8 · Build transition densities in blocks

There are $`n_o n_v`$ columns. Store only one block of transition densities at a time. Flattening the last two indices in C order makes $a$ vary fastest. The contractions below preserve exactly that order across grid, Coulomb and dipole arrays.

```python
size=gap.size
def transitions(b):
    o,v=b@O,b@U
    t=o[:,:,:,None]*v[0,None,:,None,:]
    t[1:]+=o[0,None,:,:,None]*v[1:,:,None,:]
    return t.reshape(4,b.shape[1],size)
Lxc=np.zeros((size,size))
for first in range(0,len(w),384):
    I=slice(first,first+384)
    T=transitions(ao[:,I])
    Y=np.einsum('xyg,ygp->xgp',H[:,:,I]*w[I],T)
    Lxc+=T.reshape(-1,size).T@Y.reshape(-1,size)
coul=ao2mo.general(mol,[O,U,O,U],compact=False).reshape(size,size)
M=np.diag(gap.ravel())+4*(coul+Lxc)
check(M,M.T,atol=1e-10)
check(4*Lxc@Z.ravel(),(O.T@V1@U).ravel(),atol=1e-9)
check(4*coul@Z.ravel(),(O.T@mf.get_j(dm=d)@U).ravel(),atol=1e-9)
print('dimension and lowest curvature',size,np.linalg.eigvalsh(M)[0])
```

```text
dimension and lowest curvature 203 0.34059996433785394
```

## 9 · Obtain the entire polarizability tensor

Stack three field directions into the rows of $`P_{x,ia}=\langle i|r_x|a\rangle`$. The dipole derivative is $`-\mathrm{Tr}(d r_x)`$ and the nuclear part stays fixed. Thus

```math
Z=-M^{-1}P^T,\qquad \alpha=-4P Z=4P M^{-1}P^T .
```

Use a linear solve. Compare independent orbital gaps, Coulomb response alone and the fully coupled answer. These comparisons use the same PBE orbitals. Both diagnostic calculations keep the original PBE solution.

```python
P=(O.T@r@U).reshape(3,size)
Zfield=np.linalg.solve(M,-P.T)
alpha=-4*P@Zfield
bare=4*(P/gap.ravel())@P.T
hartree=4*P@np.linalg.solve(np.diag(gap.ravel())+4*coul,P.T)
for label,a in [('bare',bare),('with J',hartree),('coupled',alpha)]:
    print(label,np.diag(a))
check(alpha,alpha.T,atol=1e-10)
check(alpha[0,0],alpha[1,1],atol=1e-3)
print('mean polarizability (bohr³)',np.trace(alpha)/3)
```

```text
bare [15.6837276 15.6837276 30.580866 ]
with J [ 9.2598958  9.2598958 14.4918718]
coupled [10.404373  10.404373  15.9227564]
mean polarizability (bohr³) 12.243834118203134
```

## 10 · Independent finite-field SCF

The field enters the one-electron Hamiltonian. Add the nuclear field interaction to the reported energy. It is linear in the field and cancels in the centered curvature, but retaining it makes the energy slope agree with the full permanent dipole.

```math
\alpha_{zz}\simeq\frac{\mu_z(h)-\mu_z(-h)}{2h}
\simeq-\frac{E(h)-2E(0)+E(-h)}{h^2}.
```

Smaller fields suppress nonlinear response but magnify numerical noise. Energy differences lose two powers of the step. Comparing both routes helps distinguish SCF noise from an algebraic error.

```python
zN=mol.atom_charges()@mol.atom_coords()[:,2]
core=mf.get_hcore()
def field(F):
    m=model()
    m.get_hcore=lambda *args: core+F*r[2]
    m.kernel(dm0=D)
    assert m.converged
    return m.e_tot-F*zN,zN-np.trace(m.make_rdm1()@r[2]),m.make_rdm1()
rows=[]
for h in [2e-3,1e-3,5e-4,2e-4]:
    ep,mp,dp=field(h)
    em,mm,dm=field(-h)
    rows.append([h,(mp-mm)/(2*h),-(ep+em-2*mf.e_tot)/h**2])
print('field, dipole route, energy route')
print(np.array(rows))
check(rows[-1][1:],alpha[2,2],atol=4e-4)
analytic=tangent(Zfield[:,2].reshape(gap.shape))
print('density derivative max error',abs((dp-dm)/(2*h)-analytic).max())
```

```text
field, dipole route, energy route
[[ 0.002     15.9241264 15.9234414]
 [ 0.001     15.9230995 15.922928 ]
 [ 0.0005    15.9228478 15.9227997]
 [ 0.0002    15.9227803 15.9227746]]
density derivative max error 5.47150580310074e-06
```

## 11 · Interpret the two convergence tests

The orbital test measures the derivative of a single potential at fixed grid, while the field test includes all SCF relaxation. In the former, a tenfold reduction of the step initially reduces the error about a hundredfold. The smallest step eventually loses significant digits. In the latter the induced Coulomb field reduces the independent-particle longitudinal response from about 30.58 to 14.49 bohr³. XC feedback raises it to about 15.92 bohr³. These differences are much larger than the last finite-field error.

```python
fig,ax=plt.subplots(1,2,figsize=(10,3.5),layout='constrained')
ax[0].loglog(steps,errors,'o-',color='teal')
ax[0].set(xlabel='Rotation step',ylabel='Max AO error (a.u.)',title='Derivative of the PBE potential')
fields,mus,ens=np.array(rows).T
for a,l in [(mus,'Dipole'),(ens,'Energy')]:
    ax[1].loglog(fields,abs(a-alpha[2,2]),'o-',label=l)
ax[1].legend()
ax[1].set(xlabel='Field magnitude (a.u.)',ylabel='Absolute error (bohr³)',title='CO longitudinal polarizability')
show(fig)
```

![Field response and convergence of finite differences for carbon monoxide](figures/07-xc-response-1.png)

## 12 · Resolve the polarizability into orbital channels

The diagonal approximation predicts $`4P_{z,ia}^2/\Delta_{ia}`$ per transition. After coupling, one useful decomposition is $`-4P_{z,ia}Z_{ia,z}`$. Its sum is invariant, but individual contributions depend on the canonical orbital convention. An interacting channel can even have the opposite sign to the total because other transitions induce a field opposing its own.

A low gap alone is insufficient. Charge must move in the direction of the perturbation. Compare the largest longitudinal channels with the minimum-gap transition. For degenerate orbitals compare sums over the full multiplet, since rotations of the pair change individual projections.

```python
free=4*P[2]**2/gap.ravel()
coupled=-4*P[2]*Zfield[:,2]
check(coupled.sum(),alpha[2,2],atol=1e-10)
ids=np.argsort(-abs(coupled))[:6]
print('i, a (absolute MO indices), gap, independent, coupled')
for t in [gap.argmin(),*ids]:
    i,j=divmod(int(t),nv)
    print(i,j+no,*(f'{v:.7f}' for v in [gap.ravel()[t],free[t],coupled[t]]))
print('fraction in largest six channels',coupled[ids].sum()/alpha[2,2])
```

```text
i, a (absolute MO indices), gap, independent, coupled
6 7 0.2585651 0.0000000 0.0000000
6 10 0.3850896 3.1925565 3.3897147
5 7 0.3632627 8.1779809 3.1347728
4 8 0.3632627 8.1779809 3.1347728
6 17 0.7303609 2.6289218 1.8814619
4 7 0.3632627 1.9372788 0.7425951
5 8 0.3632627 1.9372788 0.7425951
fraction in largest six channels 0.8180689478558916
```

## 13 · Test reciprocity and energy curvature

The second variation of a scalar functional must be symmetric. For two trial density matrices $`d_1,d_2`$ verify $`\mathrm{Tr}(d_1\mathcal K[d_2])=\mathrm{Tr}(d_2\mathcal K[d_1])`$. Then independently differentiate the energy along the rotation in section 6. The kernel alone cannot give the whole energy curvature along a curved path.

```math
\frac{d^2 E_{xc}}{dt^2}=\mathrm{Tr}(D'\mathcal K_{xc}[D'])+\mathrm{Tr}(D'' V_{xc}),\qquad
D''=4(UZ^T Z U^T-OZZ^TO^T).
```

The second expression follows by expanding the orbital exponential through $G^2/2$. The positive virtual term and negative occupied term conserve charge. Compare the two separate contributions and the full centered curvature.

```python
d2=tangent(Zfield[:,2].reshape(gap.shape))
check(np.trace(d2@V1),np.trace(d@response(d2)),atol=2e-9)
Dpp=4*(U@Z.T@Z@U.T-O@Z@Z.T@O.T)
check(np.trace(Dpp@mf.get_ovlp()),0,atol=1e-11)
_,exc0,V0=N.nr_rks(mol,grid,'PBE',D)
terms=np.array([np.trace(d@V1),np.trace(Dpp@V0)])
def path_energy(t):
    c=C@expm(t*G)
    return N.nr_rks(mol,grid,'PBE',(c*f)@c.T)[1]
print('kernel and path terms',terms)
for t in [.01,.003,.001]:
    curvature=(path_energy(t)+path_energy(-t)-2*exc0)/t**2
    print(t,curvature,curvature-terms.sum())
check(curvature,terms.sum(),atol=2e-5)
```

```text
kernel and path terms [-0.1409607  2.7149657]
0.01 2.5739808823033172 -2.410928987472971e-05
0.003 2.5740028167180955 -2.174875096461193e-06
0.001 2.574004746236369 -2.453568228588665e-07
```

## 14 · Recover a hybrid response without assembling new tensors

For a global hybrid with exact fraction $c$, the response action adds $-cK[d]/2$ and the semilocal exchange kernel carries weight $1-c$. Recompute the orbitals first. Using PBE gaps and inserting the PBE0 exchange term into the response would not be the derivative of a stationary PBE0 solution. The hybrid comparison also probes how much the exchange kernel changes the response *at fixed hybrid orbitals*.

Construct the matrix by acting on blocks of unit rotations. Each unit column produces the symmetric density $`2(|i\rangle\langle a|+|a\rangle\langle i|)`$. These blocks are signed tangents and must not be passed as ground-state densities.

```python
hy=model()
hy.xc='PBE0'
hy.kernel(dm0=D)
assert hy.converged
oh,uh=hy.mo_coeff[:,:no],hy.mo_coeff[:,no:]
gh=hy.mo_energy[None,no:]-hy.mo_energy[:no,None]
ph=(oh.T@r[2]@uh).ravel()
mh=np.diag(gh.ravel())
exchange_part=np.zeros_like(mh)
frac=xc.hybrid_coeff(hy.xc)
for j in range(0,size,16):
    I=slice(j,j+16)
    z=np.eye(size)[I].reshape(-1,no,nv)
    tmp=2*oh@z@uh.T
    dm1=tmp+tmp.transpose(0,2,1)
    j1,k1=hy.get_jk(dm=dm1)
    xc1=N.nr_rks_fxc(mol,hy.grids,hy.xc,hy.make_rdm1(),dm1,hermi=1)
    x1=-.5*frac*k1
    mh[:,I]+=(oh.T@(j1+xc1+x1)@uh).reshape(len(z),size).T
    exchange_part[:,I]=(oh.T@x1@uh).reshape(len(z),size).T
check(mh,mh.T,atol=1e-8)
def solve_z(matrix): return 4*ph@np.linalg.solve(matrix,ph)
print('PBE0 without K response, PBE0 full, PBE full',
      solve_z(mh-exchange_part),solve_z(mh),alpha[2,2])
```

```text
PBE0 without K response, PBE0 full, PBE full 13.264504865148208 15.291542446146286 15.92275640658416
```

For a real static perturbation the forward and backward response components have equal amplitudes. Their combined operator is $A+B$ in the singlet convention of the next chapter. This provides a separate check on exchange permutations. Compare that sum with the matrix built by applying the AO variation column by column.

```python
Ah,Bh=hy.TDDFT().get_ab()
print('hybrid projection error',abs(mh-(Ah+Bh).reshape(size,size)).max())
check(mh,(Ah+Bh).reshape(size,size),atol=3e-8)
```

```text
hybrid projection error 1.5563939026463913e-14
```

A check on $A+B$ alone cannot distinguish exchanging $A$ and $B$, since that leaves the sum unchanged. Chapter 08 tests both independently before reconstructing the spectrum.

## 15 · Dense versus matrix-free response

Return to the original pure PBE reference for this solve.

The dense matrix scales quadratically in the number of orbital pairs. A Krylov solver can instead call the response action. PySCF generates a function that applies Coulomb and XC terms together. Verify its action on the same tangent before solving for an electric field.

```python
from pyscf.scf import _response_functions
from scipy.sparse.linalg import LinearOperator, cg
apply=mf.gen_response(hermi=1)
def mv(z):
    dd=tangent(z.reshape(gap.shape))
    return gap.ravel()*z+(O.T@apply(dd)@U).ravel()
check(mv(Z.ravel()),M@Z.ravel(),atol=2e-9)
op=LinearOperator(M.shape,matvec=mv,dtype=float)
pre=LinearOperator(M.shape,matvec=lambda x:x/gap.ravel(),dtype=float)
sol,status=cg(op,-P[2],M=pre,rtol=1e-10)
assert status==0
check(sol,Zfield[:,2],atol=2e-8)
print('residual',np.linalg.norm(mv(sol)+P[2]))
```

```text
residual 3.086662167974548e-11
```

Follow [Libxc's GGA driver](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/gga.c), [PBE correlation algebra](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_c_pbe.mpl), [Cartesian derivative transformation](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/xc_deriv.py#L86), [AO kernel action](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L1418) and [response closure](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/_response_functions.py#L29). Look for the term proportional to the *first* sigma derivative in the Hessian.

```python
from pyscf.dft import xc_deriv
for func in (xc_deriv.transform_fxc,ni.nr_rks_fxc,_response_functions._gen_rhf_response):
    print(func.__name__,inspect.getsourcelines(func)[1])
```

```text
transform_fxc 86
nr_rks_fxc 1418
_gen_rhf_response 29
```

**Worked extension.** Translate the origin by $c$ along the bond. The matrix becomes $z-cS$. Projecting it gives $O^T(z-cS)U=O^TzU$ since $O^TSU=0$. The same argument fails if you replace $S$ by the identity in a nonorthogonal AO basis.

[Perdew, Burke and Ernzerhof (1996)](https://doi.org/10.1103/PhysRevLett.77.3865) supplies the functional. [Bauernschmitt and Ahlrichs (1996)](https://doi.org/10.1016/0009-2614%2896%2900440-X) develops the adiabatic response framework used next. See also the [PySCF DFT API](https://pyscf.org/pyscf_api_docs/pyscf.dft.html) and [Libxc interface manual](https://libxc.gitlab.io/manual/).

[Continue to 08 · From transition densities to molecular spectra](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-tddft.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
