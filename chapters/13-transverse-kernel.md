# 13 · Noncollinear spin response and full SF-TDDFT

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/13-transverse-kernel.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/13-transverse-kernel.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/13-transverse-kernel.ipynb)

**Which derivative of a spin functional rotates a magnetic moment?** Derive the transverse LSDA kernel, integrate it independently for bent methylene, compare to PySCF-Forge and MCFun and solve both TDA and full spin-flip linear response. Distinguish the spin quadrature from the molecular grid.

**Run independently** with a fresh CPU kernel and **Run all**. In Colab the first cell installs the pinned chemistry packages if needed. See the [local setup](https://github.com/Dilawars9/inside-dft#run-locally) for Jupyter. Molecular input distances are in Å. Integrals, derivatives and energies use atomic units unless labelled. We use real orbitals at fixed nuclear coordinates.

```python
import os, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault('OMP_NUM_THREADS','1')
requirements = {'pyscf': '2.15.0', 'mcfun': '0.3.0'}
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
{'pyscf': '2.15.0', 'mcfun': '0.3.0'}
```

```text
PySCF 2.15.0 Libxc 7.1.2
```

## 1 · A reproducible route to the source

The [PySCF-Forge 1.1.1 distribution](https://pypi.org/project/pyscf-forge/1.1.1/#files) contains the spin-flip module. To avoid compiling unrelated extensions the next cell downloads its published archive, checks the SHA-256 and loads only the Python files in `pyscf/sftda`. For offline use point `INSIDE_DFT_FORGE` at the unpacked folder containing `pyscf`. Start with a fresh kernel.

```python
# Only the pure Python response modules are needed. Leave PySCF itself untouched.
from pathlib import Path
import pyscf, hashlib, tempfile, tarfile, urllib.request, io
if os.environ.get('INSIDE_DFT_FORGE'):
    plugins = Path(os.environ['INSIDE_DFT_FORGE'])/'pyscf'
else:
    url = ('https://files.pythonhosted.org/packages/11/e2/'
           '5aa8c2114f6b0a2e04bee7ba4bbe6f9ed4dccd18c77b52ec8ce9cd370a38/pyscf_forge-1.1.1.tar.gz')
    raw = urllib.request.urlopen(url,timeout=60).read()
    digest = '8300737d6050cd99890fc038280e4c983e2e5e12ef4ec876fd59473fa879cbf0'
    if hashlib.sha256(raw).hexdigest()!=digest:
        raise ValueError('Unexpected PyPI archive')
    scratch = tempfile.TemporaryDirectory()
    plugins = Path(scratch.name)/'pyscf'
    dest = plugins/'sftda'
    dest.mkdir(parents=True)
    with tarfile.open(fileobj=io.BytesIO(raw),mode='r:gz') as archive:
        for entry in archive:
            p = Path(entry.name)
            if entry.isfile() and p.parts[-3:-1]==('pyscf','sftda') and p.suffix=='.py':
                (dest/p.name).write_bytes(archive.extractfile(entry).read())
pyscf.__path__.insert(0,str(plugins))
from pyscf.sftda import uhf_sf
print('Spin-flip modules from PySCF-Forge 1.1.1')
```

```text
Spin-flip modules from PySCF-Forge 1.1.1
```

## 2 · Density and magnetization coordinates

Write the local spin density matrix and its eigenvalues as

```math
D=\frac12\begin{pmatrix}n+m_z&m_x-im_y\\m_x+im_y&n-m_z\end{pmatrix},
\qquad n_\pm=\tfrac12(n\pm|\mathbf m|).
```

Here $`m_z=\rho_\alpha-\rho_\beta`$ carries **no** factor of one half. For spin-rotation invariant local energy density $`e(n,|\mathbf m|)`$, let $`m=m_z`$ and tilt by $x$. At positive $m$, $`\sqrt{m^2+x^2}=m+x^2/(2m)+O(x^4)`$. Thus the transverse Hessian is $`e_m/m`$ while the longitudinal Hessian is $`e_{mm}`$. Evenness in signed $m$ gives the same ratio for negative values.

The kernel acting on an off-diagonal spin density uses twice the transverse Hessian. Indeed $`m_x^2+m_y^2=4D_{\alpha\beta}D_{\beta\alpha}`$. With Libxc derivatives of energy **per volume**,

```math
W_\perp=2e_m/m=(v_\alpha-v_\beta)/m,\qquad
2e_{mm}=\tfrac12(f_{\alpha\alpha}-2f_{\alpha\beta}+f_{\beta\beta}).
```

They coincide at zero magnetization for a smooth energy. Use a derivative limit to avoid cancellation there. Test the tilt by finite differences of $`n\epsilon_{xc}`$ at a physical density.

```python
code = 'LDA,VWN'
def volume(n,m):
    rho = np.array([[(n+m)/2],[(n-m)/2]])
    return n*xc.eval_xc(code,rho,spin=1,deriv=0)[0][0]
n,m = .4,.16
_,v,f,_ = xc.eval_xc(code,np.array([[(n+m)/2],[(n-m)/2]]),spin=1,deriv=2)
trans = (v[0][0,0]-v[0][0,1])/m
long = f[0][0]@np.array([.5,-1.,.5])
for dx in [1e-2,1e-3,1e-4]:
    tilt = 4*(volume(n,np.hypot(m,dx))-volume(n,m))/dx**2
    stretch = 2*(volume(n,m+dx)+volume(n,m-dx)-2*volume(n,m))/dx**2
    print(dx,tilt,stretch)
check([tilt,stretch],[trans,long],atol=2e-6)
```

```text
0.01 -1.0265038384149605 -1.0807463928463878
0.001 -1.0264513923274876 -1.0807031237680675
0.0001 -1.0264508798485394 -1.0807026828985045
```

## 3 · Construct the matrix on a molecular grid

For the spin-lowering branch $`\eta_{ia}=\phi_i^\alpha\phi_a^\beta`$. The local kernel gives a weighted Gram matrix with signed weights. UKS orbitals in the two channels differ, so use the correct coefficient for each factor.

```math
A^-_{ia,jb}=\delta_{ij}\delta_{ab}(\epsilon_a^\beta-\epsilon_i^\alpha)+
\sum_g w_g\eta_{ia}(g)W_\perp(g)\eta_{jb}(g).
```

The example uses a pure local functional. For a hybrid retain the exchange integral of Chapter 12. Products are flattened with the particle index fastest, following Forge. Very low density regions need an explicit cutoff.

```python
mol = gto.M(atom='C 0 0 0;H .99 0 .45;H -.99 0 .45',spin=2,basis='6-31g',verbose=0)
mf = dft.UKS(mol,xc=code)
mf.grids.level = 1
mf.run(conv_tol=1e-11)
assert mf.converged
ao = ni.eval_ao(mol,mf.grids.coords)
rho = np.array([ni.eval_rho(mol,ao,d,hermi=1) for d in mf.make_rdm1()])
n,m = rho.sum(0),rho[0]-rho[1]
_,v,f,_ = xc.eval_xc(code,rho,spin=1,deriv=2)
long = f[0]@np.array([.5,-1.,.5])
W = np.divide(v[0][:,0]-v[0][:,1],m,out=long.copy(),where=abs(m)>1e-7*n)
W[n<1e-13] = 0
def transition(hole,particle):
    i,a = mf.mo_occ[hole]>0,mf.mo_occ[particle]==0
    o,p = ao@mf.mo_coeff[hole][:,i],ao@mf.mo_coeff[particle][:,a]
    gap = mf.mo_energy[particle][a][None,:]-mf.mo_energy[hole][i][:,None]
    return np.einsum('gi,ga->gia',o,p).reshape(len(ao),-1),np.diag(gap.ravel())
minus,Dm = transition(0,1)
plus,Dp = transition(1,0)
def kernel(L,R,w):
    return L.T@((mf.grids.weights*w)[:,None]*R)
Am = Dm+kernel(minus,minus,W)
Ap = Dp+kernel(plus,plus,W)
B = kernel(minus,plus,W)
print('A−, A+, B',Am.shape,Ap.shape,B.shape)
print('Error using longitudinal instead',np.linalg.norm(kernel(minus,minus,long-W)))
```

```text
A−, A+, B (50, 50) (24, 24) (50, 24)
Error using longitudinal instead 0.029521128424109748
```

## 4 · Derive the multicollinear quadrature

Since $`e_m(n,0)=0`$, integrate the longitudinal Hessian along scaled magnetizations. For LSDA this gives

```math
2\int_0^1 e_{mm}(n,tm)\,dt=\frac{2}{m}\int_0^m e_{mm}(n,u)\,du=W_\perp.
```

MCFun samples the projection variable $t$ on the unit interval. In a GGA it scales the magnetization gradients too and integrates a tensor. A pointwise LSDA ratio loses gradient channels. Read [Li et al.](https://doi.org/10.1021/acs.jctc.3c00059) alongside `mcfun/eval_xc.py`, `_eval_xc_sf`, and Forge `numint2c_sftd.py`. Forge converts up/down derivatives to total/spin derivatives and multiplies by two at contraction.

```python
def blocks(q):
    a,b = uhf_sf.get_ab_sf(mf,collinear_samples=q)
    def flat(t):
        return t.reshape(t.shape[0]*t.shape[1],-1)
    check(flat(b[0]),flat(b[1]).T,atol=1e-10)
    return flat(a[1]),flat(a[0]),flat(b[1])
bare = blocks(-1)
check(bare[0],Dm,atol=1e-10)
samples = [2,4,8,16,32,64]
errors = []
for q in samples:
    F,G,H = blocks(q)
    errors.append([np.linalg.norm(x-y) for x,y in zip((F,G,H),(Am,Ap,B))])
    print(q,'Frobenius errors',np.array(errors[-1]))
assert max(errors[-1])<2e-5
```

```text
2 Frobenius errors [0.0006525 0.0000321 0.0001168]
```

```text
4 Frobenius errors [0.0000392 0.0000018 0.0000072]
8 Frobenius errors [0.0000002 0.        0.       ]
```

```text
16 Frobenius errors [0. 0. 0.]
```

```text
32 Frobenius errors [0. 0. 0.]
```

```text
64 Frobenius errors [0. 0. 0.]
```

## 5 · Why the full system has unequal blocks

A spin-lowering excitation couples to a **de-excitation of the opposite flip**. With $`J=\mathrm{diag}(I_-,-I_+)`$ the dynamical matrix is $J$ times a symmetric Hessian. Therefore $L^T J=JL$,

```math
L=\begin{pmatrix}A^-&B\\-B^T&-A^+\end{pmatrix},\qquad
L\binom{X}{Y}=\omega\binom{X}{Y}.
```

Eliminating the lower row gives $`[A^- - B(A^++\omega I)^{-1}B^T]X=\omega X`$ when the inverse exists. The frequency-dependent term disappears in TDA. A real positive-metric root satisfies $X^T X-Y^T Y=1$ after normalization. Screening on energy sign would discard legitimate negative spin flips. Complex or nearly null-norm modes need separate stability analysis.

```python
def full(F,G,H):
    L = np.block([[F,H],[-H.T,-G]])
    J = np.diag(np.r_[np.ones(len(F)),-np.ones(len(G))])
    check(L.T@J,J@L,atol=2e-10)
    z,U = np.linalg.eig(L)
    if abs(z.imag).max()>1e-7: raise ValueError('Complex mode')
    s = np.einsum('ik,ij,jk->k',U.conj(),J,U).real
    idx = np.flatnonzero(s>1e-7)
    idx = idx[np.argsort(z.real[idx])]
    X = U[:,idx]/np.sqrt(s[idx])
    check(L@X,X*z[idx],atol=1e-8)
    return z.real[idx],np.sum(abs(X[len(F):])**2,axis=0)
e,y2 = full(F,G,H)
tda = np.linalg.eigvalsh(F)
check(full(F,G,0*H)[0],tda,atol=1e-8)
print('Columns are bare, TDA, full (eV from reference) and backward norm²')
print(np.c_[27.211386*np.sort(Dm.diagonal())[:6],27.211386*tda[:6],27.211386*e[:6],y2[:6]])
```

```text
Columns are bare, TDA, full (eV from reference) and backward norm²
[[ 2.0938926  0.0386524 -0.         0.0023542]
 [ 2.8501677  1.0954437  1.0946411  0.0000273]
 [ 3.0694471  1.5629251  1.5592593  0.0001689]
 [ 3.8257223  3.3782119  3.3781566  0.0000017]
 [ 7.8419794  7.3265854  7.315957   0.0003485]
 [ 8.0210294  7.5598736  7.5559725  0.0001111]]
```

## 6 · Separate numerical convergence from physical interpretation

A global spin rotation should cost no energy for a spin-rotation invariant approximation at stationarity. Inspect the smallest-magnitude full root. TDA need not preserve this zero mode. Methylene's first nonzero gap is sensitive to functional, grid, basis and geometry. Compare the same mode character before using a number as a singlet–triplet splitting.

```python
print('Nearest zero full mode (Eh)',e[np.argmin(abs(e))])
fig,ax = plt.subplots(1,2,figsize=(9,3.4),layout='constrained')
ax[0].loglog(samples,errors,'o-')
ax[0].legend(['A−','A+','B'])
ax[0].set(xlabel='Spin samples',ylabel='Frobenius error (Eh)',title='LSDA quadrature')
ax[1].plot(range(6),27.211386*tda[:6],'o-',label='TDA')
ax[1].plot(range(6),27.211386*e[:6],'x--',label='Full')
ax[1].legend()
ax[1].set(xlabel='Energy rank',ylabel='Energy from triplet (eV)',title='CH₂ · 6-31G')
show(fig)
print('\n'.join(line.strip() for line in inspect.getsource(uhf_sf.get_ab_sf).splitlines()
                if 'a = (a_' in line or 'collinear_samples <' in line or 'wfxc*2' in line)[:500])
```

```text
Nearest zero full mode (Eh) -6.113107617857944e-10
```

![Convergence of transverse spin response and the effect of backward amplitudes](figures/13-transverse-kernel-1.png)

```text
a = (a_b2a, a_a2b)
if collinear_samples < 0:
w_ov = lib.einsum('ria,r->ria', rho_ov_b2a, wfxc*2.0)
w_ov = lib.einsum('ria,r->ria', rho_ov_a2b, wfxc*2.0)
w_ov = lib.einsum('xyr,xria->yria', wfxc*2.0, rho_ov_b2a)
w_ov = lib.einsum('xyr,xria->yria', wfxc*2.0, rho_ov_a2b)
w_ov = lib.einsum('xyr,xria->yria', wfxc*2.0, rho_ov_b2a)
w_ov = lib.einsum('xyr,xria->yria', wfxc*2.0, rho_ov_a2b)
```

## From a local kernel to a gradient kernel

A GGA adds the spatial derivatives of each spin density. Work in Cartesian density coordinates $`u=(\rho,\partial_x\rho,\partial_y\rho,\partial_z\rho)`$, for which PySCF has already differentiated the Libxc gradient invariants. For example $`\sigma_{\alpha\alpha}=|\nabla\rho_\alpha|^2`$ gives $`\partial\sigma_{\alpha\alpha}/\partial(\partial_x\rho_\alpha)=2\partial_x\rho_\alpha`$. A second derivative includes the derivative of this factor. Dropping that term while transforming a raw Libxc Hessian is a common error.

For each scaled magnetization construct $`u_\alpha=(u_n+t u_m)/2`$ and $`u_\beta=(u_n-t u_m)/2`$. With $`f_{\sigma l,\tau r}`$ the Cartesian spin Hessian, the transverse kernel in flip normalization is

```math
W_{lr}=\frac12\int_0^1\sum_{\sigma\tau}s_\sigma s_\tau f_{\sigma l,\tau r}(u_\alpha,u_\beta)\,dt,\qquad
s_\alpha=1,\quad s_\beta=-1.
```

Build the transition features by the product rule. Use a Gauss–Legendre rule on the projected interval. Check every element of the lowering block against a second Forge calculation at the same number of samples.

```python
gga = dft.UKS(mol,xc='PBE')
gga.grids.level = 0
gga.run(conv_tol=1e-11)
assert gga.converged
basis = ni.eval_ao(mol,gga.grids.coords,deriv=1)
density = np.array([ni.eval_rho(mol,basis,d,xctype='GGA',hermi=1)
                    for d in gga.make_rdm1()])
total,mag = density.sum(0),density[0]-density[1]
nodes,weights = np.polynomial.legendre.leggauss(12)
kernel4 = np.zeros((4,4,total.shape[-1]))
for t,w in zip((nodes+1)/2,weights/2):
    inputs = np.array([total+t*mag,total-t*mag])/2
    f = ni.NumInt().eval_xc_eff('PBE',inputs,deriv=2,xctype='GGA',spin=1)[2]
    kernel4 += .5*w*(f[0,:,0]-f[0,:,1]-f[1,:,0]+f[1,:,1])
i,a = gga.mo_occ[0]>0,gga.mo_occ[1]==0
o,p = basis@gga.mo_coeff[0][:,i],basis@gga.mo_coeff[1][:,a]
features = np.einsum('lgi,ga->lgia',o,p[0])
features[1:] += np.einsum('gi,lga->lgia',o[0],p[1:])
features = features.reshape(4,len(gga.grids.weights),-1)
def gga_product(W):
    weighted = np.einsum('lrg,rgk,g->lgk',W,features,gga.grids.weights,optimize=True)
    return np.einsum('lgi,lgj->ij',features,weighted,optimize=True)
D = np.diag((gga.mo_energy[1][a][None,:]-gga.mo_energy[0][i][:,None]).ravel())
numerical = D+gga_product(kernel4)
target = uhf_sf.get_ab_sf(gga,collinear_samples=12)[0][1].reshape(D.shape)
scalar_only = np.zeros_like(kernel4)
scalar_only[0,0] = kernel4[0,0]
print('PBE maximum error',abs(numerical-target).max())
print('Frobenius error without gradient features',np.linalg.norm(D+gga_product(scalar_only)-target))
check(numerical,target,atol=2e-7)
```

```text
PBE maximum error 5.620504062164855e-16
Frobenius error without gradient features 0.17862424285330253
```

The second test changes the approximated **operator**, not just the accuracy of integration. The coarse spatial grid is shared across the two implementations to isolate algebra. A grid-convergence study must rebuild the reference as well as the response.

**Source extension.** Compare [PySCF spin derivative conversion](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/xc_deriv.py), [Libxc exchange](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/lda_x.c), Forge `uhf_sf.get_ab_sf` and `uks_sf.CasidaTDDFT.gen_vind`. The dense solve uses Forge's explicit blocks and NumPy's general eigensolver. Repeat on a finer **spatial** grid at fixed spin quadrature. Explain why that tests a different integral.

[Continue to 14 · How two triplets build a mixed reference](https://github.com/Dilawars9/inside-dft/blob/main/chapters/14-mixed-reference.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
