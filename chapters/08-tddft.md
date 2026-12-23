# 08 · From transition densities to molecular spectra

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-tddft.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-tddft.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/08-tddft.ipynb)

**Why can the lowest molecular excitation be almost invisible in absorption?** Build the singlet response matrices of formaldehyde using PBE0. Solve the Tamm–Dancoff approximation (TDA) and full linear-response TDDFT, reconstruct transition dipoles, and use all positive roots to recover a static response. The derivation assumes real closed-shell orbitals, a stable reference in the tested channel, the adiabatic approximation and a finite basis.

**Suggested background** · 03 and 07. Each part uses the variables constructed in earlier cells.

- 1–5 · Derive and assemble both response blocks
- 6–11 · Solve, measure intensities and close the static sum
- 12–16 · Symmetry, incomplete roots and triplets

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

## 1 · Fix a plane and a spin convention

Place the C=O axis along $z$ in the $yz$ molecular plane. With a planar geometry, symmetry can make all three dipole components vanish for a particular singlet even when it has a low energy. We use diffuse functions because some virtual states extend far outside the valence region. Assignments of diffuse states still require basis convergence.

```python
from pyscf import ao2mo, tdscf
from scipy.linalg import eigh
from scipy.constants import physical_constants
eV=physical_constants['Hartree energy in eV'][0]
atom='C 0 0 0; O 0 0 1.208; H 0 .937 -.584; H 0 -.937 -.584'
mol=gto.M(atom=atom,basis='6-31+g*',verbose=0)
mf=dft.RKS(mol)
mf.xc='PBE0'
mf.grids.level=2
mf.small_rho_cutoff=0
mf.conv_tol=1e-11
mf.kernel()
assert mf.converged
C,e,f=mf.mo_coeff,mf.mo_energy,mf.mo_occ
O,U=C[:,f>0],C[:,f==0]
D=2*O@O.T
gap=e[f==0][None,:]-e[f>0][:,None]
no,nv=gap.shape
size=gap.size
a=xc.hybrid_coeff(mf.xc)
print('electrons, pairs, HF fraction',mol.nelectron,size,a)
print('orbital gap (eV)',gap.min()*eV)
```

```text
electrons, pairs, HF fraction 16 256 0.25
orbital gap (eV) 6.488601151587587
```

## 2 · From a time-dependent projector to two amplitudes

In an orthonormal MO basis the one-spin projector $P$ obeys $`i\dot P=[F[P],P]`$. Expand around $`P_0`$ and retain first order. Idempotency requires $`P_0\delta P+\delta P P_0=\delta P`$, so the occupied–occupied and virtual–virtual blocks vanish. The virtual–occupied component of the linearized equation is

```math
i\dot{\delta P}_{ai}=(\epsilon_a-\epsilon_i)\delta P_{ai}+\delta F_{ai}.
```

The conjugate block has the opposite sign. Insert positive- and negative-frequency components. Collect coefficients of the same Fourier factor to obtain

```math
\begin{pmatrix}A&B\\-B&-A\end{pmatrix}
\begin{pmatrix}X\\Y\end{pmatrix}=
\Omega\begin{pmatrix}X\\Y\end{pmatrix}.
```

Here $A$ multiplies the forward amplitude and $B$ couples the two sectors. In a singlet perturbation both spins move together. A single spatial transition therefore produces twice the charge response but exchange connects only equal spins. This is the origin of the factors below.

## 3 · Build the local and gradient pieces

Define $`T_{ia}=(\psi_i\psi_a,\nabla(\psi_i\psi_a))`$. Chapter 07 derived the four-dimensional Hessian $H$ of the semilocal volume energy with respect to density and its three gradient components. For PBE0, $`H=0.75H_x^{\rm PBE}+H_c^{\rm PBE}`$. The exact exchange derivative will be constructed from integrals separately.

```math
L_{ia,jb}=\sum_g w_g T_{ia,g}^T H_g T_{jb,g},\qquad
\nabla(\psi_i\psi_a)=\psi_a\nabla\psi_i+\psi_i\nabla\psi_a.
```

Compute the transition products in blocks. Check the raw scalar second derivatives of one block before using the Cartesian transformation. The transformation also requires the first sigma derivative.

```python
N=ni.NumInt()
L=np.zeros((size,size))
grid=mf.grids
def scalar_rows(code,rho):
    _,v,h,_=xc.eval_xc(code,rho,deriv=2)
    return np.vstack([*v,*h])
for j in range(0,len(grid.weights),384):
    sl=slice(j,j+384)
    ao=ni.eval_ao(mol,grid.coords[sl],deriv=1)
    rho=ni.eval_rho(mol,ao,D,xctype='GGA')
    if j==0:
        components=(1-a)*scalar_rows('GGA_X_PBE',rho)+scalar_rows('GGA_C_PBE',rho)
        check(components,scalar_rows('PBE0',rho),rtol=1e-8,atol=1e-8)
    H=N.eval_xc_eff(mf.xc,rho,deriv=2,xctype='GGA')[2]
    o,v=ao@O,ao@U
    T=o[:,:,:,None]*v[0,None,:,None,:]
    T[1:]+=o[0,None,:,:,None]*v[1:,:,None,:]
    T=T.reshape(4,len(rho[0]),size)
    weighted=np.einsum('xyg,ygp->xgp',H*grid.weights[sl],T)
    L+=T.reshape(-1,size).T@weighted.reshape(-1,size)
check(L,L.T,atol=1e-10)
print('kernel norm',np.linalg.norm(L))
```

```text
kernel norm 0.24680316827638948
```

## 4 · Work through the exchange permutations

For a perturbation on one spin, $`\delta K_{ai}=\sum_{pq}(ap|iq)\delta P_{pq}`$. Take $p=b,q=j$ in the forward block to get $(ab|ij)$. Taking $p=j,q=b$ gives $(aj|ib)$ for the backward block. The Coulomb and semilocal responses are identical for the two directions because the spatial transition products commute. With chemists' integrals,

```math
A_{ia,jb}=\Delta_{ia}\delta_{ij}\delta_{ab}+2(ia|jb)+2L_{ia,jb}-a_x(ij|ab),
```

```math
B_{ia,jb}=2(ia|jb)+2L_{ia,jb}-a_x(ib|ja).
```

The symbol $`a_x`$ is the hybrid fraction. The repeated orbital label $a$ denotes a virtual index. Use uncompressed integrals so that reshape does not assume the wrong symmetry packing.

```python
J=ao2mo.general(mol,[O,U,O,U],compact=False).reshape(no,nv,no,nv)
Ka=ao2mo.general(mol,[O,O,U,U],compact=False).reshape(no,no,nv,nv)
Ka=Ka.transpose(0,2,1,3).reshape(size,size)
Kb=J.transpose(0,3,2,1).reshape(size,size)
J=J.reshape(size,size)
A=np.diag(gap.ravel())+2*(J+L)-a*Ka
B=2*(J+L)-a*Kb
check(A,A.T,atol=1e-10)
check(B,B.T,atol=1e-10)
print('norms of J, Ka, Kb',*[np.linalg.norm(t) for t in [J,Ka,Kb]])
```

```text
norms of J, Ka, Kb 0.9590669271630916 7.360041945813148 0.9590669271630916
```

## 5 · Check both matrices and a single transition

Each diagonal element of $A$ gives a single-pair estimate before configuration mixing. Compare the lowest orbital gap with its diagonal estimate. The full eigenproblem can redistribute strength and change root ordering. Neither quantity alone predicts absorption brightness.

```python
Ar,Br=mf.TDDFT().get_ab()
for actual,ref in [(A,Ar),(B,Br)]:
    ref=ref.reshape(size,size)
    print('matrix error',abs(actual-ref).max())
    check(actual,ref,atol=3e-8)
i=gap.argmin()
print('gap, Hartree, semilocal, exchange, sum (eV)')
print(eV*np.array([gap.ravel()[i],2*J[i,i],2*L[i,i],-a*Ka[i,i],A[i,i]]))
```

```text
matrix error 3.552713678800501e-15
matrix error 1.5751289161869408e-15
gap, Hartree, semilocal, exchange, sum (eV)
[ 6.4886012  0.6643552 -0.2878104 -2.7743353  4.0908106]
```

## 6 · Solve TDA and inspect a natural transition pair

TDA sets the backward coupling to zero. Diagonalize $A$ and normalize the spin-adapted amplitudes to one. Reshape the lowest eigenvector into an occupied by virtual matrix $X$. A singular value decomposition $`X=U_h s U_e^T`$ constructs optimal paired hole and particle orbitals. The squared singular values sum to one. This is independent of sign choices for the input orbitals.

```python
et,xt=eigh(A)
hole,s,particleT=np.linalg.svd(xt[:,0].reshape(no,nv),full_matrices=False)
h=O@hole[:,0]
p=U@particleT[0]
S=mf.get_ovlp()
check([h@S@h,p@S@p,h@S@p],[1,1,0],atol=1e-10)
check(s@s,1)
print('TDA roots (eV)',et[:6]*eV,'leading pair weights',s[:4]**2)
```

```text
TDA roots (eV) [4.019007  7.1761035 7.8980102 8.1683217 8.6192399 9.2166857] leading pair weights [0.9997319 0.0001546 0.0000545 0.0000473]
```

## 7 · Solve the full equation using positive square roots

With $P=X+Y$, $Q=X-Y$, addition and subtraction give $`(A+B)P=\Omega Q`$ and $`(A-B)Q=\Omega P`$. Let $R=(A-B)^{1/2}$. Substituting $`P=Rz/\sqrt{\Omega}`$ yields a real symmetric eigenproblem,

```math
R(A+B)Rz=\Omega^2 z,\qquad
Q=\sqrt{\Omega}\,R^{-1}z.
```

For unit $z$, $P^TQ=1$, equivalent to $X^TX-Y^TY=1$. Check stability before taking square roots. Clipping negative eigenvalues would conceal a physical or numerical problem. The dense construction allows hybrid exchange, where $A-B$ is generally not diagonal.

```python
d,W=eigh(A-B)
print('lowest eigenvalues of A−B and A+B',d[0],np.linalg.eigvalsh(A+B)[0])
assert d[0]>0
R=(W*np.sqrt(d))@W.T
sq,z=eigh(R@(A+B)@R)
assert sq.min()>0
omega=np.sqrt(sq)
P=R@z/np.sqrt(omega)
Q=np.linalg.solve(R,z)*np.sqrt(omega)
X,Y=(P+Q)/2,(P-Q)/2
check(X.T@X-Y.T@Y,np.eye(size),atol=1e-9)
check(A@X+B@Y,X*omega,atol=1e-9)
check(B@X+A@Y,-Y*omega,atol=1e-9)
print('TDDFT roots (eV)',omega[:6]*eV,'backward norms',np.linalg.norm(Y[:,:6],axis=0))
```

```text
lowest eigenvalues of A−B and A+B 0.13572691437752302 0.15825806235914686
TDDFT roots (eV) [3.9934702 7.1703261 7.8924424 8.1574112 8.6187542 9.1384391] backward norms [0.0437683 0.0140574 0.0123177 0.0183162 0.0043386 0.0465646]
```

## 8 · Transition dipoles and oscillator strengths

For a singlet the normalized alpha and beta channels add with the factor $`\sqrt2`$. A real, symmetric electric dipole operator couples to $X+Y$. In the length gauge, up to a common sign for electron charge,

```math
d_{xk}=\sqrt2\sum_{ia}\langle i|r_x|a\rangle P_{ia,k},\qquad
f_k=\tfrac23\Omega_k\sum_x|d_{xk}|^2 .
```

Use hartree here. Converting to eV before calculating the strength would multiply every intensity by roughly 27. A global eigenvector sign reverses the transition vector while leaving $f$ invariant.

```python
r=mol.intor_symmetric('int1e_r',comp=3)
dip=(O.T@r@U).reshape(3,size)
def intensity(energy,amplitudes):
    mu=np.sqrt(2)*dip@amplitudes
    return mu,2/3*energy*(mu*mu).sum(0)
mu,osc=intensity(omega,P)
mut,ft=intensity(et,xt)
print('root    TDA/eV    full/eV   f(TDA)     f(full)     strongest axis')
for k in range(8):
    axis='xyz'[abs(mu[:,k]).argmax()] if osc[k]>1e-8 else 'dark'
    print(f'{k+1:3}  {et[k]*eV:9.4f} {omega[k]*eV:9.4f} {ft[k]:10.6f} {osc[k]:10.6f}  {axis}')
```

```text
root    TDA/eV    full/eV   f(TDA)     f(full)     strongest axis
  1     4.0190    3.9935   0.000000   0.000000  dark
  2     7.1761    7.1703   0.032655   0.030512  y
  3     7.8980    7.8924   0.029941   0.028723  y
  4     8.1683    8.1574   0.055209   0.050645  z
  5     8.6192    8.6188   0.000000   0.000000  dark
  6     9.2167    9.1384   0.001218   0.000685  x
  7    10.1077    9.6529   0.180314   0.159358  z
  8    10.2861   10.2776   0.000000   0.000000  dark
```

## 9 · Compare with the iterative PySCF solvers

PySCF's restricted spatial amplitudes carry half the spin-adapted squared norm. Its dipole contraction therefore uses a factor of two. Compare sign-independent quantities. For degenerate roots one should compare summed oscillator strengths over a subspace. The selected low roots in this geometry are resolved. Start with 16 trial vectors for six requested roots. Section 13 explains this choice.

**When the iterative solver stalls.** Some numerical environments return six unconverged full-response roots for this example. Discard those vectors. For this small molecule we can afford a second iterative route using the PySCF blocks from section 5. For the response matrix

```math
M=\left(\begin{smallmatrix}A&B\\-B&-A\end{smallmatrix}\right),
```

shift-invert at zero turns $`Mv=\omega v`$ into $`M^{-1}v=\omega^{-1}v`$. A linear solve applies the inverse. The largest magnitudes select low-energy pairs of opposite sign. We request one extra pair, select the six smallest positive real roots and normalize each to $X^TX-Y^TY=1/2$.

This retry requires a stable reference and explicit matrices. It is expensive for large molecules. For either route, apply PySCF's independent matrix-free operator to every returned vector and require a residual below $10^{-7}$ hartree. Also compare the energies and oscillator strengths to the dense solution in sections 7–8. A missing root, a failed retry or a failed residual check stops the calculation.

```python
from scipy.sparse.linalg import eigs

def shift_invert_roots(ar,br,count):
    # Use PySCF's own AO-to-MO response blocks, independently of our A and B.
    ar,br=ar.reshape(size,size),br.reshape(size,size)
    matrix=np.block([[ar,br],[-br,-ar]])
    seed=np.random.default_rng(8).normal(size=2*size)
    w,v=eigs(matrix,k=2*count+2,sigma=0.,which='LM',v0=seed,tol=1e-11)
    assert np.max(abs(w.imag))<1e-8
    idx=np.flatnonzero(w.real>1e-8)
    idx=idx[np.argsort(w.real[idx])][:count]
    assert len(idx)==count
    x,y=v[:,idx].T.real.reshape(count,2,size).transpose(1,0,2)
    metric=(x*x-y*y).sum(axis=1)
    assert np.all(metric>0)
    scale=np.sqrt(.5/metric)[:,None]
    return w.real[idx],list(zip((scale*x).reshape(count,no,nv),
                                (scale*y).reshape(count,no,nv)))

for full,td,energies,strengths in [(False,mf.TDA(),et,ft),(True,mf.TDDFT(),omega,osc)]:
    td.nstates=6
    td.conv_tol=1e-7
    td.max_cycle=120
    td.kernel(x0=td.get_init_guess(mf,nstates=16))
    print('PySCF convergence',td.converged)
    if full and not np.all(td.converged):
        print('Discarding unconverged roots. Retrying with shift-invert.')
        roots,pairs=shift_invert_roots(Ar,Br,td.nstates)
    else:
        assert np.all(td.converged)
        roots,pairs=td.e,td.xy
    assert len(pairs)==len(roots)==6
    # Validate every root with PySCF's matrix-free operation, including retries.
    vectors=[]
    for x,y in pairs:
        check((x*x).sum()-np.sum(np.asarray(y)**2),.5,atol=1e-7)
        vectors.append(np.r_[x.ravel(),y.ravel()] if full else x.ravel())
    vectors=np.asarray(vectors)
    action,_=td.gen_vind(mf)
    residual=np.linalg.norm(action(vectors)-roots[:,None]*vectors,axis=1)
    print('maximum residual (Eh)',residual.max())
    assert np.all(residual<td.conv_tol)
    libf=td.oscillator_strength(e=roots,xy=pairs,gauge='length')
    print(type(td).__name__,'max errors in Eh and f',
          abs(roots-energies[:6]).max(),abs(libf-strengths[:6]).max())
    check(roots,energies[:6],atol=2e-6)
    check(libf,strengths[:6],atol=2e-5)
```

```text
PySCF convergence [ True  True  True  True  True  True]
maximum residual (Eh) 4.124841540892788e-08
TDA max errors in Eh and f 3.6637359812630166e-15 9.41393282771763e-11
```

```text
PySCF convergence [ True  True  True  True  True  True]
maximum residual (Eh) 5.98817833744045e-08
TDDFT max errors in Eh and f 1.228739332503892e-13 9.812289869515212e-14
```

## 10 · Close the loop to static response

By completeness of the $z$ vectors, $`P\Omega^{-1}P^T=(A+B)^{-1}`$ with $`\Omega`$ now a diagonal matrix of excitation energies. Consequently the sum over all roots and the static linear solve must agree in this basis.

```math
\alpha_{xy}(0)=2\sum_k\frac{d_{xk}d_{yk}}{\Omega_k}
=4[\mathbf d_{\rm MO}(A+B)^{-1}\mathbf d_{\rm MO}^T]_{xy}.
```

A low-lying dark root can be important in electronic structure while contributing almost nothing here. Truncate at six states and quantify exactly what the spectral plot omits.

```python
static=4*dip@np.linalg.solve(A+B,dip.T)
spectral=2*(mu/omega)@mu.T
few=2*(mu[:,:6]/omega[:6])@mu[:,:6].T
check(static,spectral,atol=1e-8)
print('full static tensor in bohr³')
print(static)
print('fraction captured by six states',np.diag(few)/np.diag(static))
```

```text
full static tensor in bohr³
[[ 8.7148114  0.         0.       ]
 [ 0.        15.0908927 -0.       ]
 [ 0.        -0.        20.9677971]]
fraction captured by six states [0.0020921 0.1552336 0.0806307]
```

## 11 · Plot a spectrum without inventing a lifetime

Replace each stick by a unit-area Gaussian in eV. Keep its width fixed across both calculations. The area under an isolated band equals the oscillator strength. Broadening is illustrative and does not include vibrations, solvent or finite-temperature effects. The right panel ranks states by excitation energy and tracks the cumulative static response.

```python
E=np.linspace(2.5,12,950)
def broaden(roots,weights,width=.11):
    x=(E[:,None]-roots[None,:]*eV)/width
    return np.exp(-.5*x*x)@weights/(np.sqrt(2*np.pi)*width)
fig,ax=plt.subplots(1,2,figsize=(11,3.6),layout='constrained')
for en,wt,label in [(et,ft,'TDA'),(omega,osc,'TDDFT')]:
    ax[0].plot(E,broaden(en,wt),label=label)
ax[0].set(xlabel='Vertical energy (eV)',ylabel='Strength / eV',title='Formaldehyde · PBE0')
ax[0].legend()
fraction=np.cumsum(2*mu**2/omega,axis=1)/np.diag(static)[:,None]
for y,l in zip(fraction,'xyz'):
    ax[1].semilogx(np.arange(1,size+1),y,label=l)
ax[1].set(xlabel='Roots included',ylabel='Fraction of static response',ylim=(-.02,1.05))
ax[1].legend()
show(fig)
```

![Vertical singlet excitations of formaldehyde in TDA and full TDDFT](figures/08-tddft-1.png)

## 12 · A symmetry test on the leading TDA pair

Reflect the $x$ and $y$ coordinates independently. The products of the hole and particle reflection signs give the transition symmetry for a dominant nondegenerate pair. For the dipole integral to survive, multiplying by the chosen coordinate must make the integrand even under both reflections. A product odd under each reflection has no matching Cartesian dipole component.

```python
coords=grid.coords
def parity(axis):
    flipped=coords.copy()
    flipped[:,axis]*=-1
    val=ni.eval_ao(mol,coords)@np.column_stack([h,p])
    rev=ni.eval_ao(mol,flipped)@np.column_stack([h,p])
    signs=grid.weights@(val*rev)
    return signs,signs.prod()
for k in [0,1]:
    print('reflect','xy'[k],parity(k))
print('lowest TDA transition vector',mut[:,0])
```

```text
reflect x (array([ 0.9999991, -0.9999983]), -0.999997448677299)
reflect y (array([-0.9999991,  0.9999983]), -0.9999974486773001)
lowest TDA transition vector [-0. -0.  0.]
```

## 13 · Diagnose a converged but incomplete root list

Iterative diagonalization starts from a small trial space. Suppose the matrix and preconditioner respect a reflection and all initial guesses belong to only some symmetry sectors. Matrix applications and residual corrections can remain in that subspace. Every returned vector may have a small residual even though another sector contains a lower eigenvalue.

In the saved run the six default TDA guesses missed the sixth-lowest root, returning the seventh in its place. This can depend on the build, orbital ordering and numerical noise. Repeat the narrow calculation as a diagnostic. The accuracy checks in section 9 deliberately use a wider initial set. Compute overlaps with all dense eigenvectors to identify the states independent of their signs.

```python
small=mf.TDA()
small.nstates=6
small.conv_tol=1e-7
small.max_cycle=120
small.kernel()
print('returned  dense match   overlap²     residual   converged')
for j,((tx,_),energy) in enumerate(zip(small.xy,small.e)):
    t=tx.ravel()/np.linalg.norm(tx)
    weights=(xt.T@t)**2
    print(f'{j+1:5} {weights.argmax()+1:10} {weights.max():12.7f}'
          f' {np.linalg.norm(A@t-energy*t):12.2e}   {small.converged[j]}')
```

```text
returned  dense match   overlap²     residual   converged
    1          1    1.0000000     1.93e-15   True
    2          2    1.0000000     1.03e-08   True
    3          3    1.0000000     2.31e-09   True
    4          4    1.0000000     5.87e-08   True
    5          5    1.0000000     7.52e-15   True
    6          7    1.0000000     4.94e-08   True
```

Measure how much of each exact TDA vector the initial orbital guesses already span. Projection into the starting subspace need not be large for convergence. A near-zero overlap is a reason to inspect symmetry. A strictly zero overlap with a single eigenvector alone need not prove that a preconditioned iteration will never reach it.

```python
for number in (6,16):
    starts=small.get_init_guess(mf,nstates=number)
    basis=np.linalg.qr(starts.T,mode='reduced')[0]
    proj=(basis.T@xt[:,:8])**2
    print('initial dimension',len(starts),'projections',proj.sum(0))
```

```text
initial dimension 6 projections [0.9966577 0.9975799 0.9955493 0.9948081 0.9977007 0.        0.787265
 0.0015049]
initial dimension 16 projections [0.9978837 0.9980964 0.9957502 0.9973602 0.9978764 0.9866477 0.9260521
 0.9881875]
```

## 14 · Build the spin-triplet channel from a polarized kernel

For the spin-conserving triplet fluctuation, the alpha and beta first-order densities have opposite signs. The total charge perturbation vanishes, eliminating the direct Coulomb response. The same-spin exchange variation remains. At the unpolarized reference define the spin-resolved Cartesian Hessian $`H_{st}`$ by differentiating with respect to $`R_s=(n_s,\nabla n_s)`$. The alpha potential responds as

```math
\delta V_a^{S}\propto (H_{aa}+H_{ab})\delta R_a,\qquad
\delta V_a^{T}\propto (H_{aa}-H_{ab})\delta R_a .
```

For a common variation of total density $`\delta R_a=\delta R/2`$. Thus $`H_{aa}+H_{ab}=2H`$ for the unpolarized $H$ used earlier. Verify that relation after projection. It fixes the triplet normalization without introducing another factor of two.

```python
spin_sum=np.zeros_like(L)
spin_diff=np.zeros_like(L)
for j in range(0,len(grid.weights),384):
    sl=slice(j,j+384)
    ao=ni.eval_ao(mol,grid.coords[sl],deriv=1)
    r0=ni.eval_rho(mol,ao,D,xctype='GGA')
    spin_rho=np.stack([r0/2,r0/2])
    hh=N.eval_xc_eff(mf.xc,spin_rho,spin=1,deriv=2,xctype='GGA')[2]
    o,v=ao@O,ao@U
    T=o[:,:,:,None]*v[0,None,:,None,:]
    T[1:]+=o[0,None,:,:,None]*v[1:,:,None,:]
    T=T.reshape(4,len(r0[0]),size)
    for sign,store in [(1,spin_sum),(-1,spin_diff)]:
        hspin=hh[0,:,0]+sign*hh[0,:,1]
        temp=np.einsum('xyg,ygp->xgp',hspin*grid.weights[sl],T)
        store+=T.reshape(-1,size).T@temp.reshape(-1,size)
print('polarized tensor axes',hh.shape,'charge kernel error',abs(spin_sum-2*L).max())
check(spin_sum,2*L,atol=2e-8)
```

```text
polarized tensor axes (2, 4, 2, 4, 136) charge kernel error 1.0408340855860843e-17
```

## 15 · Distinguish two causes of darkness

The triplet blocks in this convention are $`A_T=\Delta+L_T-a_xK_A`$ and $`B_T=L_T-a_xK_B`$. Form both. For a spin-independent electric operator the two opposite spin amplitudes cancel. This selection rule is distinct from the spatial symmetry of the lowest singlet. Real spin–orbit coupling can mix spin states, which the present nonrelativistic calculation excludes.

```python
AT=np.diag(gap.ravel())+spin_diff-a*Ka
BT=spin_diff-a*Kb
triplet=mf.TDDFT()
triplet.singlet=False
at,bt=triplet.get_ab()
check(AT,at.reshape(size,size),atol=2e-8)
check(BT,bt.reshape(size,size),atol=2e-8)
dT,wt=eigh(AT-BT)
assert dT.min()>0
rt=(wt*np.sqrt(dT))@wt.T
sqT=np.linalg.eigvalsh(rt@(AT+BT)@rt)
assert sqT.min()>0
print('lowest triplet roots (eV)',np.sqrt(sqT[:6])*eV)
print('lowest singlet minus lowest triplet (eV)',(omega[0]-np.sqrt(sqT[0]))*eV)
```

```text
lowest triplet roots (eV) [3.2324398 5.2410594 6.9213215 7.6960579 7.8568937 7.9329625]
lowest singlet minus lowest triplet (eV) 0.7610303549796649
```

The last line compares the lowest state in each sector. Calling their difference a splitting of one orbital configuration requires checking the character of both states. Root numbers alone do not establish that correspondence. The reference stability tests here concern the sampled response channels in this finite basis.

## 16 · Read the response implementation

Trace the [PBE0 mixture](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/hyb_gga_xc_pbeh.c), [Libxc GGA derivative driver](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/work_gga.c), [PySCF matrix construction](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/tdscf/rhf.py#L137), [iterative matrix action](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/tdscf/rhf.py#L1090) and [oscillator strengths](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/tdscf/rhf.py#L662). Full diagonalization here is a diagnostic. The iterative solver avoids storing the dense matrices when only a few roots are needed.

```python
from pyscf.tdscf import rhf
for func in [rhf.get_ab,rhf.gen_tdhf_operation,rhf.oscillator_strength]:
    print(func.__name__,inspect.getsourcelines(func)[1])
print(xc.xc_reference('PBE0'))
```

```text
get_ab 137
gen_tdhf_operation 1090
oscillator_strength 662
['C. Adamo and V. Barone,  J. Chem. Phys. 110, 6158 (1999)', 'M. Ernzerhof and G. E. Scuseria,  J. Chem. Phys. 110, 5029 (1999)']
```

**Worked extension.** For a pure GGA set the exchange fraction to zero in the matrix formulas and recompute the reference orbitals for that GGA. The local and Coulomb contributions cancel in $A-B$, leaving the diagonal gap matrix. The square-root transformation then requires only elementwise scaling. For PBE0 the difference of the exchange permutations prevents this shortcut.

[Runge and Gross (1984)](https://doi.org/10.1103/PhysRevLett.52.997) establishes time-dependent density theory. [Bauernschmitt and Ahlrichs (1996)](https://doi.org/10.1016/0009-2614%2896%2900440-X) treats adiabatic response and [Hirata and Head-Gordon (1999)](https://doi.org/10.1016/S0009-2614%2899%2901149-5) discusses TDA. See [Martin (2003)](https://doi.org/10.1063/1.1558471) for natural transition orbitals. Compare [PBE0](https://doi.org/10.1063/1.478522) with the [PySCF TDDFT guide](https://pyscf.org/user/tddft.html).

[Continue to 09 · Design, fit and test a GGA](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-functional-design.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
