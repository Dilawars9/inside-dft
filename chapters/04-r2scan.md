# 04 · Inside a meta-GGA with r²SCAN

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-r2scan.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-r2scan.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-r2scan.ipynb)

**How can two regions with identical density and gradient receive different exchange energies?** A meta-GGA can sense orbital structure through the positive kinetic energy density. Build the r²SCAN exchange enhancement in NumPy and the full generalized Kohn–Sham matrix for water. Then measure what happens when a grid is refined with and without orbital relaxation.

**Suggested background** · Chapter 01, sections 3–5 and P05. Each part uses the variables constructed in earlier cells.

- 1–5 · From orbital gradients to the enhancement
- 6–10 · Generalized operator and quadrature
- 11–14 · Exchange derivatives and an SCF callback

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

## 1 · Construct a reference state

Use a bent molecule in a polarized basis. The oxygen core, the two bonds and the outer tails sample quite different regimes. Keep density pruning off so independent matrix constructions share the same points. The code asks Libxc for exchange and correlation separately by name.

```python
mol = gto.M(atom='O 0 0 0; H 0 .757 .586; H 0 -.757 .586',
            basis='cc-pvdz', verbose=0)
X, C = 'MGGA_X_R2SCAN', 'MGGA_C_R2SCAN'
recipe = X + ',' + C
def solve(level, dm=None):
    mf = dft.RKS(mol)
    mf.xc = recipe
    mf.grids.level = level
    mf.small_rho_cutoff = 0
    mf.conv_tol = 1e-11
    mf.kernel(dm0=dm)
    assert mf.converged
    return mf

mf = solve(2)
D = (mf.mo_coeff * mf.mo_occ) @ mf.mo_coeff.T
w = mf.grids.weights
print(xc.parse_xc(recipe), mf.e_tot, len(w))
check(D, mf.make_rdm1(), atol=1e-12)
```

```text
((0, 0, 0), ((497, 1), (498, 1))) -76.38138780913788 21952
```

## 2 · Three distinct contractions

Use the positive convention for the kinetic energy density. It depends on gradients of individual orbitals. Squaring the density gradient first would introduce cross terms between orbitals.

```math
n=\sum_i f_i\psi_i^2,\qquad
\nabla n=2\sum_i f_i\psi_i\nabla\psi_i,\qquad
\tau=\tfrac12\sum_i f_i|\nabla\psi_i|^2 .
```

Inserting the AO expansion gives $`\tau_g=\tfrac12\sum_k B_{kg} D B_{kg}^T`$, with $`B_{kg\mu}=\partial_k\chi_\mu(\mathbf r_g)`$. Integration by parts for decaying orbitals implies $`\int\tau=\mathrm{Tr}(DT)`$ for the kinetic integral matrix $T$. The local expression $`-\sum_i f_i\psi_i\nabla^2\psi_i/2`$ differs by $`-\nabla^2 n/4`$, even though the integrals coincide.

```python
ao = ni.eval_ao(mol, mf.grids.coords, deriv=1)
A, B = ao[0], ao[1:]
def ingredients(dm):
    n = ((A@dm)*A).sum(1)
    grad = 2*np.einsum('kgm,gm->kg', B, A@dm)
    tau = .5*((B@dm)*B).sum(axis=(0,2))
    return np.vstack([n, grad, tau])

R = ingredients(D)
n, q, tau = R[0], R[1:4], R[4]
sig = (q*q).sum(0)
check(tau, .5*((B@mf.mo_coeff)**2 * mf.mo_occ).sum((0,2)), atol=1e-10)
check(R, ni.eval_rho(mol,ao,D,xctype='MGGA',with_lapl=False),atol=2e-10)
T = mol.intor_symmetric('int1e_kin')
print(R.shape, 'electrons', w@n,'kinetic',w@tau, np.trace(D@T))
check(w@tau, np.trace(D@T), atol=3e-4)
```

```text
(5, 21952) electrons 9.999998855126831 kinetic 76.03095047750384 76.03093737724774
```

## 3 · Derive the iso-orbital indicator

Apply the Cauchy–Schwarz inequality to vectors with entries $`\sqrt{f_i}\psi_i`$ and $`\sqrt{f_i}\partial_k\psi_i`$, then sum over directions. This gives $`|\nabla n|^2\le 8n\tau`$. For one real spatial orbital the inequality saturates away from nodes. A uniform unpolarized gas fills a Fermi sphere and has mean kinetic energy $`3k_F^2/10`$ per particle.

```math
k_F=(3\pi^2n)^{1/3},\quad
\tau_W=\frac{\sigma}{8n},\quad \tau_U=\tfrac3{10} k_F^2 n,\quad
p=s^2=\frac{\sigma}{4k_F^2 n^2},\quad
\bar\alpha=\frac{\tau-\tau_W}{\tau_U+\eta\tau_W}.
```

The original SCAN ratio has only $`\tau_U`$ in the denominator. Adding $`\eta\tau_W`$ with $`\eta=10^{-3}`$ retains zero in the single-orbital limit and unity in the uniform limit. We mask the tail only when inspecting ratios, never in the production quadrature below.

```python
def descriptors(n, sig, t):
    k2 = (3*np.pi**2*n)**(2/3)
    tw, tu = sig/(8*n), .3*k2*n
    return sig/(4*k2*n*n), (t-tw)/(tu+.001*tw), tw, tu

mask = n>1e-5
p, alpha, tw, tu = descriptors(n[mask],sig[mask],tau[mask])
assert alpha.min()>-1e-8
print('alpha percentiles',np.percentile(alpha,[0,10,50,90,100]))
print('quadrature electrons per region',np.histogram(alpha,[-1,.5,1.5,np.inf],
                                                     weights=(w*n)[mask])[0])
```

```text
alpha percentiles [ 0.0013069  0.0524061  0.5385381  4.9053273 89.7554495]
quadrature electrons per region [5.1532733 3.7436723 1.1020381]
```

## 4 · Recover the switching polynomial

Write $`a=\bar\alpha`$. The interpolation switches between an iso-orbital enhancement $`h_0=1.174`$ and a slowly varying branch $`h_1`$. The middle piece is a seventh-degree polynomial with tabulated coefficients in ascending order in our code. Libxc's Maple list stores the reverse order.

```math
f(a)=\begin{cases}
\exp[-0.667a/(1-a)] & a\le0,\\[0pt]
\sum_{j=0}^7 c_j a^j & 0\lt a\le 2.5,\\[0pt]
-1.24\exp[0.8/(1-a)] & a\gt 2.5 .
\end{cases}
```

Evaluate each exponential only on its branch. A direct vectorized selection that evaluates both expressions around unity can overflow even when the singular branch is discarded.

```python
from numpy.polynomial import Polynomial
poly = Polynomial([1,-.667,-.4445555,-.663086601049,1.451297044490,
                   -.887998041597,.234528941479,-.023185843322])
def switch(a):
    a = np.asarray(a,dtype=float)
    y = np.empty_like(a)
    for m in [a<=0, (a>0)&(a<=2.5), a>2.5]:
        t = a[m]
        if not t.size: continue
        if t[0]<=0: y[m] = np.exp(-.667*t/(1-t))
        elif t[0]<=2.5: y[m] = poly(t)
        else: y[m] = -1.24*np.exp(.8/(1-t))
    return y

print('f(0), f(1), f(2.5)',switch([0,1,2.5]))
print('slope at uniform limit',poly.deriv()(1.))
```

```text
f(0), f(1), f(2.5) [ 1.         0.        -0.7274413]
slope at uniform limit -0.9353000875519994
```

## 5 · Why the gradient coefficient changes

Use $`h_1=1+k_1 x/(k_1+x)`$, $`k_1=0.065`$. The polynomial has a finite slope near unity. In a slowly varying density the interpolation therefore contributes to the second-order gradient term. The restored expression compensates that slope. In the exchange energy expansion after integration by parts the effective shift in $a$ is $`-C_n p`$. Expanding $`h_1+f(a)(h_0-h_1)`$ shows why the extra term in $x$ must cancel $`-C_n f'(1)(h_0-1)p`$.

```math
C_n=20/27+5\eta/3,\quad C_2=(h_0-1)f'(1),\qquad
x=p[10/81+C_nC_2\exp(-p^2/0.361^4)] .
```

The last factor $`g=1-\exp(-4.9479/p^{1/4})`$ suppresses the large-gradient limit. At zero gradient use its limiting value of one.

```math
F_x=[h_1+f(a)(h_0-h_1)]g,\qquad
\epsilon_x=-\tfrac34(3n/\pi)^{1/3}F_x .
```

```python
def enhancement(p,a):
    cn = 20/27+5*.001/3
    c2 = .174*poly.deriv()(1.)
    x = p*(10/81+cn*c2*np.exp(-p**2/.361**4))
    h1 = 1+.065*x/(.065+x)
    g = -np.expm1(-4.9479/np.maximum(p,1e-100)**.25)
    return (h1+switch(a)*(1.174-h1))*g

manual = -.75*(3*n[mask]/np.pi)**(1/3)*enhancement(p,alpha)
native = xc.eval_xc(X,R[:,mask],deriv=0)[0]
print('maximum exchange error',abs(manual-native).max())
check(manual,native,rtol=1e-9,atol=1e-10)
```

```text
maximum exchange error 6.994405055138486e-15
```

## 6 · A controlled change of orbital character

Hold the density and its gradient fixed at one representative point. Construct $`\tau=\tau_W+a(\tau_U+\eta\tau_W)`$. This probes the functional as a function of its independent inputs. A complete orbital variation would move all three inputs. The exchange derivative follows directly from the switch,

```math
e_\tau^x=-C_x n^{4/3} g (h_0-h_1)\frac{f'(a)}{\tau_U+\eta\tau_W}.
```

Differentiate the **volume** energy to test the last column of Libxc's derivative tuple. Compare with a GGA which has no access to the varied variable.

```python
k = np.argmin(abs(n[mask]-.15))
a = np.linspace(0,4,201)
probe = np.repeat(R[:,mask][:,[k]],len(a),axis=1)
probe[4] = tw[k]+a*(tu[k]+.001*tw[k])
ex, vx, *_ = xc.eval_xc(X,probe,deriv=1)
gga = xc.eval_xc('GGA_X_PBE',probe[:4],deriv=0)[0]
j = 35
def volume(step):
    rr=probe[:,j:j+1].copy()
    rr[-1]+=step
    return rr[0,0]*xc.eval_xc(X,rr,deriv=0)[0][0]
dt=1e-6
fd=(volume(dt)-volume(-dt))/(2*dt)
print('partial tau',vx[3][j],fd,'Laplacian field',vx[2])
check(fd,vx[3][j],atol=1e-8)
```

```text
partial tau 0.07797048363554629 0.0779704836390005 Laplacian field None
```

## 7 · From energy to a generalized Kohn–Sham operator

For a change of orbital $`\psi_i`$, the kinetic density changes by $`f_i\nabla\psi_i\cdot\nabla\delta\psi_i`$. Integration by parts and division by the factor $`2f_i`$ from normalization give the extra differential operator $`-\tfrac12\nabla\cdot(e_\tau\nabla)`$. Its AO matrix follows equivalently by differentiating with respect to $D$.

```math
V_{\mu\nu}=\sum_g w_g\left[
e_n A_\mu A_\nu+
2e_\sigma\mathbf q\cdot(\mathbf B_\mu A_\nu+A_\mu\mathbf B_\nu)
+\tfrac12 e_\tau\mathbf B_\mu\cdot\mathbf B_\nu\right]_g.
```

No derivative of $`e_\tau`$ is needed in this weak form. Keeping only the multiplicative GGA terms drops a genuine operator. The five-row input here omits the Laplacian. With a six-row representation $`\tau`$ would be the sixth row.

```python
eps, (vn,vs,vl,vt), *_ = xc.eval_xc(recipe,R,deriv=1)
cx = xc.eval_xc(C,R,deriv=0)[0]
check(eps,xc.eval_xc(X,R,deriv=0)[0]+cx,atol=1e-11)
L = A.T @ np.einsum('kg,kgm->gm',2*w*vs*q,B)
V0 = A.T @ ((w*vn)[:,None]*A) + L+L.T
Vt = sum(b.T @ ((.5*w*vt)[:,None]*b) for b in B)
V = V0+Vt
Exc = w @ (n*eps)
_,refE,refV = ni.NumInt().nr_rks(mol,mf.grids,recipe,D)
print('XC energy',Exc,'tau matrix norm',np.linalg.norm(Vt),
      'assembly error',abs(V-refV).max())
check(Exc,refE,atol=1e-9)
check(V,refV,atol=2e-9)
```

```text
XC energy -9.33190995844933 tau matrix norm 0.6951696920810462 assembly error 2.531308496145357e-14
```

## 8 · Differentiate an occupied–virtual rotation

The XC energy alone generally has a nonzero slope even at self-consistency. Choose the pair most sensitive to $`V_\tau`$ and rotate the doubly occupied column. The derivative of the density matrix is $2(uv^T+vu^T)$, so the slope is $4u^T V v$. At a stationary solution adding $h+J$ cancels this slope.

```python
O,U = mf.mo_coeff[:,mf.mo_occ>0], mf.mo_coeff[:,mf.mo_occ==0]
M = O.T @ Vt @ U
i,j = np.unravel_index(abs(M).argmax(),M.shape)
u,v=O[:,i],U[:,j]
def exc_angle(t):
    z=u*np.cos(t)+v*np.sin(t)
    r=ingredients(D+2*(np.outer(z,z)-np.outer(u,u)))
    return w @ (r[0]*xc.eval_xc(recipe,r,deriv=0)[0])

h=1e-4
fd=(exc_angle(h)-exc_angle(-h))/(2*h)
print('finite difference, full, omitted tau',fd,4*u@V@v,4*u@V0@v)
check(fd,4*u@V@v,atol=3e-7)
F=mf.get_hcore()+mf.get_j(dm=D)+V
print('total slope',4*u@F@v)
check(4*u@F@v,0,atol=2e-5)
```

```text
finite difference, full, omitted tau 1.2381674895856065 1.238167499190173 1.4242764844290698
total slope -8.626352854257391e-08
```

## 9 · Read a molecular line cut

Sample the molecular plane along a ray from O through one H. The orbital kinetic density contains information that the Weizsäcker expression discards. Where their difference is tiny the numerical ratio is especially sensitive to the denominator. The right panel keeps the GGA inputs fixed, eliminating that spatial confounder.

```python
s=np.linspace(-.4,4.8,380)
axis=mol.atom_coords()[1]
line=ni.eval_ao(mol,s[:,None]*axis/np.linalg.norm(axis),deriv=1)
rr=ni.eval_rho(mol,line,D,xctype='MGGA',with_lapl=False)
_,al,twl,_=descriptors(rr[0],(rr[1:4]**2).sum(0),rr[-1])
fig,ax=plt.subplots(1,3,figsize=(12,3.4),layout='constrained')
ax[0].semilogy(s,rr[-1],label='τ')
ax[0].semilogy(s,twl,label='τW',ls='--')
ax[0].set(xlabel='O–H ray (bohr)',ylabel='Kinetic density (a.u.)')
ax[0].legend()
ax[1].plot(s,al,color='teal')
ax[1].axhline(1,color='.5',ls=':')
ax[1].set(xlabel='O–H ray (bohr)',ylabel='Regularized α')
ax[2].plot(a,ex,label='r²SCAN')
ax[2].plot(a,gga,ls='--',label='PBE')
ax[2].set(xlabel='Regularized α at fixed n and ∇n',ylabel='Exchange per electron (Eh)')
ax[2].legend()
show(fig)
```

![Kinetic energy densities, iso-orbital indicator and r²SCAN interpolation](figures/04-r2scan-1.png)

## 10 · Separate quadrature from relaxation

Evaluate $`E_L[D_2]-E_2[D_2]`$ at each level $L$ before optimizing. Only the XC quadrature changes in this difference. The additional shift $`E_L[D_L]-E_L[D_2]`$ measures the lowering obtained by relaxing on that very grid. Both numbers refer to a fixed basis. Level 2 is a comparison point, with no assumption of exactness.

```python
print('level    points    fixed shift / μEh   relaxation / μEh')
for level in (0,1,2,3):
    m=mf if level==2 else solve(level,D)
    fixed=m.energy_tot(dm=D)
    print(f'{level:3} {len(m.grids.weights):10} {(fixed-mf.e_tot)*1e6:18.5f}'
          f' {(m.e_tot-fixed)*1e6:18.5f}')
    assert m.e_tot-fixed < 2e-8
```

```text
level    points    fixed shift / μEh   relaxation / μEh
  0       2328       -12685.58163         -136.99761
  1      10128          105.90727           -0.38997
  2      21952            0.00000            0.00000
```

```text
  3      33704           40.18603           -0.01788
```

## 11 · Implement the three r²SCAN exchange partials

So far the enhancement was reconstructed but we used native gradients for the full potential. Derive the remaining chain rule using independent variables $`n,\sigma,\tau`$. Let $`D_\alpha=\tau_U+\eta\tau_W`$ and $`a=(\tau-\tau_W)/D_\alpha`$. Differentiating the quotient at fixed values of the other two inputs gives

```math
a_n=\frac{(1+\eta a)\tau_W-5a\tau_U/3}{nD_\alpha},\quad
a_\sigma=-\frac{1+\eta a}{8nD_\alpha},\quad
a_\tau=\frac1{D_\alpha}.
```

In particular $`\tau`$ is an independent input here. Replacing it with its uniform-gas value before differentiating would force an incorrect $`a_n`$. For the switch $f$ use the derivative of the seventh-degree polynomial in the central interval and ordinary exponential derivatives elsewhere. For $`g(p)=1-\exp(-b p^{-1/4})`$,

```math
g'(p)=-\tfrac b4p^{-5/4}\exp(-b p^{-1/4}),\quad
h_1'(p)=\frac{k_1^2 x'(p)}{(k_1+x)^2}.
```

The sign of $g'$ is negative. The damping $g$ decreases at large $p$. Define $`H=h_1+f(h_0-h_1)`$, then $`F_p=g(1-f)h_1'+Hg'`$ and $`F_a=g f'(h_0-h_1)`$.

```python
def switch_prime(a):
    fp=np.empty_like(a)
    lo,hi=a<=0,a>2.5
    mid=~(lo|hi)
    y=switch(a)
    fp[lo]=-.667*y[lo]/(1-a[lo])**2
    fp[mid]=poly.deriv()(a[mid])
    fp[hi]=.8*y[hi]/(1-a[hi])**2
    return fp

def fx_partials(p,a):
    Cn=20/27+5*.001/3
    c=Cn*.174*poly.deriv()(1.)
    z=p**2/.361**4
    x=p*(10/81+c*np.exp(-z))
    xp=10/81+c*np.exp(-z)*(1-2*z)
    h1=1+.065*x/(.065+x)
    hp=(.065/(.065+x))**2*xp
    f=switch(a)
    H=h1+f*(1.174-h1)
    pp=np.maximum(p,1e-80)
    t=4.9479*pp**(-.25)
    g=-np.expm1(-t)
    gp=-np.exp(-t)*t/(4*pp)
    return H*g,(1-f)*hp*g+H*gp,g*switch_prime(a)*(1.174-h1)
```

## 12 · Transform to the Libxc representation

Put $`L=-C_x n^{4/3}`$. Since $`p_n=-8p/(3n)`$ and $`p_\sigma=1/(4k_F^2 n^2)`$,

```math
e_n=L[(4F-8p F_p)/(3n)+F_a a_n],\quad
e_\sigma=L[F_p p_\sigma+F_a a_\sigma],\quad
e_\tau=L F_a a_\tau.
```

Use the analytic $`p_\sigma`$ instead of $`p/\sigma`$ so the uniform limit does not evaluate $0/0$. Follow the exchange record's $10^{-11}$ density cutoff. We test absolute errors separately from scaled errors because $`e_\sigma`$ can be large in the tail.

```python
def exchange_rows(r):
    out=np.zeros((4,r.shape[1]))
    use=r[0]>=1e-11
    n=r[0,use]
    sig=(r[1:4,use]**2).sum(0)
    p,a,tw,tu=descriptors(n,sig,r[-1,use])
    denom=tu+.001*tw
    an=((1+.001*a)*tw-5*a*tu/3)/(n*denom)
    asig=-(1+.001*a)/(8*n*denom)
    ps=1/(4*(3*np.pi**2*n)**(2/3)*n**2)
    F,Fp,Fa=fx_partials(p,a)
    L=-.75*(3/np.pi)**(1/3)*n**(4/3)
    out[:,use]=[L*F/n,L*((4*F-8*p*Fp)/(3*n)+Fa*an),
                L*(Fp*ps+Fa*asig),L*Fa/denom]
    return out

def native_rows(r):
    ex,(dn,ds,_,dt),*_=xc.eval_xc(X,r)
    return np.vstack([ex,dn,ds,dt])
ours=exchange_rows(R[:,mask])
theirs=native_rows(R[:,mask])
check(ours,theirs,atol=2e-8,rtol=2e-8)
print('max errors divided by 1 + |ref|',np.max(abs(ours-theirs)/(1+abs(theirs)),axis=1))
```

```text
max errors divided by 1 + |ref| [0. 0. 0. 0.]
```

## 13 · Use the hand-coded exchange self-consistently

Return the three nonzero derivatives in the slots for density, sigma and kinetic density. The third slot is the missing Laplacian. The callback delegates only the correlation model to Libxc. A fresh starting density tests the potential away from the converged water density. Finally repeat the comparison on ethene, where the π bond samples a different distribution of orbital environments.

```python
def custom(code,rho,spin=0,relativity=0,deriv=1,omega=None,verbose=None):
    if spin or deriv>1: raise NotImplementedError('RKS energy and potential')
    ex,dn,ds,dt=exchange_rows(rho)
    ec,v,*_=xc.eval_xc(C,rho,deriv=deriv)
    parts=(dn+v[0],ds+v[1],None,dt+v[3]) if deriv else None
    return ex+ec,parts,None,None

ethylene=gto.M(atom='C -.667 0 0; C .667 0 0; H -1.23 .923 0; H -1.23 -.923 0;'
                    'H 1.23 .923 0; H 1.23 -.923 0',basis='6-31g*',verbose=0)
for m,level in [(mol,2),(ethylene,1)]:
    results=[]
    for hand in [False,True]:
        calc=dft.RKS(m)
        calc.xc=recipe
        calc.grids.level=level
        calc.small_rho_cutoff=0
        calc.conv_tol=1e-10
        if hand: calc.define_xc_(custom,xctype='MGGA')
        calc.kernel()
        assert calc.converged
        results.append(calc)
    libcalc,own=results
    d=libcalc.make_rdm1()
    print('electrons, energies, difference',m.nelectron,libcalc.e_tot,own.e_tot,
          own.e_tot-libcalc.e_tot)
    check(own.get_fock(dm=d),libcalc.get_fock(dm=d),atol=2e-7)
    check(own.e_tot,libcalc.e_tot,atol=2e-7,rtol=0)
```

```text
electrons, energies, difference 10 -76.38138780913717 -76.38138780913718 -1.4210854715202004e-14
```

```text
electrons, energies, difference 16 -78.52297050758746 -78.52297050758747 -1.4210854715202004e-14
```

An energy agreement after relaxation by itself could hide a missing derivative because energy is stationary with respect to small orbital errors. That is why the fixed-density Fock comparison and the earlier independent rotation slope are both retained. The implementation uses the analytic unpolarized interior expression. More general production implementations must also handle polarized inputs, density thresholds and higher derivatives consistently.

## 14 · Trace the kinetic channel

Look at [AO density evaluation](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L116) and [restricted quadrature](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L1074). Compare the [Libxc parameter record](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/mgga_x_r2scan.c), [polynomial](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/mgga_exc/mgga_x_rscan.mpl), [exchange algebra](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/mgga_exc/mgga_x_r2scan.mpl) and [correlation algebra](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/mgga_exc/mgga_c_r2scan.mpl). The hand implementation here covers exchange. The correlation and full matrix tests explicitly call Libxc for the correlation function.

```python
for f in [ni.eval_rho,ni.nr_rks]:
    lines,start=inspect.getsourcelines(f)
    print(f.__name__,[(start+i,line.strip()) for i,line in enumerate(lines)
                      if 'tau' in line.lower()][:5])
print(xc.xc_reference(X))
```

```text
eval_rho [(147, 'array where last two rows are \\nabla^2 rho and tau = 1/2(\\nabla f)^2'), (148, 'or (5,N) (with_lapl=False) where the last row is tau = 1/2(\\nabla f)^2'), (186, 'tau_idx = 5'), (189, 'tau_idx = 4'), (194, 'rho[tau_idx] = 0')]
nr_rks [(1166, 'wv[4] *= .5  # *.5 for 1/2 in tau'), (1170, '_tau_dot_sparse(ao, ao, wv[4], nbins, mask, pair_mask, ao_loc, out=v1[i])')]
['J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew, and J. Sun,  J. Phys. Chem. Lett. 11, 8208–8215 (2020)', 'J. W. Furness, A. D. Kaplan, J. Ning, J. P. Perdew, and J. Sun,  J. Phys. Chem. Lett. 11, 9248–9248 (2020)']
```

**Worked extension.** Under coordinate scaling $`\psi_\lambda(\mathbf r)=\lambda^{3/2}\psi(\lambda\mathbf r)`$, both $`\tau`$ and $`\tau_W`$ scale as $`\lambda^5`$, just like $`\tau_U`$. Both $p$ and $a$ remain unchanged at corresponding points. The volume exchange scales as $`\lambda^4`$, the volume element as $`\lambda^{-3}`$, and exchange therefore scales linearly.

Read [Sun, Ruzsinszky and Perdew (2015)](https://doi.org/10.1103/PhysRevLett.115.036402) for SCAN and [Furness et al. (2020)](https://doi.org/10.1021/acs.jpclett.0c02405) with its [correction](https://doi.org/10.1021/acs.jpclett.0c03077) for the restored expansion. The [open manuscript](https://arxiv.org/abs/2008.03374) includes the construction.

[Continue to 05 · Range separation and CAM-B3LYP](https://github.com/Dilawars9/inside-dft/blob/main/chapters/05-cam-b3lyp.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
