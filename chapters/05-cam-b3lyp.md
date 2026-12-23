# 05 · Range separation and CAM-B3LYP

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/05-cam-b3lyp.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/05-cam-b3lyp.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/05-cam-b3lyp.ipynb)

**How much exact exchange acts between two electrons a bond length apart?** For hydrogen fluoride build the CAM-B3LYP energy twice, once from a named functional and once from four Libxc components and two exchange operators. Inspect the integral tensor, differentiate an orbital rotation and separate parameter sensitivity from orbital relaxation.

**Suggested background** · Chapter 02, sections 6–10 and P03. Each part uses the variables constructed in earlier cells.

- 1–5 · Two conventions and the short-range model
- 6–11 · Integral tensors, Fock matrix and parameter scan
- 12–15 · Primitive integrals, stationary slopes and ionization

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

## 1 · Decode the three numbers before running SCF

Use $`\omega`$ in inverse bohr and the error function partition

```math
\frac1r=\frac{\mathrm{erfc}(\omega r)}r+\frac{\mathrm{erf}(\omega r)}r .
```

Write $`a_S`$ and $`a_L`$ for the exact exchange fractions at the two limits. Multiplication by the corresponding kernels gives a weight $`a_S+(a_L-a_S)\mathrm{erf}(\omega r)`$. The complementary coefficients in front of the model exchange must be $`1-a_S`$ and $`1-a_L`$. Correlation is a separate choice.

The Libxc wrapper returns $`(\omega,\alpha,\beta)`$ in a convention with $`a_L=\alpha`$ and $`a_S=\alpha+\beta`$. The NumInt helper instead supplies the already combined short-range fraction as its third entry.

```python
from scipy.special import erf
name = 'CAMB3LYP'
om, al, beta = xc.rsh_coeff(name)
aL, aS = al, al+beta
N = ni.NumInt()
print('Libxc',xc.rsh_coeff(name),'PySCF',N.rsh_and_hybrid_coeff(name))
check([om,aL,aS],[.33,.65,.19],atol=1e-12)
check(N.rsh_and_hybrid_coeff(name),[om,aL,aS])
def weight(r): return aS+(aL-aS)*erf(om*r)
print('weight at 0, 1, 2, 10 bohr',weight(np.array([0,1,2,10])))
```

```text
Libxc (0.33, 0.65, -0.46) PySCF (0.33, 0.65, 0.19)
weight at 0, 1, 2, 10 bohr [0.19      0.3552682 0.4887133 0.6499986]
```

## 2 · The molecular density

Use a polar molecule with compact fluorine core orbitals and more extended valence orbitals. The closed-shell density is spin summed, $`D=2C_oC_o^T`$. Keep the orbital basis and grid fixed in all parameter experiments.

```python
mol=gto.M(atom='F 0 0 0; H 0 0 .917',basis='cc-pvdz',verbose=0)
def model():
    m=dft.RKS(mol)
    m.xc=name
    m.grids.level=2
    m.small_rho_cutoff=0
    m.conv_tol=1e-11
    return m
mf=model().run()
assert mf.converged
O,U=mf.mo_coeff[:,mf.mo_occ>0],mf.mo_coeff[:,mf.mo_occ==0]
D=2*O@O.T
grid=mf.grids
w=grid.weights
ao=ni.eval_ao(mol,grid.coords,deriv=1)
rho=ni.eval_rho(mol,ao,D,xctype='GGA')
print('AO basis size',len(D),'trace',np.trace(D@mf.get_ovlp()),'grid',w@rho[0])
check(D,mf.make_rdm1(),atol=1e-12)
```

```text
AO basis size 19 trace 10.0 grid 9.99999927866153
```

## 3 · Derive the semilocal mixture

Write $`E_B`$ for full B88 exchange and $`E_S`$ for its short-range ITYH model. Algebraically the remaining long-range piece is $`E_B-E_S`$. Distributing the two complement coefficients yields

```math
E_x^{\rm sl}=(1-a_S)E_S+(1-a_L)(E_B-E_S)
=0.35E_B+0.46E_S.
```

Libxc ID 433 adds $`0.19E_c^{\rm VWN}+0.81E_c^{\rm LYP}`$. Check the actual VWN variant in its initialization routine. Using the local ingredient from the ID 402 example in chapter 02 without checking would change this definition.

```python
mix='0.35*GGA_X_B88+0.46*GGA_X_ITYH,0.19*LDA_C_VWN+0.81*GGA_C_LYP'
print(xc.parse_xc(name),xc.parse_xc(mix))
print('exact exchange metadata for components only',xc.rsh_coeff(mix))
```

```text
((0, 0, 0), ((433, 1),)) ((0, 0, 0), ((106, 0.35), (529, 0.46), (7, 0.19), (131, 0.81)))
exact exchange metadata for components only (0.2, 0.0, 0.0)
```

## 4 · Resolve the short-range exchange model

ITYH assigns an effective wave vector to the local B88 enhancement. Let $`\epsilon_B`$ be the unpolarized B88 exchange per electron. Equating its exchange strength with an effective Fermi scale gives $`k^2=-9\pi n/(4\epsilon_B)`$. When $`\epsilon_B=-3k_F/(4\pi)`$ and $`n=k_F^3/(3\pi^2)`$ this reduces to $`k^2=k_F^2`$.

Define $`a=\omega/(2k)`$, $`b=\exp[-1/(4a^2)]-1`$ and $c=2a^2b+1/2$. The spherical exchange-hole attenuation integral for this model gives

```math
\epsilon_S=\epsilon_B\left[1-\frac{8a}{3}
\left(\sqrt{\pi}\,\mathrm{erf}(1/(2a))+2a(b-c)\right)\right].
```

As $a$ tends to zero, the correction vanishes linearly and full B88 is recovered. For large $a$, the leading terms cancel. Test this direct expression on interior points to avoid loss of precision in the tail. Use Libxc's implementation for the full molecular quadrature.

```python
inside=rho[0]>1e-4
r=rho[:,inside]
eb=xc.eval_xc('GGA_X_B88',r,deriv=0)[0]
def ityh(omega):
    k=np.sqrt(-9*np.pi*r[0]/(4*eb))
    a=omega/(2*k)
    b=np.expm1(-1/(4*a*a))
    c=2*a*a*b+.5
    return eb*(1-8*a/3*(np.sqrt(np.pi)*erf(.5/a)+2*a*(b-c)))
for omega in [.1,om,.7]:
    ref=xc.eval_xc('GGA_X_ITYH',r,omega=omega,deriv=0)[0]
    print(omega,abs(ityh(omega)-ref).max())
    check(ityh(omega),ref,atol=1e-10)
```

```text
0.1 3.552713678800501e-15
0.33 3.552713678800501e-15
0.7 2.6645352591003757e-15
```

## 5 · Check energy and first derivatives

The energy weights apply also to derivatives at fixed $`\omega`$. Supply the same screening parameter to the standalone ITYH component. Its default need not equal the one inside CAM-B3LYP. Compare $`e_n`$ and $`e_\sigma`$, which determine the AO variation, as well as the integrated semilocal energy.

```python
def rows(code,r,omega):
    e,v,*_=xc.eval_xc(code,r,omega=omega,deriv=1)
    return np.vstack([e,*v])
for omega in [.2,om,.5]:
    diff=rows(name,r,omega)-rows(mix,r,omega)
    print('max discrepancies',omega,abs(diff).max(1))
    check(rows(name,r,omega),rows(mix,r,omega),atol=2e-8,rtol=1e-8)
Esl=w@(rho[0]*rows(mix,rho,om)[0])
_,Eref,Vsl=N.nr_rks(mol,grid,name,D)
check(Esl,Eref,atol=2e-10)
print('semilocal energy',Esl)
```

```text
max discrepancies 0.2 [0. 0. 0.]
max discrepancies 0.33 [0. 0. 0.]
max discrepancies 0.5 [0. 0. 0.]
semilocal energy -8.048079632345832
```

## 6 · Replace the electron interaction inside an integral

For a kernel $u$ define the two-electron integral in chemists' notation.

```math
(\mu\lambda|\nu\eta)_u=\iint
\chi_\mu(1)\chi_\lambda(1)u(r_{12})\chi_\nu(2)\chi_\eta(2)
\,d^3r_1\,d^3r_2 .
```

Exchange and Hartree contract different pairs of indices.

```math
K^u_{\mu\nu}=\sum_{\lambda\eta}D_{\lambda\eta}(\mu\lambda|\nu\eta)_u,\quad
J_{\mu\nu}=\sum_{\lambda\eta}D_{\lambda\eta}(\mu\nu|\lambda\eta)_{1/r}.
```

The molecular context uses a positive value for erf and a negative value for erfc. Zero selects the ordinary Coulomb integral. The context restores the original operator on exit. Explicit four-index storage costs $`8N_{\rm AO}^4`$ bytes in double precision. Use direct builds for larger molecules.

```python
def eri(omega):
    with mol.with_range_coulomb(omega):
        return mol.intor('int2e',aosym='s1')
full,lr,sr = eri(0),eri(om),eri(-om)
print('tensor',full.shape,full.nbytes/1e6,'MB, partition error',abs(full-lr-sr).max())
check(lr+sr,full,atol=2e-12)
def K(tensor,dm):
    return np.einsum('mlne,le->mn',tensor,dm)
J=np.einsum('mnle,le->mn',full,D)
Ks,Kl=K(sr,D),K(lr,D)
check(Kl,mf.get_k(dm=D,omega=om),atol=1e-10)
check(Ks,mf.get_k(dm=D,omega=-om),atol=1e-10)
check(J,mf.get_j(dm=D),atol=1e-10)
```

```text
tensor (19, 19, 19, 19) 1.042568 MB, partition error 1.6930901125533637e-13
```

## 7 · Energy and matrix use different prefactors

Each spin block has density $D/2$. Add the two exchange energies, each with its pair factor of $-1/2$. The result is $-1/4$ times a spin-summed trace. Since the exchange map is linear and self-adjoint under this trace, its variation generates two equal terms.

```math
K_m=a_SK^S+a_LK^L=a_SK+(a_L-a_S)K^L,\quad
E_x^{\rm HF,m}=-\tfrac14\mathrm{Tr}(D K_m),\quad
V_x^{\rm HF,m}=-K_m/2.
```

Use the ordinary Hartree matrix for all electron pairs. The separation above modifies only the exchange part of the two-electron operator used here.

```python
Km=aS*Ks+aL*Kl
check(Km,aS*K(full,D)+(aL-aS)*Kl,atol=1e-11)
h=mf.get_hcore()
F=h+J+Vsl-.5*Km
Ex=-.25*np.trace(D@Km)
E=mol.energy_nuc()+np.trace(D@(h+.5*J))+Esl+Ex
check(F,mf.get_fock(dm=D),atol=2e-9)
check(E,mf.e_tot,atol=2e-9,rtol=0)
print('weighted exact exchange, total',Ex,E)
print('orbital     short contribution      long contribution')
for i,u in enumerate(O.T):
    print(f'{i:4} {-aS*(u@Ks@u)/2:24.8f} {-aL*(u@Kl@u)/2:21.8f}')
```

```text
weighted exact exchange, total -2.79792959649901 -100.4093587069205
orbital     short contribution      long contribution
   0              -0.98251985           -0.24144486
   1              -0.20459970           -0.23691109
   2              -0.14433285           -0.22052037
   3              -0.15974977           -0.22405067
   4              -0.15974977           -0.22405067
```

## 8 · An independent check of the nonlocal derivative

For $`D(\theta)=D+2[zz^T-uu^T]`$ and $`z=u\cos\theta+v\sin\theta`$, the derivative of the weighted exchange is $`-2u^TK_m v`$. Vary both occurrences of the density. Holding $`K_m`$ fixed would lose half this answer.

```python
P=O.T@Km@U
i,j=np.unravel_index(abs(P).argmax(),P.shape)
u,v=O[:,i],U[:,j]
def exact(theta):
    z=u*np.cos(theta)+v*np.sin(theta)
    d=D+2*(np.outer(z,z)-np.outer(u,u))
    return -.25*np.trace(d@K(aS*sr+aL*lr,d))
for t in [.01,.001,.0001]:
    slope=(exact(t)-exact(-t))/(2*t)
    print(t,slope,slope+2*P[i,j])
check(slope,-2*P[i,j],atol=1e-7)
```

```text
0.01 -0.3257366494640035 5.551052332380957e-05
0.001 -0.32579160484513814 5.551421891625274e-07
0.0001 -0.32579215443639953 5.550927772990377e-09
```

## 9 · Run the reconstructed hybrid

A Python callback supplies only the semilocal energy and its partial derivatives. The hybrid metadata directs PySCF to build the extra exchange. Declare exactly the derivative orders the callback supports. The explicit parameter is captured in the closure, so the same number enters both halves of each calculation.

```python
def custom(screen):
    def semilocal(code,rho,spin=0,relativity=0,deriv=1,omega=None,verbose=None):
        if spin or deriv>1: raise NotImplementedError('RKS energy and potential only')
        return xc.eval_xc(mix,rho,deriv=deriv,omega=screen)
    m=model()
    m.define_xc_(semilocal,'GGA',hyb=aS,rsh=(screen,aL,aS-aL))
    return m
rebuilt=custom(om).run(dm0=D)
assert rebuilt.converged
print('SCF energy difference',rebuilt.e_tot-mf.e_tot)
check(rebuilt.e_tot,mf.e_tot,atol=1e-8,rtol=0)
check(rebuilt.get_fock(dm=D),F,atol=1e-8)
```

```text
SCF energy difference 2.842170943040401e-14
```

## 10 · Vary the range and isolate the two mechanisms

At fixed density, increasing $`\omega`$ shifts more of the exact exchange to the long-range weight. It also reduces the ITYH complement. The total changes by the sum. For each new model compute the energy on the original $D$ before relaxing the orbitals. Values at $`\omega\ne0.33`$ describe a deliberate modification of CAM-B3LYP.

```python
scan=np.array([.12,.22,.33,.45,.6])
data=[]
for x in scan:
    m=custom(float(x))
    m.grids.build()
    fixed=m.energy_tot(dm=D)
    m.kernel(dm0=D)
    assert m.converged
    km=aS*K(full,D)+(aL-aS)*mf.get_k(dm=D,omega=float(x))
    dx=-.25*np.trace(D@km)-Ex
    ds=w@(rho[0]*rows(mix,rho,x)[0])-Esl
    check(fixed-E,dx+ds,atol=1e-8)
    data.append([dx,ds,fixed-E,m.e_tot-fixed])
data=np.array(data)
print('omega, exact shift, semilocal shift, fixed sum, relaxation (mEh)')
print(np.column_stack([scan,1000*data]))
```

```text
omega, exact shift, semilocal shift, fixed sum, relaxation (mEh)
[[   0.12       502.7458141 -522.7775316  -20.0317175   -0.0435455]
 [   0.22       255.1690746 -259.9992453   -4.8301707   -0.0154966]
 [   0.33         0.           0.           0.           0.       ]
 [   0.45      -254.4462269  254.0212737   -0.4249532   -0.0222115]
 [   0.6       -537.1825907  534.6813622   -2.5012285   -0.0972956]]
```

## 11 · Read the cancellation

At the central point the shifts vanish by construction. At the endpoints, two shifts of several hundred millihartree leave a sum of only a few to tens of millihartree. The left panel describes an operator at a particular interelectronic separation. An orbital samples many separations, including a compact core's short distances. The right panel integrates all those pairs and shows why looking at the exchange coefficient alone cannot predict the total shift.

```python
fig,ax=plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
rr=np.linspace(0,8,200)
ax[0].plot(rr,weight(rr))
ax[0].axhline(aL,color='.4',ls=':')
ax[0].set(xlabel='Electron separation (bohr)',ylabel='Exact exchange weight',title='CAM-B3LYP')
for y,l in zip(data.T,['Exact','Semilocal','Sum']):
    ax[1].plot(scan,1000*y,'o-',label=l)
ax[1].set(xlabel='ω (bohr⁻¹)',ylabel='Fixed-density shift (mEh)',title='Hydrogen fluoride')
ax[1].legend()
show(fig)
```

![Exchange fraction against separation and exchange energy under screening](figures/05-cam-b3lyp-1.png)

## 12 · Where does a screened two-electron integral come from?

Trace one actual Gaussian contribution before contraction. For primitives with exponents $a,b$ and centers $A,B$, completing the square gives a pair exponent $p=a+b$, product center $P=(aA+bB)/p$ and prefactor $`K_{ab}=\exp[-ab|A-B|^2/p]`$. Use $`q,Q,K_{cd}`$ for the second pair. Normalization constants are omitted here because we compare a ratio for the same quartet.

Write the error-function kernel as a truncated integral of Gaussians,

```math
\frac{\mathrm{erf}(\omega r)}{r}=\frac2{\sqrt\pi}\int_0^\omega \exp(-t^2r^2)\,dt .
```

Combining both primitive pairs and integrating the two Cartesian coordinates in each direction yields a determinant $pq+(p+q)t^2$ and exponential $`\exp[-pq t^2 |P-Q|^2/(pq+(p+q)t^2)]`$. With $`\rho=pq/(p+q)`$, change variables to $`u=t/\sqrt{\rho+t^2}`$. The Jacobian cancels the determinant's varying power. For $`\xi=\omega/\sqrt{\rho+\omega^2}`$ and $`T=\rho |P-Q|^2`$ the unnormalized quartet is

```math
(ss|ss)_{\rm LR}=\frac{2\pi^{5/2}K_{ab}K_{cd}}{pq\sqrt{p+q}}
\,\xi F_0(\xi^2 T),\qquad F_0(T)=\int_0^1 e^{-Tu^2}du.
```

Full Coulomb corresponds to $`\xi=1`$. A compact primitive has a large $`\rho`$ and therefore a small long-range fraction at coincident centers. Use exponents from the actual fluorine and hydrogen basis to make an auxiliary molecule with exactly one primitive on each center. Its normalized integral ratio cancels the common constants.

```python
from scipy.special import hyp1f1
def s_exponents(atom_index):
    return np.concatenate([mol.bas_exp(i) for i in range(mol.nbas)
                           if mol.bas_atom(i)==atom_index and mol.bas_angular(i)==0])
ef,eh=s_exponents(0),s_exponents(1)
def boys0(t): return hyp1f1(.5,1.5,-t)
def primitive(af,ah):
    m=gto.M(atom=mol.atom,basis={'F':[[0,[float(af),1.]]],
                                'H':[[0,[float(ah),1.]]]},verbose=0)
    p,q=2*af,2*ah
    red=p*q/(p+q)
    dist2=np.linalg.norm(m.atom_coords()[0]-m.atom_coords()[1])**2
    t=red*dist2
    xi=om/np.sqrt(red+om**2)
    predicted=xi*boys0(xi**2*t)/boys0(t)
    with m.with_range_coulomb(om):
        screened=m.intor('int2e')[0,0,1,1]
    ratio=screened/m.intor('int2e')[0,0,1,1]
    check(predicted,ratio,atol=1e-11)
    return predicted,ratio
for af in [ef.min(),ef.max()]:
    for ah in [eh.min(),eh.max()]:
        print('exponents',af,ah,'long-range fraction',primitive(af,ah))
```

```text
exponents 0.3897 0.122 long-range fraction (0.6757095067513309, 0.6757095067513303)
exponents 0.3897 13.01 long-range fraction (0.5692300687110057, 0.5692300687109764)
exponents 14710.0 0.122 long-range fraction (0.6443882602817048, 0.6443882602817058)
exponents 14710.0 13.01 long-range fraction (0.5803505260506684, 0.5803505260506627)
```

The auxiliary basis is used only for evaluating integrals. Its two functions cannot hold all ten electrons in a closed-shell calculation. The full cc-pVDZ SCF earlier includes contractions and angular momentum, so the measured fractions here are diagnostic primitive contributions.

## 13 · Differentiate the screening parameter

In section 8 the kernel was fixed and the orbitals changed. Now the density stays fixed and the operator changes. Differentiating the upper integration limit above gives $`\partial_\omega u_{\rm LR}=2\exp(-\omega^2r^2)/\sqrt\pi`$. This is positive. With $`a_L\gt a_S`$ it makes the weighted exact exchange more negative as the range parameter increases.

The complement changes simultaneously. Differentiate the two fixed-density pieces separately by centered differences, then compare their sum with two fully relaxed energies. A stationary orbital solution removes the first-order relaxation term. The two large partial slopes almost cancel, making this a sensitive check of consistent parameter propagation.

```python
def components(x):
    long=mf.get_k(dm=D,omega=x)
    exact=-.25*np.trace(D@(aS*K(full,D)+(aL-aS)*long))
    local=w@(rho[0]*rows(mix,rho,x)[0])
    relaxed=custom(x).run(dm0=D)
    assert relaxed.converged
    return np.array([exact,local,relaxed.e_tot])
for delta in [.003,.001,.0003]:
    slopes=(components(om+delta)-components(om-delta))/(2*delta)
    print('step, HF, semilocal, relaxed, sum error',delta,slopes,slopes[:2].sum()-slopes[2])
check(slopes[:2].sum(),slopes[2],atol=3e-6)
```

```text
step, HF, semilocal, relaxed, sum error 0.003 [-2.2266638  2.239172   0.0125081] 1.0993058463526495e-08
```

```text
step, HF, semilocal, relaxed, sum error 0.001 [-2.2266652  2.2391681  0.0125029] 9.261480471423056e-10
```

```text
step, HF, semilocal, relaxed, sum error 0.0003 [-2.2266653  2.2391676  0.0125023] -3.3898839464641117e-10
```

## 14 · Compare two routes to vertical ionization

Probe a consequence of the exchange model on a different molecule. At fixed neutral geometry the electronic vertical ionization energy is $`E_{N-1}-E_N`$. Removing the highest occupied electron with frozen orbital energies instead suggests $`-\epsilon_{\rm HOMO}`$. With approximate generalized Kohn–Sham functionals these numbers need not coincide. The difference includes curvature of the fractional-number energy and relaxation effects. It is an internal consistency check, with no experimental data used.

Choose ammonia. Removing an electron from its nondegenerate lone-pair orbital leaves a doublet. The cation must be described by separate spin channels, so use the native functionals for both charge states.

```python
geom='N 0 0 .116; H .938 0 -.272; H -.469 .8124 -.272; H -.469 -.8124 -.272'
def ammonia(code,charge):
    m=gto.M(atom=geom,charge=charge,spin=charge,basis='6-31+g*',verbose=0)
    calc=dft.UKS(m) if charge else dft.RKS(m)
    calc.xc=code
    calc.grids.level=2
    calc.conv_tol=1e-10
    calc.kernel()
    assert calc.converged
    return calc
for code in ['PBE','HYB_GGA_XC_B3LYP','CAMB3LYP']:
    neutral,ion=[ammonia(code,j) for j in (0,1)]
    ip=ion.e_tot-neutral.e_tot
    orbital=-neutral.mo_energy[neutral.mo_occ>0].max()
    print(code,'ΔSCF, orbital estimate, mismatch (eV)',
          27.211386*np.array([ip,orbital,ip-orbital]),'cation S²',ion.spin_square()[0])
```

```text
PBE ΔSCF, orbital estimate, mismatch (eV) [10.8961141  6.0435128  4.8526014] cation S² 0.7523386159336165
```

```text
HYB_GGA_XC_B3LYP ΔSCF, orbital estimate, mismatch (eV) [10.9403945  7.3826244  3.5577702] cation S² 0.7524267367810893
```

```text
CAMB3LYP ΔSCF, orbital estimate, mismatch (eV) [10.9317819  9.1496385  1.7821434] cation S² 0.7524328719848192
```

Observe which estimate changes most between recipes. A smaller internal mismatch on one molecule does not validate the predicted ionization threshold against experiment. A genuinely tuned range parameter would require a specified objective, consistent charged-state convergence, basis checks and a test on independent systems.

## 15 · Follow the source and test a limit

The [Libxc initializer](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/hyb_gga_xc_cam_b3lyp.c) sets all four coefficients. Follow the [ITYH model](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_x_ityh.mpl), the [PySCF coefficient query](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L425), the [screened integral context](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/gto/mole.py#L3026) and the [effective potential branches](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/rks.py#L37). Read the installed branch which combines the full and long-range exchange matrices.

```python
lines,start=inspect.getsourcelines(dft.rks.get_veff)
for j,line in enumerate(lines):
    if 'omega' in line or 'alpha - hyb' in line:
        print(start+j,line.strip())
print(xc.xc_reference(name))
```

```text
110 omega, alpha, hyb = ni.rsh_and_hybrid_coeff(ks.xc, spin=mol.spin)
111 if omega == 0:
116 vk = ks.get_k(mol, _dm, hermi, omega=-omega)
120 vk = ks.get_k(mol, _dm, hermi, omega=omega)
125 vklr = ks.get_k(mol, _dm, hermi, omega=omega)
126 vklr *= (alpha - hyb)
['T. Yanai, D. P. Tew, and N. C. Handy,  Chem. Phys. Lett. 393, 51 (2004)']
```

**Worked extension.** If $`a_S=a_L=a`$, the screened correction vanishes. The remaining semilocal exchange is $`(1-a)E_B`$ and the nonlocal matrix is $-aK/2$. Any residual dependence on $`\omega`$ would reveal a mismatch between the semilocal and exchange parameters.

[Iikura et al. (2001)](https://doi.org/10.1063/1.1383587) introduces the short-range exchange construction. [Yanai, Tew and Handy (2004)](https://doi.org/10.1016/j.cplett.2004.06.011) defines CAM-B3LYP. The [PySCF guide](https://pyscf.org/user/dft.html) describes hybrid expressions.

[Continue to 06 · Nonlocal correlation and the VV10 pair integral](https://github.com/Dilawars9/inside-dft/blob/main/chapters/06-vv10.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
