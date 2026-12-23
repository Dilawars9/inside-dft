# 09 · Design, fit and test a GGA

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-functional-design.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-functional-design.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/09-functional-design.ipynb)

**Can a change that improves a training set make predictions worse?** Build a bounded one-parameter change to PBE exchange. Implement its first and second partial derivatives, register the GGA with PySCF, generate coupled-cluster reference energies for closed-shell molecules and fit reaction energies. Compare fixed-density and self-consistent predictions, inspect the held-out reactions and decide what the calculation supports.

This is a numerical experiment in model construction. The ansatz is original to the exercise. Keep using validated functionals for production work. The most expensive cells compute CCSD(T) references. All inputs are supplied here, with no external dataset or API key.

**Suggested background** · 01, 02 and 07. Each part uses the variables constructed in earlier cells.

- 1–4 · Specify the model and differentiate it twice
- 5–10 · Calculate references, fit and relax
- 11–17 · Sensitivity, held-out errors and kernel validation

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

## 1 · Choose a controlled deformation

Set $`p=s^2=\sigma/[4(3\pi^2)^{2/3}n^{8/3}]`$, $`\kappa=0.804`$, $`\mu=0.2195149727645171`$ and $`u=\mu p/(\kappa+\mu p)`$. Rewrite the PBE enhancement as $`1+\kappa u`$. Add a shape function which vanishes at both ends,

```math
F_\lambda(p)=1+\kappa\left[u+\lambda u^2(1-u)\right],\quad
-1\le\lambda\le1.
```

For $`0\le u\le1`$ the derivative of the bracket is $`1+\lambda(2u-3u^2)`$. The quadratic ranges from $-1$ to $1/3$, so the bracket increases monotonically and remains between zero and one. At small $p$, the change starts at order $p^2=s^4$. The uniform limit, the coefficient of $s^2$ and the large-gradient bound are preserved. These conditions leave room to change intermediate gradients.

Uniform coordinate scaling leaves $p$ invariant. Multiplication by $n^{4/3}$ therefore retains the exact linear exchange scaling of the integrated energy. We keep PBE correlation unchanged. No proof of general chemical accuracy follows from these constraints.

```python
kappa,mu=.804,.2195149727645171
Cx=.75*(3/np.pi)**(1/3)
B=4*(3*np.pi**2)**(2/3)
def shape(p,lam):
    if abs(lam)>1: raise ValueError('outside design interval')
    den=kappa+mu*p
    u=mu*p/den
    up=mu*kappa/den**2
    upp=-2*mu**2*kappa/den**3
    b=1+lam*(2*u-3*u**2)
    F=1+kappa*(u+lam*u*u*(1-u))
    Fp=kappa*b*up
    Fpp=kappa*(lam*(2-6*u)*up**2+b*upp)
    return F,Fp,Fpp
for lam in [-1,0,1]:
    p=np.r_[0,np.geomspace(1e-10,1e9,500)]
    F,Fp,_=shape(p,lam)
    print(lam,F[0],Fp[0],F[-1])
    check(Fp[0],mu)
    assert Fp.min()>=-1e-14 and F.max()<=1+kappa+1e-12
```

```text
-1 1.0 0.21951497276451706 1.8039999941105065
0 1.0 0.21951497276451706 1.8039999970552532
1 1.0 0.21951497276451706 1.804
```

## 2 · Differentiate once and twice

Libxc returns energy per electron, but potential and kernel entries differentiate energy per volume. Write $`L=-C_x n^a`$, $a=4/3$, $b=8/3$, $t=1/(B n^b)$ and $`p=\sigma t`$. Then $`p_n=-bp/n`$, $`p_\sigma=t`$ and $`t_n=-bt/n`$. Define $G=aF-bpF'$.

```math
e=LF,\qquad e_n=\frac L n G,\qquad
e_\sigma=L F't,\qquad G'=(a-b)F'-bpF''.
```

Differentiate $L/n$ before applying the product rule to $G$. Compute the mixed partial from $`e_n`$ and check it separately by differentiating $`e_\sigma`$.

```math
e_{nn}=\frac L{n^2}[(a-1)G-bpG'],\qquad
e_{n\sigma}=\frac L n tG',\qquad
e_{\sigma\sigma}=Lt^2F''.
```

Inverse powers of $n$ become large in the tail. Mirror the density threshold of the PBE exchange record on this build and explicitly set the discarded exchange rows to zero. The correlation calculation keeps the library's own threshold.

```python
def exchange(n,sig,lam):
    n,sig=np.broadcast_arrays(n,sig)
    out=np.zeros((6,)+n.shape)
    keep=n>=1e-15
    r=n[keep]
    a,b=4/3,8/3
    L=-Cx*r**a
    t=1/(B*r**b)
    p=sig[keep]*t
    F,Fp,Fpp=shape(p,lam)
    G=a*F-b*p*Fp
    Gp=(a-b)*Fp-b*p*Fpp
    out[:,keep]=[L*F/r,L/r*G,L*t*Fp,L/r**2*((a-1)*G-b*p*Gp),
                 L/r*t*Gp,L*t*t*Fpp]
    return out

def as_rho(n,sig):
    return np.vstack([n,np.sqrt(sig),np.zeros((2,len(n)))])
n=np.array([.025,.2,.6,1.5])
sig=np.array([.0003,.003,.2,1.])
rho=as_rho(n,sig)
ex,v,h,_=xc.eval_xc('GGA_X_PBE',rho,deriv=2)
base=np.vstack([ex,*v,*h])
print('max abs errors by row',abs(exchange(n,sig,0)-base).max(1))
check(exchange(n,sig,0),base,rtol=1e-9,atol=2e-9)
```

```text
max abs errors by row [0. 0. 0. 0. 0. 0.]
```

## 3 · Test away from the parent functional

Agreement at zero parameter cannot detect an incorrect derivative of the added term. At a nonzero parameter differentiate the energy and both first partials in two independent directions, holding the other scalar invariant fixed. Step relative to the physical scale of each variable. Both off-diagonal estimates must agree with the single packed mixed derivative.

```python
trial=.65
def energy_and_gradient(n,s):
    x=exchange(n,s,trial)
    return np.vstack([x[0]*n,x[1:3]])
target=exchange(n,sig,trial)
for rel in [1e-3,1e-4,1e-5]:
    dn=rel*n
    ds=rel*sig
    coln=(energy_and_gradient(n+dn,sig)-energy_and_gradient(n-dn,sig))/(2*dn)
    cols=(energy_and_gradient(n,sig+ds)-energy_and_gradient(n,sig-ds))/(2*ds)
    print(rel,'max mixed mismatch',abs(coln[2]-cols[1]).max())
check(coln,target[[1,3,4]],rtol=2e-6,atol=2e-8)
check(cols,target[[2,4,5]],rtol=2e-6,atol=2e-8)
```

```text
0.001 max mixed mismatch 2.1973295034172224e-05
0.0001 max mixed mismatch 2.201646225330478e-07
1e-05 max mixed mismatch 8.585722355292091e-09
```

## 4 · Register an executable GGA

The callback receives four Cartesian density rows. It returns scalar-invariant derivatives in Libxc order. PySCF applies the Cartesian chain rule from chapter 07. Feeding Cartesian derivatives into this callback would apply that transformation twice. Explicitly reject polarized calls and third derivatives.

```python
def functional(lam):
    def evaluate(code,rho,spin=0,relativity=0,deriv=1,omega=None,verbose=None):
        if spin or deriv>2: raise NotImplementedError('unpolarized GGA through fxc')
        x=exchange(rho[0],(rho[1:4]**2).sum(0),lam)
        ec,vc,hc,_=xc.eval_xc('GGA_C_PBE',rho,deriv=deriv)
        v=tuple(x[1:3]+np.array(vc)) if deriv>=1 else None
        h=tuple(x[3:]+np.array(hc)) if deriv>=2 else None
        return x[0]+ec,v,h,None
    return evaluate

def model(mol,lam=None,level=1):
    m=dft.RKS(mol)
    m.xc='PBE'
    m.small_rho_cutoff=0
    m.grids.level=level
    m.conv_tol=1e-11
    if lam is not None:
        m.define_xc_(functional(lam),xctype='GGA')
    return m

def run(m,dm=None):
    m.kernel(dm0=dm)
    if not m.converged: raise RuntimeError(m.mol.atom)
    return m
```

## 5 · Define chemical questions before fitting

Declare the geometries and reactions before looking at residuals. Use isomerization, formaldehyde decomposition and nitrogen hydrogenation for training. Reserve the water–gas shift and hydrogen peroxide reduction as reaction-level tests. They contain new species but some reagents recur. This split tests new reactions, with no claim of independent random sampling. All entries are neutral closed-shell species.

We use fixed, rounded molecular structures and the same compact 6-31G orbital basis for both methods. The O–O bond in the final structure is along $z$, with a nonplanar H–O–O–H arrangement. No zero-point energies, thermal corrections, standard-state conversions or geometry relaxation enter the targets.

```python
geometry={
'H2':'H 0 0 0; H 0 0 .741',
'HCN':'H 0 0 -1.065; C 0 0 0; N 0 0 1.153',
'HNC':'H 0 0 -.995; N 0 0 0; C 0 0 1.169',
'CO':'C 0 0 0; O 0 0 1.128',
'H2CO':'C 0 0 0; O 0 0 1.208; H 0 .937 -.584; H 0 -.937 -.584',
'N2':'N 0 0 0; N 0 0 1.098',
'NH3':'N 0 0 .116; H .938 0 -.272; H -.469 .8124 -.272; H -.469 -.8124 -.272',
'H2O':'O 0 0 0; H 0 .757 .586; H 0 -.757 .586',
'CO2':'O 0 0 -1.160; C 0 0 0; O 0 0 1.160',
'H2O2':'O 0 0 0; O 0 0 1.46; H .96 0 -.16; H -.38 .881 1.62'}
mols={s:gto.M(atom=g,basis='6-31g',verbose=0) for s,g in geometry.items()}
rxns=[{'HCN':-1,'HNC':1},
      {'H2CO':-1,'CO':1,'H2':1},
      {'N2':-1,'H2':-3,'NH3':2},
      {'CO':-1,'H2O':-1,'CO2':1,'H2':1},
      {'H2O2':-1,'H2':-1,'H2O':2}]
labels=['Isomerization','H₂CO split','NH₃ synthesis','Water–gas shift','H₂O₂ reduction']
nu=np.array([[row.get(s,0) for s in mols] for row in rxns])
elements=np.array([np.bincount(m.atom_charges(),minlength=9) for m in mols.values()])
check(nu@elements,0)
train=np.arange(3)
test=np.arange(3,5)
print(list(mols))
print(nu)
```

```text
['H2', 'HCN', 'HNC', 'CO', 'H2CO', 'N2', 'NH3', 'H2O', 'CO2', 'H2O2']
[[ 0 -1  1  0  0  0  0  0  0  0]
 [ 1  0  0  1 -1  0  0  0  0  0]
 [-3  0  0  0  0 -1  2  0  0  0]
 [ 1  0  0 -1  0  0  0 -1  1  0]
 [-1  0  0  0  0  0  0  2  0 -1]]
```

## 6 · Compute explicit reference targets

Use restricted Hartree–Fock followed by frozen-core CCSD and a perturbative triples correction. With $`T=T_1+T_2`$, CCSD projects $e^{-T}He^T$ against the reference for the energy and singles and doubles for the amplitude equations. Add the noniterative triples energy once. Freeze one spatial 1s orbital per second-row atom C, N or O. Hydrogen has none.

```math
E_{\rm ref}=E_{\rm RHF}+E_{\rm corr}^{\rm CCSD}+E^{(T)},\quad
y_r=\sum_m\nu_{rm} E_{{\rm ref},m}.
```

The triples procedure is an economical higher-level comparator for this exercise. Basis incompleteness, frozen cores and residual higher excitations remain. The reference is a finite-basis electronic energy, not a measured enthalpy. Inspect $`T_1`$ amplitudes for large single excitations. A small diagnostic alone cannot establish reference accuracy.

```python
from pyscf import scf,cc
def reference(m):
    hf=scf.RHF(m).run(conv_tol=1e-11)
    assert hf.converged
    nf=int(np.count_nonzero(m.atom_charges()>2))
    solver=cc.CCSD(hf,frozen=nf)
    solver.conv_tol=1e-9
    solver.conv_tol_normt=1e-7
    solver.kernel()
    assert solver.converged
    triples=solver.ccsd_t()
    t1=np.linalg.norm(solver.t1)/np.sqrt(m.nelectron-2*nf)
    return hf.e_tot,solver.e_corr,triples,t1

records=[]
print('molecule   RHF / Eh      CCSD corr / Eh    (T) / Eh    T1 diagnostic')
for s,m in mols.items():
    rec=reference(m)
    records.append(rec)
    print(f'{s:6}',*(f'{v:14.8f}' for v in rec))
ref=np.array(records)[:,:3].sum(1)
kcal=627.509474
y=kcal*(nu@ref)
print('reaction targets (kcal/mol)',y)
```

```text
molecule   RHF / Eh      CCSD corr / Eh    (T) / Eh    T1 diagnostic
H2        -1.12674034    -0.02493975     0.00000000     0.00406140
HCN      -92.82799666    -0.21324899    -0.00688402     0.01318010
```

```text
HNC      -92.81471381    -0.19743517    -0.00793883     0.01994916
```

```text
CO      -112.66720456    -0.20682605    -0.00826508     0.02110060
H2CO    -113.80771582    -0.22799898    -0.00588546     0.01601968
N2      -108.86774635    -0.22585420    -0.00755139     0.01180631
```

```text
NH3      -56.16056216    -0.12897680    -0.00143770     0.00586941
```

```text
H2O      -75.98399323    -0.13442498    -0.00098340     0.00669413
CO2     -187.51494861    -0.33446799    -0.01494732     0.01990314
```

```text
H2O2    -150.70718283    -0.26529059    -0.00477878     0.01071663
reaction targets (kcal/mol) [ 17.5965312   4.7844281 -16.1653466  -9.0027036 -68.9450442]
```

## 7 · Verify the parent limit at three levels

A point test cannot detect a wrong registration or an erroneous SCF assembly. Reproduce the parent energy, Fock matrix and kernel action for formaldehyde at $`\lambda=0`$. For the kernel use a signed transition density, keeping the reference and grid fixed.

```python
parents={s:run(model(m)) for s,m in mols.items()}
parent=parents['H2CO']
D=parent.make_rdm1()
same=run(model(parent.mol,0),D)
check(same.e_tot,parent.e_tot,atol=2e-8,rtol=0)
check(same.get_fock(dm=D),parent.get_fock(dm=D),atol=1e-8)
o=parent.mo_coeff[:,parent.mo_occ>0][:,-1]
v=parent.mo_coeff[:,parent.mo_occ==0][:,0]
d=np.outer(o,v)+np.outer(v,o)
def action(m):
    return m._numint.nr_rks_fxc(m.mol,m.grids,m.xc,D,d,hermi=1)
print('parent energy error, kernel error',same.e_tot-parent.e_tot,abs(action(same)-action(parent)).max())
check(action(same),action(parent),atol=2e-7)
```

```text
parent energy error, kernel error 8.526512829121202e-14 1.3877787807814457e-17
```

## 8 · Derive the fixed-density design column

At the parent density every molecular energy is exactly affine in $`\lambda`$. The only changing factor is the exchange enhancement. Differentiating before spatial integration gives the molecular feature

```math
b_m=-C_x\kappa\sum_g w_g n_g^{4/3}u_g^2(1-u_g),\qquad
E_m(\lambda;D_0)=E_m(0)+\lambda b_m .
```

Take stoichiometric differences before fitting. Even if every molecular slope is negative a reaction slope may have either sign. Large molecular contributions often cancel nearly completely.

```python
def feature(m):
    ao=ni.eval_ao(m.mol,m.grids.coords,deriv=1)
    rho=ni.eval_rho(m.mol,ao,m.make_rdm1(),xctype='GGA')
    keep=rho[0]>=1e-15
    n=rho[0,keep]
    p=(rho[1:,keep]**2).sum(0)/(B*n**(8/3))
    u=mu*p/(kappa+mu*p)
    return -Cx*kappa*m.grids.weights[keep]@(n**(4/3)*u*u*(1-u))
E0=np.array([m.e_tot for m in parents.values()])
b=np.array([feature(m) for m in parents.values()])
y0=kcal*(nu@E0)
x=kcal*(nu@b)
print('features (Eh)',b)
print('reaction intercept, slope, reference (kcal/mol)')
print(np.column_stack([y0,x,y]))
alt=model(parent.mol,trial)
alt.grids.build()
check(alt.energy_tot(dm=D)-parent.e_tot,trial*feature(parent),atol=2e-8)
```

```text
features (Eh) [-0.0139761 -0.1728702 -0.1723942 -0.182947  -0.1895845 -0.1834113
 -0.1048703 -0.1137404 -0.2799237 -0.2157199]
reaction intercept, slope, reference (kcal/mol)
[[ 16.4170704   0.298714   17.5965312]
 [ 21.3247365  -4.6050075   4.7844281]
 [-39.5466311   9.7886209 -16.1653466]
 [-28.1119295   1.7492295  -9.0027036]
 [-63.1249727   1.3900012 -68.9450442]]
```

## 9 · Fit one coefficient analytically

Minimize the unweighted sum of squared residuals on training rows only. For $`r=y_0-y`$, differentiating $`\|r+\lambda x\|^2`$ gives $`2x^T(r+\lambda x)`$. The curvature is $2x^Tx$. A nearly zero denominator would make the parameter difficult to identify. Enforce the design interval by projection onto the allowed segment.

```math
\lambda_*=\mathrm{clip}\left(-\frac{x_{\rm train}^Tr_{\rm train}}
{x_{\rm train}^Tx_{\rm train}},-1,1\right).
```

Repeat the fit omitting each training reaction. The leverage $`x_i^2/\sum_jx_j^2`$ identifies the reaction that most constrains this one-dimensional model.

```python
def fit(ids):
    col=x[ids]
    if col@col<1e-12: raise ValueError('flat training objective')
    raw=col@(y[ids]-y0[ids])/(col@col)
    return raw,float(np.clip(raw,-1,1))
raw,star=fit(train)
print('unbounded and allowed',raw,star)
print('leverage',x[train]**2/(x[train]@x[train]))
for j in train:
    print('omit',labels[j],fit(train[train!=j]))
fixed=y0+star*x
assert np.linalg.norm((fixed-y)[train])<=np.linalg.norm((y0-y)[train])+1e-9
```

```text
unbounded and allowed 2.6076746403026463 1.0
leverage [0.0007619 0.1810747 0.8181634]
omit Isomerization (2.6066522918124924, 1.0)
omit H₂CO split (2.390070120584854, 1.0)
omit NH₃ synthesis (3.593303638130354, 1.0)
```

## 10 · Relax orbitals and reopen the test set

The derivative of a stationary energy along the parameter includes no first-order orbital response. To see this, write the chain rule with orbital rotation coordinates $`\theta`$,

```math
\frac{dE}{d\lambda}=\left.\partial_\lambda E\right|_{\theta}
+\sum_{ia}\frac{\partial E}{\partial\theta_{ia}}\frac{d\theta_{ia}}{d\lambda}.
```

The summands vanish at a stationary solution. The curvature generally changes. Optimize each molecule at the fixed-density fitted parameter. Do not adjust the parameter after inspecting the test errors. The relaxed answer is an evaluation of the original fit, not a second fit.

```python
relaxed={s:run(model(m,star),parents[s].make_rdm1()) for s,m in mols.items()}
E1=np.array([m.e_tot for m in relaxed.values()])
pred=kcal*(nu@E1)
print('relaxation per molecule / mEh',1000*(E1-E0-star*b))
assert np.max(E1-E0-star*b)<1e-7
err=np.column_stack([y0-y,fixed-y,pred-y])
print('signed errors (kcal/mol)    PBE       frozen     relaxed')
for name,row in zip(labels,err):
    print(f'{name:21}',*(f'{a:10.4f}' for a in row))
for ids,label in [(train,'train'),(test,'test')]:
    print(label,'RMSE',np.sqrt(np.mean(err[ids]**2,axis=0)),
          'MAE',np.mean(abs(err[ids]),axis=0))
```

```text
relaxation per molecule / mEh [-0.0336921 -0.0781769 -0.0751249 -0.0502048 -0.1193478 -0.0523381
 -0.120945  -0.0838104 -0.0872144 -0.1247445]
signed errors (kcal/mol)    PBE       frozen     relaxed
Isomerization            -1.1795    -0.8807    -0.8788
H₂CO split               16.5403    11.9353    11.9575
NH₃ synthesis           -23.3813   -13.5927   -13.6482
Water–gas shift         -19.1092   -17.3600   -17.3518
H₂O₂ reduction            5.8201     7.2101     7.2043
train RMSE [16.5494954 10.4560609 10.4885359] MAE [13.7003512  8.8029037  8.828187 ]
test RMSE [14.1250797 13.2920019 13.2850673] MAE [12.4646488 12.2850346 12.2780402]
```

## 11 · Verify the stationary slope with new SCF calculations

Select a nonzero interior parameter and compare the relaxed finite difference with a single explicit feature evaluated on the central solution. Reusing the parent feature would omit the change in density between zero and this interior point.

```python
def evaluate(lam):
    return run(model(parent.mol,lam),D)
central=evaluate(trial)
slope=feature(central)
for h in [.01,.001]:
    fd=(evaluate(trial+h).e_tot-evaluate(trial-h).e_tot)/(2*h)
    print('step, numerical, feature, error',h,fd,slope,fd-slope)
check(fd,slope,atol=1e-6)
```

```text
step, numerical, feature, error 0.01 -0.18973970005617957 -0.18973970007057817 1.4398593428666118e-11
```

```text
step, numerical, feature, error 0.001 -0.18973970004765306 -0.18973970007057817 2.292510625778732e-11
```

## 12 · Visualize what the fit changed

```python
fig,ax=plt.subplots(1,3,figsize=(13,3.8),layout='constrained')
s=np.linspace(0,5,200)
for lam,label in [(0,'PBE'),(star,'Fitted')]:
    ax[0].plot(s,shape(s*s,lam)[0],label=label)
ax[0].set(xlabel='Reduced gradient s',ylabel='Exchange enhancement')
ax[0].legend()
path=np.linspace(-1,1,101)
for ids,label in [(train,'Training'),(test,'Held out')]:
    residuals=(y0-y)[ids,None]+x[ids,None]*path
    ax[1].plot(path,np.sqrt((residuals**2).mean(0)),label=label)
ax[1].axvline(star,ls=':',color='.3')
ax[1].set(xlabel='λ',ylabel='Fixed-density RMSE (kcal/mol)')
ax[1].legend()
ix=np.arange(len(labels))
for k,l,off in [(0,'PBE',-.18),(2,'Relaxed',.18)]:
    ax[2].barh(ix+off,err[:,k],height=.34,label=l)
ax[2].set_yticks(ix,labels)
ax[2].axvline(0,color='.4',lw=.8)
ax[2].axhline(2.5,color='.4',ls=':')
ax[2].set(xlabel='Signed error (kcal/mol)')
ax[2].legend(fontsize=8,loc='lower center',bbox_to_anchor=(.5,1.01),ncol=2)
show(fig)
```

![Training and held-out reaction errors of a modified PBE exchange functional](figures/09-functional-design-1.png)

## 13 · Separate grid sensitivity from model sensitivity

Repeat the HCN to HNC isomerization on a finer grid for the two models. Within each model the basis stays fixed. Compare the difference of differences with the fitted improvement. A model effect much smaller than the grid shift would be hard to interpret.

```python
for lam,coarse in [(None,y0[0]),(star,pred[0])]:
    energies=[run(model(mols[s],lam,level=3),parents[s].make_rdm1()).e_tot
              for s in ['HCN','HNC']]
    delta=kcal*(energies[1]-energies[0])
    print('parameter, level 1, level 3, shift (kcal/mol)',lam,coarse,delta,delta-coarse)
```

```text
parameter, level 1, level 3, shift (kcal/mol) None 16.41707043582458 16.41682920361774 -0.0002412322068394701
```

```text
parameter, level 1, level 3, shift (kcal/mol) 1.0 16.717699571461683 16.716033190645202 -0.0016663808164807392
```

## 14 · Read the residuals before claiming transfer

The unconstrained coefficient in the saved calculation is about 2.61. Projection puts it at the upper endpoint, 1. The fitted function is therefore as far from the parent in the positive direction as this design permits. Nitrogen hydrogenation carries about 82% of the leverage. Removing that row moves the unconstrained estimate but still takes us to the same boundary.

The relaxed training RMSE falls from about 16.55 to 10.49 kcal/mol. The mean across the two test reactions also conceals opposing changes. Water–gas shift improves, while the absolute peroxide error grows from about 5.82 to 7.20 kcal/mol. Increasing the coefficient is unfavorable for peroxide reduction even in the fixed-density approximation because both its intercept error and its slope are positive.

For an unregularized one-parameter least-squares fit the residual derivative is $2x^Tr$. An interior optimum would have zero derivative. At the upper endpoint the derivative must be nonpositive. Check the sign and evaluate each reaction's preferred parameter separately. A reaction with tiny $`x_i`$ can suggest an extreme value without constraining the aggregate fit much.

```python
derivative=2*x[train]@(fixed-y)[train]
print('constrained objective slope',derivative)
if star==1: assert derivative<=1e-7
elif star==-1: assert derivative>=-1e-7
else: check(derivative,0,atol=1e-7)
for name,xi,ri in zip(labels,x,y0-y):
    ideal=-ri/xi if abs(xi)>1e-10 else np.nan
    print(f'{name:20}  single-reaction optimum {ideal:9.3f}')
```

```text
constrained objective slope -376.5573440759026
Isomerization         single-reaction optimum     3.948
H₂CO split            single-reaction optimum     3.592
NH₃ synthesis         single-reaction optimum     2.389
Water–gas shift       single-reaction optimum    10.924
H₂O₂ reduction        single-reaction optimum    -4.187
```

## 15 · Does the basis change the conclusion?

Repeat the held-out peroxide calculation in 6-31G(d), with polarization functions on the heavy atoms. The frozen core rule, geometry and parameter remain unchanged. Recompute the CCSD(T) target too. Otherwise we could mistake a change of reference for a change of functional accuracy. The stored reaction uses one H₂O₂, one H₂ and two H₂O.

```math
\Delta_{\rm basis} r=\big(\Delta E_{\rm model}^{B_2}-\Delta E_{\rm model}^{B_1}\big)
-\big(\Delta E_{\rm ref}^{B_2}-\Delta E_{\rm ref}^{B_1}\big).
```

Inspect both bracketed terms, then examine their difference. This is a sensitivity test with two finite bases. A basis-set-limit claim would need a systematic sequence and a more demanding correlation treatment.

```python
def basis_control(basis):
    vals=[]
    for species in ['H2O2','H2','H2O']:
        mol=gto.M(atom=geometry[species],basis=basis,verbose=0)
        coupled=sum(reference(mol)[:3])
        pbe=run(model(mol))
        new=run(model(mol,star),pbe.make_rdm1())
        vals.append([coupled,pbe.e_tot,new.e_tot])
    return kcal*(np.array([-1.,-1.,2.])@np.array(vals))
old=np.array([y[-1],y0[-1],pred[-1]])
new=basis_control('6-31g*')
print('columns CCSD(T), PBE, fitted in kcal/mol')
print('6-31G   ',old)
print('6-31G(d)',new)
print('basis shifts',new-old)
print('original errors',old[1:]-old[0],'polarized errors',new[1:]-new[0])
```

```text
columns CCSD(T), PBE, fitted in kcal/mol
6-31G    [-68.9450442 -63.1249727 -61.7407345]
6-31G(d) [-70.4883305 -64.0188517 -62.4863061]
basis shifts [-1.5432863 -0.8938791 -0.7455716]
original errors [5.8200716 7.2043097] polarized errors [6.4694788 8.0020244]
```

The peroxide error grows under the fitted change in both bases. The numerical size depends on the basis. In the polarized run the absolute errors are about 6.47 and 8.00 kcal/mol. Moving the reference alone by 1.54 kcal/mol is comparable to the difference between models. This is why a comparison must state both basis choices.

## 16 · Test a nonzero-parameter response matrix

The parent kernel comparison can pass if the new second derivatives accidentally vanish. Use the self-consistent interior solution from section 11 and rotate a single occupied orbital toward an empty orbital. At zero angle the tangent is twice the symmetric outer product. Numerical integration maps the scalar second derivatives to Cartesian ones internally. Compare its kernel action with a finite difference of the full custom XC potential, leaving the Coulomb matrix out of both routes.

```python
oc=central.mo_coeff[:,central.mo_occ>0][:,-1]
vi=central.mo_coeff[:,central.mo_occ==0][:,0]
d0=central.make_rdm1()
direction=2*(np.outer(oc,vi)+np.outer(vi,oc))
N=central._numint
def potential(theta):
    rotated=np.cos(theta)*oc+np.sin(theta)*vi
    density=d0+2*(np.outer(rotated,rotated)-np.outer(oc,oc))
    return N.nr_rks(central.mol,central.grids,central.xc,density)[2]
analytical=N.nr_rks_fxc(central.mol,central.grids,central.xc,d0,direction,hermi=1)
for step in [1e-3,1e-4,1e-5]:
    fd=(potential(step)-potential(-step))/(2*step)
    print(step,'maximum error',np.max(abs(analytical-fd)))
check(fd,analytical,atol=5e-7)
```

```text
0.001 maximum error 3.469366645358907e-08
0.0001 maximum error 3.470599641008931e-10
1e-05 maximum error 1.8873801748119771e-10
```

This test goes through the registered PySCF interface. A swapped mixed derivative or omitted first sigma derivative in the Cartesian transformation would spoil it, even if the scalar energy grid remained unchanged.

## 17 · Audit what can be reused

The callback has independent tests at scalar, matrix, kernel and relaxed-energy levels. It supports real unpolarized GGA calculations through second derivatives. A spin extension would need the two independent exchange channels of chapter 03 and the polarized correlation kernel. A parameter fit to the present few reactions cannot establish transfer to radicals, noncovalent interactions or excited states.

Trace [PBE exchange](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_x_pbe.mpl), [the record and numerical thresholds](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/gga_x_pbe.c), [correlation](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_c_pbe.mpl), [callback registration and derivative packing](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L1140), [matrix assembly](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L1074) and the [CCSD(T) driver](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/cc/ccsd.py#L1125). Keep the callback with the model. Printing `m.xc` alone still displays the label assigned before registration.

```python
for func in [xc.define_xc_,ni.nr_rks,ni.nr_rks_fxc]:
    print(func.__name__,inspect.getsourcelines(func)[1])
print('model record',dict(parent='PBE',parameter=star,basis='6-31g',
                           grid=1,train=train.tolist(),test=test.tolist()))
```

```text
define_xc_ 1140
nr_rks 1074
nr_rks_fxc 1418
model record {'parent': 'PBE', 'parameter': 1.0, 'basis': '6-31g', 'grid': 1, 'train': [0, 1, 2], 'test': [3, 4]}
```

**Worked extension.** If each reaction has a justified uncertainty $`\sigma_r`$, multiply the column and residual by $`1/\sigma_r`$ before fitting. In this example the errors share molecular energies. A covariance matrix for those energies would propagate as $`\nu\Sigma_{\rm mol}\nu^T`$. Shared species can therefore invalidate a naive independent-error analysis.

Read [PBE](https://doi.org/10.1103/PhysRevLett.77.3865) and [the exchange gradient expansion in PBEsol](https://doi.org/10.1103/PhysRevLett.100.136406) to compare design choices. [Raghavachari et al. (1989)](https://doi.org/10.1016/S0009-2614%2889%2987395-6) motivates perturbative triples. See the [PySCF coupled-cluster guide](https://pyscf.org/user/cc.html) and [DFT guide](https://pyscf.org/user/dft.html) for the installed interfaces.

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
