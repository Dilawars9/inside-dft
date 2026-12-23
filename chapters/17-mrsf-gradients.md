# 17 · Relaxed MRSF gradients and the adjoint equation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/17-mrsf-gradients.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/17-mrsf-gradients.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/17-mrsf-gradients.ipynb)

**Why does differentiating a converged excitation still require an orbital response?** Solve a molecular adjoint problem explicitly in PySCF, then validate two native OpenQP MRSF gradients against energy differences. The first problem exposes the linear algebra. The second exercises the complete gradient implementation.

**Run independently** with a fresh CPU kernel and **Run all**. In Colab the first cell installs the pinned chemistry packages if needed. See the [local setup](https://github.com/Dilawars9/inside-dft#run-locally) for Jupyter. Molecular input distances are in Å. Integrals, derivatives and energies use atomic units unless labelled. We use real orbitals at fixed nuclear coordinates.

```python
import os, sys, subprocess
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault('OMP_NUM_THREADS','1')
requirements = {'pyscf': '2.15.0', 'openqp': '1.2.1'}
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
{'pyscf': '2.15.0', 'openqp': '1.2.1'}
```

```text
PySCF 2.15.0 Libxc 7.1.2
```

## 1 · Differentiate the right energy

Write $`E_I=E_{\rm ref}+\omega_I`$ with $`A X_I=\omega_I X_I`$ and $`X_I^T X_I=1`$. Differentiate the eigenproblem and left-multiply by $`X_I^T`$. For an isolated root of a real symmetric TDA matrix, $`X_I^T A X'_I=\omega_I X_I^T X'_I`$ cancels, giving

```math
\frac{d\omega_I}{dR}=X_I^T\left(\frac{\partial A}{\partial R}+
\sum_p\frac{\partial A}{\partial\kappa_p}\frac{d\kappa_p}{dR}\right)X_I .
```

The amplitudes disappeared, but the reference orbitals in $A$ did not. The SCF condition makes the reference energy stationary under allowed rotations. It does not make each response eigenvalue stationary. At degeneracy diagonalize the derivative projected into the degenerate subspace before interpreting slopes.

## 2 · Eliminate the unknown orbital derivatives

Let $`g(\kappa,R)=0`$ be the independent SCF conditions. Set $`H=g_\kappa`$, $`b_R=g_R`$ and $`y=\partial E_I/\partial\kappa`$. Linearization gives $`H\kappa_R=-b_R`$. For a molecule with many nuclei a separate solve for each coordinate is expensive. Introduce $`\mathcal L=E_I+z^Tg`$. Choose the adjoint by imposing $`\mathcal L_\kappa=0`$.

```math
H^T z=-y,\qquad \frac{dE_I}{dR}=E_{I,R}+z^T b_R .
```

The sign changes if one defines the Lagrangian with a minus. A reliable check is $`y^T\kappa_R=z^Tb_R`$. The Hessian has redundant rotations if equivalent occupied spaces are included indiscriminately.

## 3 · Build an actual orbital Jacobian

Start with RHF LiH and perturb the Hamiltonian by $`\lambda r_z`$ in a fixed basis. As a nonstationary observable choose the electronic extent $`P=\mathrm{Tr}(D r^2)`$ about the coordinate origin. An occupied–virtual rotation $t$ gives $`\delta C_o=C_v t`$,

```math
\delta D=2(C_vt C_o^T+C_o t^T C_v^T),\quad
\delta g_{ai}=(\epsilon_a-\epsilon_i)t_{ai}+
[C_v^T(J[\delta D]-K[\delta D]/2)C_o]_{ai}.
```

Here $`g=C_v^T F C_o`$. Contracting the density variation with the extent operator gives

```math
\delta P=4\sum_{ai}(C_v^T r^2 C_o)_{ai}t_{ai}.
```

The factors of two come from occupation and the two equivalent variations of the density. This reference problem uses the RHF Jacobian. MRSF needs the appropriate RO orbital equations and response density.

```python
from pyscf import scf
m = gto.M(atom='Li 0 0 0;H 0 0 1.6',basis='6-31g',verbose=0)
hf = scf.RHF(m).run(conv_tol=1e-13)
assert hf.converged
occ = hf.mo_occ>0
O,V = hf.mo_coeff[:,occ],hf.mo_coeff[:,~occ]
gap = hf.mo_energy[~occ,None]-hf.mo_energy[occ]
rz = m.intor('int1e_r',comp=3)[2]
r2 = m.intor('int1e_r2')
def response(t):
    T = V@t.reshape(gap.shape)@O.T
    J,K = hf.get_jk(m,2*(T+T.T))
    return (gap*t.reshape(gap.shape)+V.T@(J-.5*K)@O).ravel()
H = np.column_stack([response(t) for t in np.eye(gap.size)])
check(H,H.T,atol=1e-10)
b = (V.T@rz@O).ravel()
y = 4*(V.T@r2@O).ravel()
kappa = np.linalg.solve(H,-b)
z = np.linalg.solve(H.T,-y)
check(y@kappa,z@b,atol=1e-11)
print('Jacobian size, condition',H.shape,np.linalg.cond(H))
print('Direct and adjoint derivatives',y@kappa,z@b)
print('Independent-particle estimate',-y@(b/gap.ravel()))
```

```text
Jacobian size, condition (18, 18) 21.690289019828032
Direct and adjoint derivatives -48.61055736482508 -48.61055736482507
Independent-particle estimate -30.479738476733054
```

## 4 · Validate against reoptimized orbitals

Both the AO metric and the operator $r^2$ are field independent. Thus the entire derivative comes from relaxation. Use the unperturbed density to start both signs, but allow each to converge. Inspect the error as the step falls.

```python
def extent(field):
    f = scf.RHF(m)
    f.get_hcore = lambda *args: hf.get_hcore()+field*rz
    f.conv_tol,f.conv_tol_grad = 1e-14,1e-10
    f.kernel(dm0=hf.make_rdm1())
    assert f.converged
    return np.trace(f.make_rdm1()@r2)
for delta in [1e-3,3e-4,1e-4]:
    numerical = (extent(delta)-extent(-delta))/(2*delta)
    print(delta,numerical,abs(numerical-z@b))
check(numerical,z@b,rtol=2e-4)
```

```text
0.001 -48.59715322528935 0.013404139535722948
0.0003 -48.60935480352898 0.0012025612960897547
0.0001 -48.61043100973461 0.0001263550904582189
```

## 5 · What changes for a nuclear displacement?

The AO basis moves. Differentiating $C^TSC=I$ with $C'=CU$ gives $U+U^T=-C^TS'C$. Only the antisymmetric part remains free. The symmetric part contributes an overlap derivative, often written using an energy-weighted density $W$. A schematic contraction with relaxed densities is

```math
E_I'=\mathrm{Tr}(D_I^{\rm rel}h')+
\tfrac12\sum_{\mu\nu\lambda\sigma}\Gamma^I_{\mu\nu\lambda\sigma}(\mu\nu|\lambda\sigma)'
-\mathrm{Tr}(W_I S')+E_{\rm xc,explicit}'+E_{\rm nuc}' .
```

The two-body density convention here includes exchange. Grid weights, AO derivatives and geometry-dependent quadrature enter the functional derivative. In OpenQP inspect `source/modules/tdhf_mrsf_z_vector.F90` for relaxation and `tdhf_mrsf_gradient.F90` for integral derivatives. For the equations see [Lee et al.](https://doi.org/10.1063/1.5086895).

```python
import tempfile
from pathlib import Path
water = 'O 0 0 -0.041061554;H -0.533194329 0.533194329 -0.614469223;H 0.533194329 -0.533194329 -0.614469223'
def deck(atom=water, method='mrsf', basis='6-31g*', functional='bhhlyp',
         mult=1, roots=3, task='energy', td='', extra='', guess='', scfopt=''):
    xyz = atom.replace(';', '\n ')
    spin = '' if method == 'sf' else f'multiplicity={mult}'
    return f"""[input]
system=
 {xyz}
basis={basis}
functional={functional}
runtype={task}
method=tdhf
ispher=false
[guess]
type=huckel
{guess}
[scf]
type=rohf
multiplicity=3
maxit=200
{scfopt}
[tdhf]
type={method}
nstate={roots}
{spin}
{td}
{extra}
"""

# Separate processes isolate the two libraries and all scratch files.
worker = """
import numpy as np
from pathlib import Path
from oqp.pyoqp import Runner
r = Runner(project='job', input_file='job.inp', log=str(Path('job.log').resolve()), silent=1, usempi=False)
r.run()
res = r.results()
out = {k: np.asarray(res[k]) for k in ('energy','grad','soc','nac','dcm') if res[k] is not None and np.asarray(res[k]).dtype.kind in 'fci'}
for k in ('td_energies','td_bvec_mo','VEC_MO_A','FOCK_A','FOCK_B','E_MO_A'):
    try:
        out[k] = np.array(r.mol.data['OQP::'+k])
    except (KeyError, ValueError, TypeError):
        pass
np.savez('results.npz', **out)
"""
def run(text):
    with tempfile.TemporaryDirectory() as folder:
        path = Path(folder)
        (path/'job.inp').write_text(text)
        proc = subprocess.run([sys.executable,'-c',worker], cwd=folder,
                              env=dict(os.environ, OMP_NUM_THREADS='1',
                                       PATH=str(Path(sys.executable).parent)+os.pathsep+os.environ['PATH']),
                              capture_output=True, text=True, timeout=145)
        log = (path/'job.log').read_text() if (path/'job.log').exists() else ''
        if proc.returncode or not (path/'results.npz').exists():
            raise RuntimeError(log[-750:] + proc.stdout[-500:] + proc.stderr[-750:])
        with np.load(path/'results.npz') as z:
            return dict(z, log=log)
```

## 6 · Compute two surfaces with the correct state indices

Choose slightly asymmetric water, away from stationarity. The response energy array has the internal reference in slot zero. Request gradients `1,2` for the first two singlet targets. The force is the negative of the gradient. Keep the numerical displacement in bohr, converting once to Å for the input geometry.

```python
from pyscf.lib import param
xyz = np.array([[0.,0.,0.],[.79,.56,0.],[-.76,.60,0.]])
def at(q):
    pos = xyz.copy()
    pos[1,0] += param.BOHR*q
    return ';'.join(el+' '+' '.join(f'{v:.13f}' for v in r) for el,r in zip('OHH',pos))
def task(q,gradient=False):
    return deck(at(q),task='grad' if gradient else 'energy',
                scfopt='conv=1e-9',td='conv=1e-10\nzvconv=1e-9',
                extra='[dftgrid]\nrad_npts=110\nang_npts=590\n'+('[properties]\ngrad=1,2' if gradient else ''))
center = run(task(0,True))
G = center['grad'][1:3]
analytic = G[:,1,0]
print('Internal reference then target energies',center['energy'])
print('Gradient S0, S1\n',G)
print('Translational sums',G.sum(axis=1))
print('Torque about O',np.cross(xyz/param.BOHR,G).sum(axis=1))
assert np.all(np.linalg.norm(G.reshape(2,-1),axis=1)>1e-5)
```

```text
Internal reference then target energies [-76.0870388 -76.3600404 -76.0410857 -75.9845724]
Gradient S0, S1
 [[[-0.0006092 -0.0212803 -0.       ]
  [ 0.0194103  0.0101916 -0.       ]
  [-0.018822   0.0111551  0.       ]]

 [[ 0.0030757  0.1197699 -0.       ]
  [-0.0842816 -0.0577194 -0.       ]
  [ 0.0811892 -0.061979   0.       ]]]
Translational sums [[-0.0000208  0.0000663 -0.       ]
 [-0.0000167  0.0000714 -0.       ]]
Torque about O [[-0.         0.        -0.0000058]
 [ 0.         0.        -0.0000191]]
```

## 7 · Finite differences with root checks

For a smooth energy, $[E(R+h)-E(R-h)]/(2h)=E'(R)+h^2 E'''(R)/6+O(h^4)$. Energy noise enters as roughly $`\delta E/h`$. Monitor separation from nearby roots on both sides. A gap test is a guard for this short displacement, not a general state assignment. The next chapter treats changes in character.

```python
steps = np.array([.02,.01,.005,.0025,.00125])
fd = []
for h in steps:
    pm = np.array([run(task(s*h))['energy'][1:] for s in [1,-1]])
    assert np.min(np.diff(pm,axis=1))>.005
    fd.append((pm[0,:2]-pm[1,:2])/(2*h))
fd = np.array(fd)
err = abs(fd-analytic)
print('h, S0 derivative, S1 derivative, absolute errors\n',np.c_[steps,fd,err])
richardson = (4*fd[1:]-fd[:-1])/3
print('Analytic',analytic,'extrapolated\n',richardson)
print('Analytic gap slope and numerical counterpart',np.diff(analytic),np.diff(fd[-1]))
assert np.max(np.median(err[-3:],axis=0))<8e-5
fig,ax = plt.subplots(1,2,figsize=(9,3.3),layout='constrained')
for j in range(2):
    ax[j].loglog(steps,err[:,j],'o-',label='central')
    ax[j].loglog(steps[1:],abs(richardson[:,j]-analytic[j]),'s--',label='extrapolated')
    ax[j].set(xlabel='Step (bohr)',ylabel='Absolute error (Eh/bohr)',title=f'Water S{j} · H displacement')
    ax[j].legend()
show(fig)
```

```text
h, S0 derivative, S1 derivative, absolute errors
 [[ 0.02       0.0193689 -0.0843387  0.0000414  0.0000571]
 [ 0.01       0.0194218 -0.0842816  0.0000115  0.       ]
 [ 0.005      0.019435  -0.0842673  0.0000247  0.0000142]
 [ 0.0025     0.0194384 -0.0842637  0.0000281  0.0000178]
 [ 0.00125    0.0194391 -0.0842629  0.0000288  0.0000187]]
Analytic [ 0.0194103 -0.0842816] extrapolated
 [[ 0.0194394 -0.0842625]
 [ 0.0194394 -0.0842626]
 [ 0.0194395 -0.0842626]
 [ 0.0194394 -0.0842626]]
Analytic gap slope and numerical counterpart [-0.1036919] [-0.103702]
```

![Numerical derivative errors on two water surfaces](figures/17-mrsf-gradients-1.png)

## 8 · Diagnose a plateau

In the saved run the last extrapolated slopes approach 0.019439 and −0.084263 Eh per bohr. The analytic slopes differ by about 0.000029 and 0.000019 Eh per bohr. The unusually small S1 error at the second step reflects cancellation. The translational sums are also measurably nonzero. These are unresolved numerical differences, so the check is deliberately limited to the displayed accuracy.

A fourfold error decrease under step halving supports truncation as the limiting error. A plateau calls for a tighter SCF, response threshold or molecular grid. Check translation and torque separately. Richardson cancellation helps only when the leading error scales quadratically. The finite-difference test covers one component on each surface. It does not certify every derivative or a crossing.

Compare [PySCF CPHF](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/scf/cphf.py), [AO overlap and gradient contractions](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/grad/rhf.py) and [the OpenQP paper](https://doi.org/10.1021/acs.jctc.4c01117). **Investigation.** Change the displacement to a normalized antisymmetric stretch. Contract the entire analytic gradient with the direction and compare to two new energies. Keep the direction fixed at the central structure.

[Continue to 18 · Tracking states toward a conical intersection](https://github.com/Dilawars9/inside-dft/blob/main/chapters/18-state-tracking.md)

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
