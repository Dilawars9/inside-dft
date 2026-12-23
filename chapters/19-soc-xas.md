# 19 · Spin–orbit coupling and core excitations

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/19-soc-xas.ipynb) · [Learning path](https://github.com/Dilawars9/inside-dft#learning-path) · [Read on GitHub](https://github.com/Dilawars9/inside-dft/blob/main/chapters/19-soc-xas.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/19-soc-xas.ipynb)

**How do spin-free roots become a spin–orbit spectrum, and how does a core hole change the energy reference?** Build a complex state-interaction Hamiltonian from OpenQP's printed matrix elements for water. Then identify carbon core excitations of HCN from their amplitudes and compare conventional core selection with a relaxed hole–particle calculation.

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

## 1 · State interaction after spin-free response

For a central potential the one-electron spin–orbit interaction has the form $`\xi(r)\mathbf L\cdot\mathbf S`$ with $`\xi(r)=(2c^2r)^{-1}dV/dr`$ in atomic units. For $V=-Z/r$ this gives $Z/(2c^2r^3)$. The ladder expansion $`L_z S_z+(L_+S_-+L_-S_+)/2`$ explains the importance of magnetic sublevels. In many-electron systems the spatial operators act on individual electrons and two-electron terms modify the effective coupling. Use the actual one- and two-electron contributions from [OpenQP](https://doi.org/10.1021/acs.jctc.4c01117).

For $`n_S`$ singlets and $`n_T`$ triplet terms build $`n_S+3n_T`$ basis functions. In this spin-free basis

```math
H_{IJ}=E_I\delta_{IJ}+V^{(1)}_{IJ}+V^{(2)}_{IJ},\qquad H_{JI}=H_{IJ}^* .
```

Sum the **complex amplitudes** before taking a magnitude. Otherwise destructive interference disappears. Diagonalize the Hermitian matrix. The unitary columns predict the weight of each spin-free component.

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
    except (KeyError, ValueError, TypeError, AttributeError):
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

## 2 · Parse the native log with a dimensional check

The driver computes both spin families for `runtype=soc`. Keep Cartesian AOs for the two-electron path. In this release the ordinary energy array at the end contains only the last sector. Use the two state summaries and the SOC table in the log. The printed relative wavenumbers use the spin-free ground state as the zero. The Hartree column uses the internal triplet reference.

```python
import re
socjob = run(deck(task='soc',mult=3,roots=3))
log = socjob['log']
print(next(l.strip() for l in log.splitlines() if 'MODULE: SOC_MRSF' in l))
cm = 219474.63137
ev = 27.211386
terms = {k:float(v) for k,v in re.findall(r'^\s*([ST]\d+)\s+(-\d+\.\d+)\s+',log,re.M)}
print('Term energies',terms)
assert len(terms)==6
labels = [f'S{j}' for j in range(3)]+[f'T{j}(Ms={m})' for j in range(3) for m in ['-1','0','+1']]
diagonal = np.array([terms[name[:2]]-terms['S0'] for name in labels])*cm
def read_soc(log):
    one,two = np.zeros((2,len(labels),len(labels)),complex)
    table = log.split('State_i    State_j')[-1].split('SOC eigenvalues')[0]
    seen = set()
    for line in table.splitlines():
        if ' / ' not in line:continue
        left,right = line.replace('Ms= 0','Ms=0').split(' / ')
        tail = right.split()
        i,j = labels.index(left.strip()),labels.index(tail[0])
        r1,i1,r2,i2,absolute = map(float,tail[1:])
        a,b = complex(r1,i1),complex(r2,i2)
        check(abs(a+b),absolute,atol=2e-4)
        if (j,i) in seen:
            check(a+b,(one[j,i]+two[j,i]).conjugate(),atol=3e-4)
        for M,v in [(one,a),(two,b)]:
            M[i,j],M[j,i] = v,v.conjugate()
        seen.add((i,j))
    assert len(seen)>=27
    return one,two
one,two = read_soc(log)
V = one+two
check(V,V.conj().T,atol=1e-8)
print('First singlet to first triplet, cm⁻¹')
print('one electron',one[0,3:6],'\ntwo electron',two[0,3:6],'\nnet magnitude',abs(V[0,3:6]))
```

```text
MODULE: SOC_MRSF (1e+2e)
Term energies {'S0': -76.3609364927, 'S1': -76.0321423078, 'S2': -75.9738805055, 'T0': -76.0472285179, 'T1': -75.9826436137, 'T2': -75.9764754639}
First singlet to first triplet, cm⁻¹
one electron [27.4325-27.4325j  0.     -0.j     27.4325+27.4325j]
two electron [-9.8521+9.8521j  0.    +0.j     -9.8521-9.8521j]
net magnitude [24.8624401  0.        24.8624401]
```

## 3 · Rebuild the spectrum and a perturbative limit

For one singlet coupling to a well-separated triplet, second-order perturbation theory gives $`\delta E_S=\sum_M |V_{S,T_M}|^2/(E_S-E_T)`$. Generalize the sum to all higher terms. Compare against exact state interaction in this truncated basis and against the native eigenvalues. A small shift can coexist with sizeable individual matrix elements because of a large denominator.

```python
H = np.diag(diagonal)+V
z,U = np.linalg.eigh(H)
check(U.conj().T@U,np.eye(len(z)),atol=1e-10)
check(z.sum(),np.trace(H).real)
table = log.split('Non-SOC ground state is at 0 cm-1')[-1].split('SOC eigenvectors')[0]
native = np.array([float(line.split()[1]) for line in table.splitlines()
                   if re.match(r'^\s*\d+\s+[-\d.]+\s+[-\d.]+\s+[-\d.]+\s*$',line)])
print('Reconstructed, printed and difference (cm⁻¹)\n',np.c_[z,native,z-native])
check(z,native,atol=.002,rtol=0)
second = -np.sum(abs(V[0,3:])**2/diagonal[3:])
print('Ground shift, second order and exact',second,z[0])
print('First triplet range (cm⁻¹)',np.ptp(z[1:4]))
print('Singlet fractions',np.sum(abs(U[:3])**2,axis=0))
```

```text
Reconstructed, printed and difference (cm⁻¹)
 [[   -0.0494834    -0.0495        0.0000166]
 [68850.6837776 68850.6838       -0.0000224]
 [68850.6860564 68850.6861       -0.0000436]
 [68850.9454377 68850.9454        0.0000377]
 [72161.6439516 72161.6439        0.0000516]
 [83025.704749  83025.7047        0.000049 ]
 [83025.7084681 83025.7085       -0.0000319]
 [83025.7363413 83025.7363        0.0000413]
 [84379.6862986 84379.6863       -0.0000014]
 [84379.6863409 84379.6863        0.0000409]
 [84379.7628483 84379.7629       -0.0000517]
 [84948.9824543 84948.9824        0.0000543]]
Ground shift, second order and exact -0.04949252322838593 -0.049483440187266456
First triplet range (cm⁻¹) 0.2616600649780594
Singlet fractions [0.9999994 0.        0.0000008 0.0000003 0.9999721 0.        0.0000017
 0.0000004 0.0000001 0.        0.0000262 0.9999992]
```

## 4 · Phases, degeneracies and observables

Rephasing the basis with diagonal unitary $D$ sends $`H\mapsto D^\dagger H D`$. Eigenvalues and grouped spin weights must survive. Entrywise magnitudes generally violate this equivalence. The water triplet sublevels can be extremely close. Interpret the sum over a near-degenerate group before individual coefficients.

```python
phase = np.exp(1j*np.linspace(0,1.7,len(H)))
check(np.linalg.eigvalsh(phase.conj()[:,None]*H*phase[None,:]),z,atol=1e-8)
print('Largest change when phases are discarded (cm⁻¹)',
      abs(np.linalg.eigvalsh(np.diag(diagonal)+abs(V))-z).max())
print('Ground shift without two-electron terms',np.linalg.eigvalsh(np.diag(diagonal)+one)[0])
```

```text
Largest change when phases are discarded (cm⁻¹) 0.24376906787802
Ground shift without two-electron terms -0.12077367106717896
```

## 5 · Select the carbon core hole in HCN

In a one-hole picture a K-edge transition removes a 1s electron. HCN has 14 electrons. The high-spin reference has eight alpha and six beta electrons. The conventional deck selects occupied orbital 2. OpenQP shifts unwanted **closed** orbital energies in the trial generator and in the occupied Fock block. In the TDA term $`-F_{ii}^\alpha`$ this moves unwanted holes up in energy. Open-shell channels survive. Consequently the first returned positive root need not be a core excitation.

For each normalized compact response vector define the selected-hole weight $`w_{Ik}=\sum_a |X^I_{ka}|^2`$. It is a configuration diagnostic for this specific orbital convention. It is not an oscillator strength. In the length gauge the latter is $`f_{0I}=\tfrac23\Delta E_{0I}\sum_\gamma|\mu^\gamma_{0I}|^2`$ in atomic units.

```python
hcn = 'C 0 0 -0.505994;N 0 0 0.657328;H 0 0 -1.56533'
grid = '[dftgrid]\nrad_npts=96\nang_npts=302'
regular = run(deck(hcn,roots=70,td='ixcore=2',extra=grid))
def hole_weight(d,k):
    X = d['td_bvec_mo'].reshape(len(d['td_energies']),-1,8)
    check(np.sum(X**2,axis=(1,2)),1,atol=2e-5)
    return np.sum(X[:,:,k-1]**2,axis=1)
weight = hole_weight(regular,2)
core = np.flatnonzero(weight>.5)
assert len(core)>=2
def absorptions(d):
    rows = []
    for l in d['log'].splitlines():
        row = l.split()
        if row[:2]==['S0','->'] and row[2].startswith('S'):
            rows.append([int(row[2][1:]),*map(float,row[3:])])
    return np.array(rows)
spec = absorptions(regular)
def extract(rows,indices):
    lookup = {int(r[0]):r[1:] for r in rows}
    return np.array([lookup[k] for k in indices])
sticks = extract(spec,core)
print('Root, selected hole weight, energy (eV), oscillator strength')
print(np.c_[core,weight[core],sticks[:,0],sticks[:,-1]][:6])
check(sticks[:,0],(regular['energy'][core+1]-regular['energy'][1])*ev,atol=2e-4)
f_calc = (2/3)*(sticks[:,0]/ev)*np.sum(sticks[:,1:4]**2,axis=1)
print('Largest discrepancy from rounded dipoles',abs(f_calc-sticks[:,-1]).max())
check(f_calc,sticks[:,-1],atol=.001)
```

```text
Root, selected hole weight, energy (eV), oscillator strength
[[ 51.          0.9999993 285.553886    0.0495   ]
 [ 52.          0.9999989 290.639998    0.       ]
 [ 53.          0.9999972 291.773125    0.       ]
 [ 54.          0.9999985 294.904283    0.       ]
 [ 55.          0.9999996 300.997647    0.       ]
 [ 56.          0.9999995 304.42981     0.       ]]
Largest discrepancy from rounded dipoles 5.987733158806935e-05
```

## 6 · Relax the core hole and change the reference

The supplied ΔCHP-MRSF example uses two orbital swaps, restricted orbital optimization and a new selected index. Reusing these numbers for a different basis, geometry or element could target the wrong state. The integer 7 now labels an open orbital in a rearranged reference. Check the changed reference energy and inspect the response weights. Keep the separate ground-state calculation on the **same** geometry, basis, grid and functional.

Let $`E_{\rm ref}^{\rm CHP}`$ be the constrained open-shell reference. The response energy is $`\omega_I^{\rm CHP}`$, so the total is $`E_I^{\rm CHP}=E_{\rm ref}^{\rm CHP}+\omega_I^{\rm CHP}`$. Compare two zeroes,

```math
\Delta E_I^{\rm internal}=E_I^{\rm CHP}-E_0^{\rm CHP},\qquad
\Delta E_I^{\rm separate}=E_I^{\rm CHP}-E_0^{\rm RKS}.
```

Their difference is a constant independent of $I$. This tests energy bookkeeping. It does not calibrate a spectrum to experiment or reproduce the optimized basis protocol of [Park et al.](https://doi.org/10.1021/acs.jctc.2c00746).

```python
chp_input = deck(hcn,roots=25,guess='swapmo=2,7,8,21',scfopt='rstctmo=True',
                 td='ixcore=7',extra=grid)
chp = run(chp_input)
ground_input = deck(hcn,extra=grid).split('[tdhf]')[0].replace('method=tdhf','method=hf')
ground_input = ground_input.replace('type=rohf','type=rhf').replace('multiplicity=3','multiplicity=1')+grid+'\n'
ground = run(ground_input)['energy'][0]
internal = (chp['energy'][2:]-chp['energy'][1])*ev
separate = (chp['energy'][2:]-ground)*ev
check(separate-internal,(chp['energy'][1]-ground)*ev,atol=1e-10)
print('Reference energies (Eh) regular, CHP, RKS',regular['energy'][0],chp['energy'][0],ground)
print('Internal gap, separate-reference gap (eV), slot 7 weight')
print(np.c_[internal,separate,hole_weight(chp,7)[1:]][:6])
print('Common shift in eV',separate[0]-internal[0])
```

```text
Reference energies (Eh) regular, CHP, RKS -93.07612456261174 -81.93861713050946 -93.36416451561676
Internal gap, separate-reference gap (eV), slot 7 weight
[[290.8837185 289.2576636   0.0000391]
 [290.8837187 289.2576637   0.0000391]
 [294.9209835 293.2949285   0.0002163]
 [300.4367478 298.8106928   0.0000438]
 [304.6795461 303.0534912   0.0000402]
 [304.6795462 303.0534912   0.0000402]]
Common shift in eV -1.626054924764901
```

## 7 · Compare discrete transitions

Plot the conventional core sticks and relaxed-reference sticks using their internal oscillator strengths. Re-referencing the horizontal coordinate changes the energy factor in the oscillator-strength formula. Keep the relaxed sticks on their own internal energy axis here and report the separate-reference energies in the table above. Compare the two components of the lowest bright pair in linear HCN as a group.

```python
rel = absorptions(chp)
fig,ax = plt.subplots(1,2,figsize=(10,3.4),layout='constrained')
for j,t in enumerate(z[1:4]-z[1]):
    ax[0].hlines(t,j-.32,j+.32,lw=3,color='C0')
ax[0].set(xticks=[0,1,2],xlabel='Sublevel by energy rank',ylabel='Relative wavenumber (cm⁻¹)',title='Water · first triplet manifold')
ax[1].vlines(sticks[:,0],0,sticks[:,-1],label='Core selection',color='C0')
ax[1].vlines(rel[:,1],0,rel[:,-1],label='Relaxed CHP',color='C1',ls='--')
ax[1].set(xlabel='Energy from each internal S₀ (eV)',ylabel='Oscillator strength',title='HCN · core-region sticks',xlim=(280,330))
ax[1].legend()
show(fig)
```

![Spin-orbit fine structure in water and core excitations of hydrogen cyanide](figures/19-soc-xas-1.png)

### Read the numbers before assigning lines

The lowest conventional targets with substantial orbital-2 weight occur far into the list. In this run the first is S51. In the relaxed calculation the first pair near 290.88 eV has tiny hole weights on slot 7. The reference already carries the changed occupation, so the original closed-hole criterion does not transfer. The separate RKS zero shifts the same two lines to about 289.26 eV. The change of approximately −1.63 eV is identical for every root. A change in a spacing between lines would require more than changing the zero of energy.

## 8 · Inspect the implementation

For [relativistic MRSF](https://doi.org/10.1021/acs.jctc.2c01036) trace `source/modules/soc_mrsf.F90`. For [X-ray absorption](https://doi.org/10.1021/acs.jctc.2c00746) trace `SinglePoint.ixcore_shift`, the `ixcore_ptr` branch in `source/modules/tdhf_mrsf_energy.F90` and the three input files under `examples/XAS`. The SOC and XAS calculations here are separate experiments. Neither includes vibronic structure or lifetime broadening.

**Investigation.** Increase the number of spin-free SOC terms and check the ground shift. In HCN compare the conventional core weight distribution with the relaxed one. Verify the intended hole by inspecting occupied orbitals before assigning an edge or interpreting a spectral shift.

[Reading guide](https://github.com/Dilawars9/inside-dft/blob/main/REFERENCES.md) · [Study problems](https://github.com/Dilawars9/inside-dft/blob/main/STUDY.md)
