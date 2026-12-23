# T09 · Derivative discontinuities and the fundamental gap

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T09-derivative-discontinuity.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T09-derivative-discontinuity.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T09-derivative-discontinuity.ipynb)

[← T08](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T08-density-scaling.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T10 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T10-fractional-charge-and-spin.md)

**Why do the neutral HOMO and LUMO fail to give the cost of moving an electron between two molecules?** Construct the two slopes of the ensemble energy. In a small H₂ site model we can calculate both the exact interacting gap and the exact auxiliary gap. For molecular fluorine we then compare three self-consistent PBE energies with the neutral orbitals and differentiate the energy directly.

Read T03 for energy slopes, T05 for stationarity and T07 for site densities. We keep the nuclei fixed within each addition and removal calculation. All intermediate energies are in hartree.

**Run the experiment.** Use Runtime → Run all on a fresh Colab CPU or the [local setup](https://github.com/Dilawars9/inside-dft#run-locally). No repository checkout is needed in Colab. The printed numbers and static plots are saved. Run the control cell to move the slider.

```python
import os, sys
from importlib.metadata import version, PackageNotFoundError
os.environ.setdefault("OMP_NUM_THREADS", "1")
if "google.colab" in sys.modules or "COLAB_RELEASE_TAG" in os.environ:
    import subprocess
    from google.colab import output
    output.enable_custom_widget_manager()
    for package, spec in [("pyscf", "2.15.0"), ("ipywidgets", "8.1.7")]:
        try:
            current = version(package)
        except PackageNotFoundError:
            current = None
        if current is None or (package == "pyscf" and current != spec):
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q",
                                   package+"=="+spec])

import numpy as np
import matplotlib.pyplot as plt
import ipywidgets as widgets
from IPython.display import display
from pyscf import gto, scf, lib
np.set_printoptions(precision=7, suppress=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
blue, red, gold = "#125576", "#c34934", "#ba7b0c"
print("PySCF", version("pyscf"), " NumPy", np.__version__)
```

```text
PySCF 2.15.0  NumPy 2.5.5
```

## 1 · Derive the kink by mixing physical charge sectors

Take two widely separated neutral copies. Transferring one electron produces a cation and an anion. At infinite separation the energy cost is

```math
I=E_{N-1}-E_N,\qquad A=E_N-E_{N+1},\qquad
E_g=I-A=E_{N-1}+E_{N+1}-2E_N .
```

This is a vertical fundamental gap. An optical excitation keeps the particle number of one molecule fixed and involves electron–hole interactions. Its energy does not follow from these three numbers.

For an electron reservoir, define an ensemble of adjacent ground states with mean particle number $`N+\delta`$. Minimize the energy over nonnegative sector probabilities with fixed sum one and fixed mean count. The possible energy–number pairs form the convex hull. When the adjacent integers are stable vertices of its lower boundary, the minimizing weights on the right are $`1-\delta,\delta`$. The same argument on the left gives

```math
E(N+\delta)-E_N=
\begin{cases}
-I\delta,&-1\le\delta\le0,\\[0pt]
-A\delta,&0\le\delta\le1 .
\end{cases}
```

Hence $`\mu^-=-I`$ and $`\mu^+=-A`$. Their difference is positive when $`I\gt A`$. A negative affinity can signal that an added electron is unbound. A finite Gaussian basis artificially confines it, so one must check the charged state independently before interpreting a molecular result.

## 2 · Separate the orbital gap and the potential step

For a stationary Kohn–Sham energy depending differentiably on an orbital occupation $`f_i`$, the first-order orbital relaxation term vanishes under orthonormal variations. At fixed orbitals $`\partial P/\partial f_i=c_i c_i^\dagger`$, so $`\partial E/\partial f_i=c_i^\dagger F c_i=\epsilon_i`$. Apply this on each side of the integer.

On removal from the exact ground state the occupied frontier level has $`\epsilon_H^-=-I`$ in the usual energy convention. On addition the newly occupied level has $`\epsilon_L^+=-A`$. In ordinary multiplicative KS theory, with a common reference and limits admitting a constant shift over the system, $`\epsilon_L^+=\epsilon_L^-+\Delta_{xc}`$. Subtraction yields

```math
E_g=(\epsilon_L^--\epsilon_H^-)+\Delta_{xc}.
```

The Hartree contribution changes continuously with the density. An exchange-correlation derivative can jump even though the limiting density is the same. The energy difference between two levels at a fixed particle number is invariant under a common constant. Absolute orbital energies require a consistent gauge. Generalized KS methods with nonlocal operators require a separate interpretation.

```python
from pyscf import ao2mo, fci, dft
from scipy.constants import physical_constants
ev = physical_constants["Hartree energy in eV"][0]

def gap_components(energies, homo, lumo):
    """Vertical energy differences for N-1, N, N+1 and neutral orbital energies."""
    minus,neutral,plus = energies
    I = minus-neutral
    A = neutral-plus
    orbital = lumo-homo
    return I,A,I-A,orbital,(I-A)-orbital

def piecewise(delta,energies):
    I,A = gap_components(energies,0.,0.)[:2]
    return np.where(np.asarray(delta) < 0,-I*np.asarray(delta),-A*np.asarray(delta))
```

## 3 · Solve three charge sectors of H₂ by hand

Use the orthogonalized two-site space of T07. Keep the whole H₂ one-body matrix $h$ fixed, including its hopping. Local site potentials act on the diagonal. The Coulomb operator retains every transformed integral. The site noninteracting reference has the same hopping and a zero site difference by symmetry. Its eigenvalue gap is $`2|h_{LR}|`$.

For one electron take the lowest eigenvalue of $h$. For two electrons use the alpha–beta product matrix from T03. For three electrons choose two alpha and one beta. The alpha pair fills both orbitals, so its energy is the constant

```math
C_\alpha=\mathrm{Tr}(h)+(00|11)-(01|10).
```

The remaining beta electron moves in $h$ and the Coulomb field of the alpha pair. Opposite spins do not exchange. Its two-dimensional Hamiltonian is

```math
H^{(3)}_{pq}=C_\alpha\delta_{pq}+h_{pq}+\sum_{i=0}^1(pq|ii).
```

All three sectors share $1/R$ nuclear energy. We add it explicitly and confirm the resulting energies against the FCI solver. These are exact eigenvalues of a projected model. In particular, its three-electron state does not establish that a free H₂ anion is bound.

```python
def sectors(R):
    m = gto.M(atom=f"H 0 0 {-R/2}; H 0 0 {R/2}",unit="Bohr",basis="sto-3g",verbose=0)
    s,U = np.linalg.eigh(m.intor("int1e_ovlp"))
    X = (U/np.sqrt(s))@U.T
    h = X.T@scf.hf.get_hcore(m)@X
    g = ao2mo.restore(1,ao2mo.kernel(m,X),2)
    H2 = np.kron(h,np.eye(2))+np.kron(np.eye(2),h)+g.transpose(0,2,1,3).reshape(4,4)
    core = np.trace(h)+g[0,0,1,1]-g[0,1,1,0]
    H3 = core*np.eye(2)+h+np.einsum("pqii->pq",g)
    energies = np.array([np.linalg.eigvalsh(H)[0] for H in (h,H2,H3)])+1/R
    for E,ne in zip(energies,[(1,0),(1,1),(2,1)]):
        check,c = fci.direct_spin1.kernel(h,g,2,ne,ecore=1/R)
        np.testing.assert_allclose(E,check,rtol=0,atol=2e-11)
        D = fci.direct_spin1.make_rdm1(c,2,ne)
        np.testing.assert_allclose(D.diagonal(),sum(ne)/2,atol=1e-9)
    levels = np.linalg.eigvalsh(h)
    np.testing.assert_allclose(levels[1]-levels[0],2*abs(h[0,1]))
    return energies,levels

series = {R:sectors(R) for R in (1.4,2.6,4.,6.)}
print("R   I, A, fundamental gap, site KS gap, step / Eh")
for R,(energies,levels) in series.items():
    print(R,np.array(gap_components(energies,*levels)))
```

```text
R   I, A, fundamental gap, site KS gap, step / Eh
1.4 [ 0.5987646 -0.6908294  1.289594   0.7771948  0.5123992]
2.6 [ 0.4538384 -0.3389399  0.7927782  0.2945117  0.4982665]
4.0 [ 0.4369291 -0.2742999  0.7112291  0.089409   0.62182  ]
6.0 [ 0.4604649 -0.2988467  0.7593116  0.0128723  0.7464393]
```

## 4 · Recover the shift as two independent constants

Each adjacent ensemble shares equal left and right populations by symmetry. With fixed hopping the site difference stays zero. A common constant on the two sites is the remaining freedom. Choose it separately to reproduce each slope at the frontier. The left branch adds $`c^-=-I-\epsilon_g^0`$ and the right branch adds $`c^+=-A-\epsilon_u^0`$. The difference is the step of the **site model**. A continuous choice of Hartree potential contributes no jump.

At large $R$ hopping tends to zero. A half-filled noninteracting pair then has a vanishing gap even though adding an electron to a neutral pair of sites costs local repulsion. The missing contribution can be read off as the difference of the two constants.

```python
energies,levels = series[4.]
I,A,gap,orbital,jump = gap_components(energies,*levels)
left,right = -I-levels[0],-A-levels[1]
print("left and right constants",left,right,"step",right-left)
np.testing.assert_allclose(right-left,jump)
for step in (.25,.01,1e-5):
    slopes = piecewise(np.array([-step,step]),energies)/np.array([-step,step])
    np.testing.assert_allclose(slopes,[-I,-A])
    np.testing.assert_allclose(slopes[1]-slopes[0],gap)
```

```text
left and right constants 0.3199202169407085 0.9417402577944134 step 0.6218200408537049
```

## 5 · A vertical molecular calculation with fluorine

Choose the 1.41193 Å equilibrium separation listed by NIST for F₂. The cation, neutral molecule and anion have 17, 18 and 19 electrons. Use a diffuse aug-cc-pVDZ basis in all sectors. The neutral calculation is restricted and both ions use unrestricted doublets. We inspect spin contamination and repeat at two quadrature levels. Convergence of one solution does not establish global stability, experimental accuracy or basis convergence.

```python
def fluorine(charge,level):
    mol = gto.M(atom="F 0 0 0; F 0 0 1.41193",unit="Angstrom",charge=charge,
                spin=abs(charge),basis="aug-cc-pvdz",verbose=0)
    mf = dft.UKS(mol) if charge else dft.RKS(mol)
    mf.xc = "PBE"
    mf.grids.level = level
    mf.conv_tol = 1e-9
    mf.max_cycle = 100
    mf.kernel()
    assert mf.converged
    print(level,charge,mol.nelectron,mf.e_tot,"S²",mf.spin_square()[0])
    return mf

def compare(level):
    plus,neutral,minus = [fluorine(q,level) for q in (1,0,-1)]
    values = np.array([plus.e_tot,neutral.e_tot,minus.e_tot])
    nocc = neutral.mol.nelectron//2
    frontier = neutral.mo_energy[nocc-1:nocc+1]
    print("I, A, ΔSCF gap, orbital gap, difference / eV",
          ev*np.array(gap_components(values,*frontier)))
    return values,frontier,neutral

coarse = compare(1)
molecular,frontier,mf = compare(2)
print("grid change in ΔSCF gap / eV",
      ev*(gap_components(molecular,*frontier)[2]-gap_components(coarse[0],*coarse[1])[2]))
```

```text
1 1 17 -198.79410977998066 S² 0.7512591928289343
```

```text
1 0 18 -199.36017421945104 S² 0
```

```text
1 -1 19 -199.38482747634177 S² 0.7510213297013131
I, A, ΔSCF gap, orbital gap, difference / eV [15.4033981  0.6708493 14.7325488  3.5354566 11.1970922]
```

```text
2 1 17 -198.79412899820488 S² 0.7512595894774172
```

```text
2 0 18 -199.36019521281037 S² 0
```

```text
2 -1 19 -199.38484537142116 S² 0.751021583555314
I, A, ΔSCF gap, orbital gap, difference / eV [15.4034464  0.670765  14.7326814  3.5357796 11.1969018]
grid change in ΔSCF gap / eV 0.00013261237890482136
```

## 6 · Differentiate PBE at the neutral determinant

A smooth semilocal approximation has no explicit constant jump of this kind. Its energy between integers can be curved. Thus the PBE gap from three separate calculations minus its neutral orbital gap is a **discrepancy**. It cannot determine the exact discontinuity.

Test this directly without subtracting two large total energies. Change one occupation in the frozen neutral orbitals by $d$. With $`B=c_i c_i^T`$, the spin-summed density change is $dB$. The linear one-body and Hartree contribution is $`d\,\mathrm{Tr}[B(h+J)]`$, and the quadratic Hartree term is $`d^2\mathrm{Tr}[B J[B]]/2`$. Add the numerical XC change from polarized PBE. Take beta out on the left and put alpha in on the right. At infinitesimal occupation change the frozen orbital slope agrees with the corresponding neutral eigenvalue.

```python
P = mf.make_rdm1()
J = mf.get_j(dm=P)
h = mf.get_hcore()
ni = dft.numint.NumInt()
def xc_energy(pa,pb):
    return ni.nr_uks(mf.mol,mf.grids,"PBE",np.array([pa,pb]))[1]
xc0 = xc_energy(P/2,P/2)

def frozen_change(d):
    i = 8 if d < 0 else 9
    B = np.outer(mf.mo_coeff[:,i],mf.mo_coeff[:,i])
    pa,pb = P/2,P/2
    if d < 0:
        pb = pb+d*B
    else:
        pa = pa+d*B
    return (d*np.trace(B@(h+J))+.5*d*d*np.trace(B@mf.get_j(dm=B))
            +xc_energy(pa,pb)-xc0)

for step in (.01,.001,.0001):
    slopes = np.array([frozen_change(d)/d for d in (-step,step)])
    print(step,"one-sided slopes / Eh",slopes,"errors",slopes-frontier)
np.testing.assert_allclose(slopes,frontier,atol=8e-5,rtol=0)
```

```text
0.01 one-sided slopes / Eh [-0.3508639 -0.2149368] errors [-0.0029282  0.0030613]
0.001 one-sided slopes / Eh [-0.3482278 -0.2176913] errors [-0.0002922  0.0003068]
0.0001 one-sided slopes / Eh [-0.3479642 -0.2179667] errors [-0.0000286  0.0000314]
```

### Read the two gap calculations

At 4 bohr the H₂ site gap from integer energies is about 0.71123 hartree. Only 0.08941 comes from hopping in the auxiliary problem. The required common shift changes by about 0.62182 hartree. The projected Hamiltonian and the site potential convention specify exactly what this number means.

For F₂ on the finer grid the three PBE energies give $`I\approx15.4034`$ eV and $`A\approx0.6708`$ eV. Their difference is about 14.7327 eV, against a neutral orbital gap of 3.5358 eV. Refining the grid changes the integer gap by roughly 0.00013 eV in the saved calculation. The roughly 11.20 eV discrepancy persists. The frozen slopes nevertheless approach the PBE levels as the step decreases. Both observations are consistent with local derivatives that differ from the full integer chords.

## 7 · Compare the slopes interactively

On the first panel the solid line connects separately computed integer energies. For F₂ we draw straight chords between the endpoints. A fractional PBE calculation can depart from those chords. The dashed lines use orbital slopes. For H₂ the levels share the left-hand gauge. For F₂ they are the actual PBE levels. The second panel compares energy differences in electronvolts.

```python
choices = {f"H₂ sites · {R} bohr":pair for R,pair in series.items()}
choices["F₂ · PBE"] = molecular,frontier
def gap_view(system,delta):
    vals,levels = choices[system]
    I,A,fund,orb,dis = gap_components(vals,*levels)
    model = system.startswith("H₂")
    eps = levels-I-levels[0] if model else levels
    d = np.linspace(-1.,1.,101)
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    l.plot(d,ev*piecewise(d,vals),color=blue,label="Integer chords")
    l.plot(d,ev*d*np.where(d<0,eps[0],eps[1]),"--",color=gold,label="Orbital slopes")
    l.scatter(delta,ev*piecewise(delta,vals),color=red,zorder=4)
    l.set(title=system,xlabel="Electron change δ",ylabel="Energy relative to neutral / eV")
    l.legend(fontsize=8)
    bars = r.bar(["Integer gap","Orbital gap","Step" if model else "Difference"],
                 ev*np.array([fund,orb,dis]),color=[blue,gold,red])
    r.bar_label(bars,fmt="%.2f",padding=2)
    r.margins(y=.16)
    r.set(title="Gap decomposition" if model else "PBE comparison",ylabel="Energy / eV")
    plt.show()

gap_view("H₂ sites · 4.0 bohr",.5)
```

![Electron addition and removal slopes and the separation of fundamental and orbital gaps](figures/T09-derivative-discontinuity-1.png)

```python
display(widgets.interactive(gap_view,
    system=widgets.Dropdown(options=list(choices),value="H₂ sites · 4.0 bohr"),
    delta=widgets.FloatSlider(min=-1.,max=1.,step=.05,value=.5,description="δ",continuous_update=False)))
```

## 8 · Audit the comparison

**Reverse the sign of $A$.** An anion lower than the neutral has positive affinity. Treating $`E_{N+1}-E_N`$ as $A$ would increase the computed gap by $2A$. Check the direction of the right-hand slope on the plot.

**Can the F₂ discrepancy be used as a transferable shift?** Changing the functional changes the orbitals, charged-state relaxation and curvature. Even at fixed functional a different geometry or spin state changes the discrepancy. T10 isolates curvature using fractional occupations.

**Reading and source tour.** See [Perdew, Parr, Levy and Balduz](https://doi.org/10.1103/PhysRevLett.49.1691), [Perdew and Levy on orbital gaps](https://doi.org/10.1103/PhysRevLett.51.1884), [the Hubbard dimer discussion](https://doi.org/10.1088/0953-8984/27/39/393001) and the [NIST fluorine constants](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782414&Mask=1000). Follow [PySCF UKS](https://pyscf.org/_modules/pyscf/dft/uks.html) and [`nr_uks`](https://pyscf.org/_modules/pyscf/dft/numint.html#nr_uks).

[← T08](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T08-density-scaling.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T10 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T10-fractional-charge-and-spin.md)
