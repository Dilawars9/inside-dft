# T10 · Fractional charge, fractional spin and bond dissociation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T10-fractional-charge-and-spin.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T10-fractional-charge-and-spin.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T10-fractional-charge-and-spin.ipynb)

[← T09](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T09-derivative-discontinuity.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md)

**Why can a functional over-stabilize a shared electron in H₂⁺ and still put stretched H₂ too high?** Measure two different errors on one hydrogen atom. Predict the large-distance molecular limits from the atomic calculations, then test the prediction with explicit two-centre integrals.

We compare Hartree–Fock exchange (HF), PBE and PBE0. The molecular calculation preserves inversion symmetry and uses a restricted orbital for the neutral singlet. We intentionally use STO-3G so the hydrogen fragment has exactly one spatial orbital. This removes radial relaxation from the comparison. The numerical magnitudes depend on the basis.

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

## 1 · Construct a triangular domain of exact ensembles

Use three integer states of an isolated hydrogen nucleus, the empty state and the two degenerate spin projections of one electron. With $`a,b\ge0`$ and $`a+b\le1`$ assign the statistical weights $1-a-b,a,b$. At fixed nuclei the exact ensemble energy is

```math
E(a,b)=(1-a-b)E_0+(a+b)E_1 .
```

The two nonempty states each have one electron. There is no electron pair in any member. Two paths test different properties of the plane.

- **Fractional charge.** Set $(a,b)=(q,0)$ and vary $q$ from zero to one. The energy is linear between successive integer ground states.
- **Fractional spin.** Set $(a,b)=(1-t,t)$ and vary $t$ from zero to one. The mean electron count remains one and the energy is constant for the degenerate spin mixture.

The midpoint of the first path has half an electron on average. The midpoint of the second path has one electron and zero mean spin projection. Drawing these points on the same graph without labelling the axes would conflate different physical questions.

## 2 · Derive the mean-field error by hand

Let $`\phi`$ be the normalized spatial orbital, $`h=\langle\phi|\hat h|\phi\rangle`$ and $`J=(\phi\phi|\phi\phi)`$. The spin densities are $`a|\phi|^2`$ and $`b|\phi|^2`$. For conventional independent fractional occupations, Hartree and Fock exchange give

```math
E_H=\tfrac12(a+b)^2J,\qquad E_x^{\rm HF}=-\tfrac12(a^2+b^2)J,\qquad
E^{\rm HF}=(a+b)h+abJ .
```

Only equal spins exchange. On the charge edge $ab=0$ so HF is exactly linear in this one-orbital example. On the spin edge the spurious opposite-spin product costs $t(1-t)J$. Its maximum is $J/4$ at equal mixing. This term arises when the energy is evaluated on mean occupations. Averaging the three physical integer energies instead would never create an opposite-spin pair.

```python
from pyscf import dft, ao2mo, fci
from scipy.constants import physical_constants
ev = physical_constants["Hartree energy in eV"][0]
atom = gto.M(atom="H 0 0 0",basis="sto-3g",spin=1,verbose=0)
h = scf.hf.get_hcore(atom)[0,0]
J = atom.intor("int2e")[0,0,0,0]
np.testing.assert_allclose(atom.intor("int1e_ovlp"),[[1.]])
def one_orbital_terms(alpha, beta, h, J):
    """Frozen normalized spatial orbital, independent fractional spin occupations."""
    a,b = np.broadcast_arrays(np.asarray(alpha,float),np.asarray(beta,float))
    if not np.all((a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)):
        raise ValueError("Each spin occupation must lie between zero and one")
    return (a+b)*h,.5*(a+b)**2*J,-.5*(a*a+b*b)*J

print("h, J and HF mid-spin error / Eh",h,J,J/4)
print("HF terms at half charge",one_orbital_terms(.5,0,h,J))
print("HF terms at half spin",one_orbital_terms(.5,.5,h,J))
```

```text
h, J and HF mid-spin error / Eh -0.46658184955727544 0.7746059439198982 0.19365148597997456
HF terms at half charge (np.float64(-0.23329092477863772), np.float64(0.09682574298998728), np.float64(-0.09682574298998728))
HF terms at half spin (np.float64(-0.46658184955727544), np.float64(0.3873029719599491), np.float64(-0.19365148597997456))
```

## 3 · Assemble spin-dependent PBE and PBE0

Make one evaluator for any normalized real orbital represented by an AO coefficient vector $c$. At each point compute $`\phi=Xc`$ and $`\nabla|\phi|^2=2\phi\nabla\phi`$. The spin-polarized Libxc input has shape $(2,4,G)$ for spin, value plus three derivatives and grid point. Its return is energy per **total electron**. Integrate against $`(a+b)|\phi|^2`$. Avoid a zero-density quotient by returning zero at the empty endpoint.

For PBE0 use one quarter of Fock exchange, three quarters of PBE exchange and all PBE correlation. We separate the components explicitly. The exact exchange fraction does not multiply the Hartree or correlation terms. Libxc supplies the two semilocal formulas. The occupations, orbital contractions, weights and energy assembly below are our own.

```python
def orbital_data(m,c):
    S = m.intor("int1e_ovlp")
    np.testing.assert_allclose(c@S@c,1.,atol=1e-12)
    one = c@scf.hf.get_hcore(m)@c
    pair = np.einsum("i,j,k,l,ijkl",c,c,c,c,m.intor("int2e",aosym="s1"))
    grid = dft.gen_grid.Grids(m)
    grid.level = 2
    grid.build()
    val = dft.numint.eval_ao(m,grid.coords,deriv=1)@c
    rho = np.vstack((val[0]**2,2*val[0]*val[1:]))
    np.testing.assert_allclose(grid.weights@rho[0],1.,atol=3e-5,rtol=0)
    return one,pair,grid.weights,rho

def methods(data,a,b):
    one,pair,w,rho = data
    linear,H,X = one_orbital_terms(a,b,one,pair)
    base = linear+H
    if a+b == 0:
        return np.zeros(3)
    spin = np.stack((a*rho,b*rho))
    def semilocal(name):
        exc = dft.libxc.eval_xc(name,spin,spin=1,deriv=0)[0]
        return (w*((a+b)*rho[0]))@exc
    x,c = semilocal("GGA_X_PBE"),semilocal("GGA_C_PBE")
    return np.array([base+X,base+x+c,base+.25*X+.75*x+c])

names = ["HF","PBE","PBE0"]
data = orbital_data(atom,np.ones(1))
integer = methods(data,1.,0.)
print("one electron",dict(zip(names,integer.tolist())))
print("integer error relative to h",integer-h)
np.testing.assert_allclose(integer,methods(data,0.,1.),atol=1e-11)
```

```text
one electron {'HF': -0.46658184955727544, 'PBE': -0.4643756632506262, 'PBE0': -0.4665091390209335}
integer error relative to h [0.        0.0022062 0.0000727]
```

## 4 · Isolate curvature from endpoint error

For each method $M$ subtract **its own** endpoints,

```math
d_q(q)=E_M(q,0)-q E_M(1,0),\qquad
d_s(t)=E_M(1-t,t)-E_M(1,0).
```

The vacuum has energy zero here. The absolute error on the charge edge relative to $qh$ is $`d_q(q)+q[E_M(1,0)-h]`$. This decomposition separates an error already present for a whole electron from an additional preference for fractional populations. Negative $`d_q`$ favours distributing charge between equivalent fragments. Positive $`d_s`$ penalizes a spin-symmetric mixture.

```python
x = np.linspace(0.,1.,41)
charge = np.array([methods(data,q,0.) for q in x])-x[:,None]*integer
spin = np.array([methods(data,1-t,t) for t in x])-integer
np.testing.assert_allclose(charge[:,0],0,atol=1e-14)
np.testing.assert_allclose(spin[:,0],J*x*(1-x),atol=1e-14)
np.testing.assert_allclose(spin,spin[::-1],atol=2e-11)
np.testing.assert_allclose(charge[[0,-1]],0,atol=1e-12)
print("midpoint errors per atom / eV")
for i,name in enumerate(names):
    print(name,"charge",ev*charge[20,i],"spin",ev*spin[20,i])
```

```text
midpoint errors per atom / eV
HF charge 0.0 spin 5.269525382109262
PBE charge -1.727514193659916 spin 1.4980013888197072
PBE0 charge -1.2881625686838636 spin 2.3767046387723503
```

Check the spin interface with a second implementation. At half charge and half spin pass explicit alpha and beta density matrices to PySCF's UKS energy evaluator. This evaluates a prescribed density without an SCF update. An unrestricted optimization would be free to change the state under study.

```python
for method in ("PBE","PBE0"):
    calc = dft.UKS(atom)
    calc.xc = method
    calc.grids.level = 2
    calc.small_rho_cutoff = 0.
    for a,b in ((.5,0.),(.5,.5),(1.,0.)):
        dm = np.array([[[a]],[[b]]])
        checked = calc.energy_tot(dm=dm)
        raw = methods(data,a,b)[names.index(method)]
        print(method,a,b,"difference",raw-checked)
        np.testing.assert_allclose(raw,checked,atol=2e-8,rtol=0)
```

```text
PBE 0.5 0.0 difference 0.0
PBE 0.5 0.5 difference 0.0
PBE 1.0 0.0 difference 5.551115123125783e-17
PBE0 0.5 0.0 difference 0.0
PBE0 0.5 0.5 difference 5.551115123125783e-17
PBE0 1.0 0.0 difference 0.0
```

## 5 · Predict two dissociation limits from the atom

In the symmetric gerade orbital of H₂⁺ the single alpha electron puts half its density on each distant site. Relative to neutral H plus a proton the limiting error is $`2d_q(1/2)`$. The exact one-electron ground state remains symmetry-adapted at finite separation. The error is in the energetic preference for sharing relative to separated integer fragments.

For restricted H₂ the same spatial orbital holds one electron of each spin. Each distant atom sees half alpha and half beta. Relative to two neutral H atoms the limiting error is $`2d_s(1/2)`$. For RHF this is $J/2$. A singlet made of two separated open shells requires more than the single doubly occupied orbital.

Use the analytic symmetric coefficient vector $`c=(1,1)/\sqrt{2(1+S_{12})}`$. Symmetry and the minimal basis leave only one even spatial direction. Compute the total molecular energies directly. Include the nuclear repulsion once. For comparison, diagonalize the one-electron problem and solve neutral full CI in the same basis.

```python
def stretch(R):
    m = gto.M(atom=f"H 0 0 {-R/2}; H 0 0 {R/2}",unit="Bohr",basis="sto-3g",verbose=0)
    s = m.intor("int1e_ovlp")[0,1]
    c = np.ones(2)/np.sqrt(2*(1+s))
    env = orbital_data(m,c)
    ion = methods(env,1.,0.)+1/R-integer
    neutral = methods(env,1.,1.)+1/R-2*integer
    X = np.array([[1.,1.],[1.,-1.]])/np.sqrt([2+2*s,2-2*s])
    core = X.T@scf.hf.get_hcore(m)@X
    exact_ion = np.linalg.eigvalsh(core)[0]+1/R-h
    exact_pair = fci.direct_spin1.kernel(core,ao2mo.kernel(m,X),2,(1,1),ecore=1/R)[0]-2*h
    np.testing.assert_allclose(ion[0],exact_ion,atol=1e-12)
    return ion,neutral,exact_ion,exact_pair

distances = [1.4,3.,6.,12.,24.,48.]
molecules = {R:stretch(R) for R in distances}
for R,(ion,pair,ei,ep) in molecules.items():
    print("R",R,"ion",ion,"neutral",pair,"exact within basis",round(ei,7),round(ep,7))
```

```text
R 1.4 ion [-0.0719295 -0.0764984 -0.0754883] neutral [-0.1835506 -0.223313  -0.2212927] exact within basis -0.0719295 -0.2041122
R 3.0 ion [-0.080968  -0.1177009 -0.1081886] neutral [ 0.0478887 -0.0517089 -0.0326842] exact within basis -0.080968 -0.0519931
R 6.0 ion [-0.0063554 -0.0904192 -0.0688428] neutral [0.2880869 0.0968577 0.1400104] exact within basis -0.0063554 -0.0002385
R 12.0 ion [-0.0000017 -0.1061354 -0.0790527] neutral [0.3456325 0.1101031 0.1642685] exact within basis -1.7e-06 -0.0
R 24.0 ion [ 0.        -0.1165532 -0.0868656] neutral [0.3664696 0.1101012 0.1694763] exact within basis 0.0 0.0
R 48.0 ion [ 0.        -0.1217616 -0.090772 ] neutral [0.3768863 0.1101011 0.1720804] exact within basis 0.0 0.0
```

## 6 · Resolve the remaining long-range term

At finite $R$ even nonoverlapping fragments interact. For two well-separated normalized 1s functions the Coulomb integral of the bonding orbital approaches $(J+1/R)/2$. Its one-electron core energy approaches $h-1/R$. Substitute these into the energy expressions with Fock fraction $`a_x`$. The semilocal contributions add over nonoverlapping densities.

```math
\begin{aligned}
E_M({\rm H}_2^+)-E_M({\rm H})&\simeq 2d_q(1/2)+\frac{1-a_x}{4R},\\[0pt]
E_M({\rm H}_2)-2E_M({\rm H})&\simeq 2d_s(1/2)-\frac{a_x}{2R}.
\end{aligned}
```

For the ion, the remote nuclear attraction cancels the proton repulsion, leaving the uncancelled fraction of the Hartree cross term. For the neutral, two attractions plus nuclear repulsion cancel the Hartree cross term, leaving nonlocal exchange. The formulas neglect orbital overlap and finite-tail effects. Check the predicted limits after removing the known leading terms.

```python
fractions = np.array([1.,0.,.25])
pred = np.stack([2*charge[20],2*spin[20]])
for R in (12.,24.,48.):
    ion,pair,_,_ = molecules[R]
    corrected = np.stack([ion-(1-fractions)/(4*R),pair+fractions/(2*R)])
    print(R,"largest corrected residual / Eh",abs(corrected-pred).max())
np.testing.assert_allclose(corrected,pred,atol=3e-5,rtol=0)
```

```text
12.0 largest corrected residual / Eh 3.846128380946556e-06
24.0 largest corrected residual / Eh 1.4694129879533335e-07
48.0 largest corrected residual / Eh 7.511878896693247e-10
```

### Turn the atomic errors into molecular numbers

For PBE the half-charge deviation is about $-1.728$ eV per H. Doubling it predicts a limiting offset of $-3.455$ eV for H₂⁺ relative to separated integer fragments. Equal spin mixing costs about $+1.498$ eV per H, predicting $+2.996$ eV for restricted H₂. At 24 bohr the ionic curve still contains about $`27.21/(4\times24)=0.283`$ eV of long-range repulsion.

PBE0 makes the charge deviation smaller in magnitude in this example, while the spin deviation grows to about 2.377 eV per atom. HF eliminates the charge curvature here but raises the midpoint spin error to about 5.270 eV. Ranking these methods on only one edge would obscure the other error.

## 7 · Test a method on both edges

The first panel uses per-atom errors. The second compares raw molecular offsets from their own separated atom references with the **two-atom** predictions. The grey markers show the exact finite-basis values relative to the corresponding exact fragments. At short bonds the offsets include real chemical binding. Compare them with the asymptotic predictions only at large distance.

```python
def error_view(method,distance):
    i = names.index(method)
    ion,pair,ei,ep = molecules[distance]
    fig,(l,r) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    l.plot(x,ev*charge[:,i],color=blue,label="Charge edge")
    l.plot(x,ev*spin[:,i],color=red,label="Spin edge")
    l.axhline(0,color=".4",ls=":")
    l.set(title=method+" · isolated atom",xlabel="q or t",ylabel="Error per H / eV")
    pos = np.arange(2)
    r.bar(pos-.16,ev*np.array([ion[i],pair[i]]),.32,color=blue,label="At chosen R")
    r.bar(pos+.16,ev*pred[:,i],.32,color=gold,label="Limit from atom")
    r.scatter(pos,ev*np.array([ei,ep]),marker="D",color=".25",s=30,zorder=4,label="Exact in basis")
    r.axhline(0,color=".4",lw=.7)
    r.set_xticks(pos,["H₂⁺","Restricted H₂"])
    r.set(title=f"R = {distance:g} bohr",ylabel="Relative to fragments / eV")
    r.margins(y=.27)
    for ax in (l,r): ax.legend(fontsize=8)
    plt.show()

error_view("PBE",24.)
```

![Fractional-charge and fractional-spin errors in hydrogen compared with molecular dissociation limits](figures/T10-fractional-charge-and-spin-1.png)

```python
display(widgets.interactive(error_view,method=widgets.Dropdown(options=names,value="PBE"),
    distance=widgets.SelectionSlider(options=distances,value=24.,description="R / bohr")))
```

## 8 · What would change in a larger calculation?

**Allow spin symmetry breaking.** An unrestricted determinant can place opposite spins on different sites. That may lower the neutral energy at long range while losing a pure singlet. Inspect $`\langle S^2\rangle`$ and compare with the correlated state before interpreting this as a correction to the functional.

**Enlarge the basis.** The atomic orbitals can relax as the occupations change. A frozen-orbital scan and a relaxed ensemble calculation then answer different questions. The HF straight line on the one-electron charge edge relies on complete equal-spin self-interaction cancellation. It does not imply linearity for general many-electron fragments.

**Reading and source tour.** Compare [the fractional-spin constancy condition](https://doi.org/10.1063/1.2987202), [the flat-plane analysis](https://doi.org/10.1103/PhysRevLett.102.066403) and [fractional electron numbers](https://doi.org/10.1103/PhysRevLett.49.1691). Read [PySCF's UKS energy assembly](https://pyscf.org/_modules/pyscf/dft/uks.html) with [Libxc's spin interface](https://pyscf.org/_modules/pyscf/dft/libxc.html). Continue to [chapter 01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md) to replace the semilocal library calls with explicit formulas for an unpolarized density.

[← T09](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T09-derivative-discontinuity.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md)
