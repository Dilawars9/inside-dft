# 33 · Benchmarking density functionals on balanced reactions

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-benchmarking/33-functional-benchmarking.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/10-benchmarking/33-functional-benchmarking.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/10-benchmarking/33-functional-benchmarking.ipynb)

[← 32](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [All 68 chapters](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md#find-a-subject)

**Which functional would you choose if one reaction, one metric or one numerical setting changed?** Build a reproducible comparison from molecular coordinates through reference calculations, balanced reaction energies, paired error statistics and measured cost. Revisit all five cases from 09, then add three reactions. No parameter in this chapter is optimized against those results.

The aim is to learn how to make a defensible comparison on a small dataset. Use real restricted singlets at fixed geometries, the same 6-31G basis for every method, and frozen-core CCSD(T) as a finite-basis comparator. The calculation is intentionally small enough to repeat in a CPU notebook. Run the expensive cells once. All controls operate on cached results.

**Run the experiment.** Use Runtime → Run all on a fresh Colab CPU or the [local setup](https://github.com/Dilawars9/inside-dft#run-locally). No repository checkout is needed in Colab. The printed numbers and static plots are saved. Run the control cell to explore the figure.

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
from pyscf import gto, scf, lib, dft
np.set_printoptions(precision=7, suppress=True)
plt.rcParams.update({"figure.dpi": 120, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.titleweight": "bold"})
blue, red, gold = "#125576", "#c34934", "#ba7b0c"
print("PySCF", version("pyscf"), "Libxc", dft.libxc.__version__, "NumPy", np.__version__)
```

```text
PySCF 2.15.0 Libxc 7.1.2 NumPy 2.5.5
```

## 1 · Freeze the question and the systems

Compare PBE, BLYP, PBE0, SCAN and B2PLYP. Use mean absolute error on the eight equally weighted reaction energies as the primary statistic. Also report the signed bias, root mean square and maximum absolute error. Measure time per complete molecular panel, keeping the reference generation separate. For the three legacy development rows and two legacy held-out rows preserve their roles from 09. The extra three cases are additional examples, with no claim that these molecules were absent from the original functionals' training sets.

Specify atom order, units, charge, spin and basis together. The first ten structures match 09. Use a tetrahedral methane, linear hydrogen fluoride, molecular fluorine and a bent oxygen difluoride structure to add steam reforming, HF formation and an oxygen–fluorine reaction. These are rounded geometries. No thermal or vibrational terms enter.

```python
import time
from pyscf import cc
geometry = {
"H2":"H 0 0 0; H 0 0 .741",
"HCN":"H 0 0 -1.065; C 0 0 0; N 0 0 1.153",
"HNC":"H 0 0 -.995; N 0 0 0; C 0 0 1.169",
"CO":"C 0 0 0; O 0 0 1.128",
"H2CO":"C 0 0 0; O 0 0 1.208; H 0 .937 -.584; H 0 -.937 -.584",
"N2":"N 0 0 0; N 0 0 1.098",
"NH3":"N 0 0 .116; H .938 0 -.272; H -.469 .8124 -.272; H -.469 -.8124 -.272",
"H2O":"O 0 0 0; H 0 .757 .586; H 0 -.757 .586",
"CO2":"O 0 0 -1.160; C 0 0 0; O 0 0 1.160",
"H2O2":"O 0 0 0; O 0 0 1.46; H .96 0 -.16; H -.38 .881 1.62",
"CH4":"C 0 0 0; H .63 .63 .63; H .63 -.63 -.63; H -.63 .63 -.63; H -.63 -.63 .63",
"HF":"F 0 0 0; H 0 0 .917",
"F2":"F 0 0 0; F 0 0 1.412",
"OF2":"O 0 0 0; F 0 1.103 .884; F 0 -1.103 .884"}
mols = {key:gto.M(atom=atom,charge=0,spin=0,basis="6-31g",unit="Angstrom",verbose=0)
        for key,atom in geometry.items()}
methods = ["PBE","BLYP","PBE0","SCAN","B2PLYP"]
print("molecule, basis functions, electrons")
for key,m in mols.items():
    print(key,m.nao_nr(),m.nelectron)
```

```text
molecule, basis functions, electrons
H2 4 2
HCN 20 14
HNC 20 14
CO 18 14
H2CO 22 16
N2 18 14
NH3 15 10
H2O 13 10
CO2 27 22
H2O2 22 18
CH4 17 10
HF 11 10
F2 18 18
OF2 27 26
```

## 2 · Turn chemistry into linear algebra

Let $`\nu_{rm}`$ be products minus reactants in reaction $r$, and $`A_{mZ}`$ the number of atoms of element $Z$ in species $m$. Element balance requires $`\nu A=0`$. Also check charge and electron counts. With molecular total energies arranged by method in a matrix $U$, the reaction matrix is $`Y=k\nu U`$, with $k=627.509474$ kcal/mol per hartree.

This map discards any purely elemental energy offset. For a method-dependent matrix of such offsets $B$, $`\nu(U+AB)=\nu U`$. By contrast, changing one molecular energy by $`\delta`$ shifts every reaction containing it by $`k\nu_{rm}\delta`$. Thus even algebraically independent reactions can have correlated numerical errors. The sign of each row fixes the interpretation of bias.

```python
cases = [
 ("HCN → HNC",{"HCN":-1,"HNC":1}),
 ("H₂CO → CO + H₂",{"H2CO":-1,"CO":1,"H2":1}),
 ("N₂ + 3H₂ → 2NH₃",{"N2":-1,"H2":-3,"NH3":2}),
 ("CO + H₂O → CO₂ + H₂",{"CO":-1,"H2O":-1,"CO2":1,"H2":1}),
 ("H₂O₂ + H₂ → 2H₂O",{"H2O2":-1,"H2":-1,"H2O":2}),
 ("CH₄ + H₂O → CO + 3H₂",{"CH4":-1,"H2O":-1,"CO":1,"H2":3}),
 ("H₂ + F₂ → 2HF",{"H2":-1,"F2":-1,"HF":2}),
 ("OF₂ + 2H₂ → H₂O + 2HF",{"OF2":-1,"H2":-2,"H2O":1,"HF":2})]
assert all(set(row)<=set(mols) for _,row in cases)
nu = np.array([[row.get(k,0) for k in mols] for _,row in cases])
A = np.array([np.bincount(m.atom_charges(),minlength=10) for m in mols.values()])
assert not np.any(nu@A)
assert not np.any(nu@np.array([[m.charge,m.nelectron] for m in mols.values()]))
print("rows, independent rows",len(nu),np.linalg.matrix_rank(nu))
print("H₂ coefficients",nu[:,0])
kcal = 627.509474
```

```text
rows, independent rows 8 8
H₂ coefficients [ 0  1 -3  1 -1  3 -1 -2]
```

## 3 · Build the reference independently of the candidates

Start from each RHF determinant. In coupled cluster, write $`|\Psi\rangle=e^{T_1+T_2}|\Phi_0\rangle`$. Left multiplication by the inverse exponential produces $`\bar H=e^{-T}He^T`$. Projecting the Schrödinger equation onto the reference gives the CCSD energy. Projections onto single and double substitutions have zero right-hand side and determine amplitudes. PySCF solves those nonlinear equations and supplies the additional noniterative triples correction.

```math
U_{\rm ref}=E_{\rm RHF}+E_{\rm corr}^{\rm CCSD}+E^{(T)}.
```

Freeze one 1s-like orbital per C, N, O or F. The $`T_1`$ norm below is divided by the square root of the number of active electrons. It flags candidates for closer inspection. No threshold proves the reference exact. Retain the triples contribution separately. Removing it later measures one form of reference sensitivity.

```python
def frozen(m):
    return int(np.count_nonzero(m.atom_charges()>2))

def reference(m):
    hf = scf.RHF(m).run(conv_tol=1e-11)
    assert hf.converged
    job = cc.CCSD(hf,frozen=frozen(m))
    job.conv_tol = 1e-9
    job.conv_tol_normt = 1e-7
    job.kernel()
    assert job.converged
    t1 = np.linalg.norm(job.t1)/np.sqrt(m.nelectron-2*frozen(m))
    return hf.e_tot,job.e_corr,job.ccsd_t(),t1

start = time.perf_counter()
parts = np.array([reference(m) for m in mols.values()])
print("reference seconds",round(time.perf_counter()-start,2))
reference_mol = parts[:,:3].sum(1)
y = kcal*(nu@reference_mol)
triples = kcal*(nu@parts[:,2])
print("largest T1 diagnostic",list(mols)[parts[:,3].argmax()],parts[:,3].max())
for (label,_),value,t in zip(cases,y,triples):
    print(f"{label:24} {value:10.4f}   triples {t:9.4f}")
np.testing.assert_allclose(y[:5],[17.5965312,4.7844281,-16.1653466,-9.0027036,-68.9450442],
                           rtol=0,atol=2e-4)
```

```text
reference seconds 0.93
largest T1 diagnostic CO 0.021100604533427145
HCN → HNC                   17.5965   triples   -0.6619
H₂CO → CO + H₂               4.7844   triples   -1.4932
N₂ + 3H₂ → 2NH₃            -16.1653   triples    2.9342
CO + H₂O → CO₂ + H₂         -9.0027   triples   -3.5761
H₂O₂ + H₂ → 2H₂O           -68.9450   triples    1.7645
CH₄ + H₂O → CO + 3H₂        51.3994   triples   -3.5614
H₂ + F₂ → 2HF              -98.7401   triples    2.6285
OF₂ + 2H₂ → H₂O + 2HF     -158.5522   triples    5.2417
```

## 4 · Give each method the same molecular inputs

Each KS calculation builds $`D=2C_oC_o^T`$ from its own converged orbitals. A common basis and level-2 grid prescription keep inputs comparable. PBE and BLYP use density and gradient. SCAN adds kinetic density. PBE0 adds exact exchange. For B2PLYP, solve the mixed B88/LYP reference, then transform $g=(ia|jb)$ with the active occupied and full virtual columns. With $h=(ib|ja)$ the correction from 31 is

```math
-0.27\sum_{ijab}\frac{g(2g-h)}{\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j}.
```

The dense transformation makes the cost of this particular implementation visible. It is unsuitable for large bases. Timing includes SCF and any post-SCF correction but excludes construction of the molecule objects. Every evaluation starts a fresh driver. Run two passes in reverse orders to reduce simple warm-up effects. Record the spread since timings depend on hardware and load.

```python
def ovov(eri, occupied, virtual):
    """Transform real chemists' AO integrals in four steps. Result indexed iajb."""
    t = np.einsum("pqrs,pi->iqrs",eri,occupied,optimize=True)
    t = np.einsum("iqrs,rj->iqjs",t,occupied,optimize=True)
    t = np.einsum("iqjs,qa->iajs",t,virtual,optimize=True)
    return np.einsum("iajs,sb->iajb",t,virtual,optimize=True)

def pair_energies(g, eo, ev):
    """Ordered occupied-pair energies from real canonical restricted orbitals."""
    g = np.asarray(g)
    eo,ev = np.asarray(eo),np.asarray(ev)
    for energy in (eo, ev):
        if (energy.ndim != 1 or energy.dtype.kind not in "iuf"
                or not np.isfinite(energy).all()):
            raise ValueError("Orbital energies must be real finite vectors")
    eo, ev = eo.astype(float, copy=False), ev.astype(float, copy=False)
    if g.shape != (eo.size,ev.size,eo.size,ev.size) or not eo.size or not ev.size:
        raise ValueError("Use nonempty occupied and virtual spaces with iajb integrals")
    if np.iscomplexobj(g) or not np.all(np.isfinite(g)):
        raise ValueError("Expected real finite integrals")
    gap = ev[None,:]-eo[:,None]
    if not np.all(gap>0):
        raise ValueError("Nonpositive occupied-virtual gap")
    den = gap[:,:,None,None]+gap[None,None,:,:]
    amp = -g/den
    opposite = (amp*g).sum(axis=(1,3))
    same = (amp*(g-g.swapaxes(1,3))).sum(axis=(1,3))
    return opposite,same,amp

def predict(m,method,level=2):
    calc = dft.RKS(m)
    calc.xc = ".53*HF+.47*B88,.73*LYP" if method=="B2PLYP" else method
    calc.grids.level = level
    calc.small_rho_cutoff = 0
    calc.conv_tol = 1e-10
    calc.kernel()
    assert calc.converged
    if method!="B2PLYP":
        return calc.e_tot
    no = m.nelectron//2
    f = frozen(m)
    c,e = calc.mo_coeff,calc.mo_energy
    g = ovov(m.intor("int2e",aosym="s1"),c[:,f:no],c[:,no:])
    os_pair,ss_pair,_ = pair_energies(g,e[f:no],e[no:])
    return calc.e_tot+.27*(os_pair+ss_pair).sum()

def timed_panel(order):
    energies = np.empty((len(mols),len(methods)))
    elapsed = np.empty(len(methods))
    for j in order:
        t = time.perf_counter()
        energies[:,j] = [predict(m,methods[j]) for m in mols.values()]
        elapsed[j] = time.perf_counter()-t
    return energies,elapsed

U,t1 = timed_panel(range(len(methods)))
repeat,t2 = timed_panel(reversed(range(len(methods))))
np.testing.assert_allclose(U,repeat,rtol=0,atol=1e-7)
seconds = np.median([t1,t2],axis=0)
print("seconds for 14 molecules, two passes")
for key,u,v in zip(methods,t1,t2):
    print(key,round(u,3),round(v,3))
prediction = kcal*(nu@U)
errors = prediction-y[:,None]
np.testing.assert_allclose(errors,kcal*(nu@(U-reference_mol[:,None])),atol=1e-8)
print("signed residuals / kcal mol^-1",methods)
print(np.round(errors,3))
```

```text
seconds for 14 molecules, two passes
PBE 1.396 1.423
BLYP 1.3 1.302
PBE0 1.41 1.36
SCAN 2.138 1.859
B2PLYP 2.067 1.722
signed residuals / kcal mol^-1 ['PBE', 'BLYP', 'PBE0', 'SCAN', 'B2PLYP']
[[ -1.18   -1.359  -3.066  -3.132  -0.623]
 [ 16.538  10.572  17.085  13.904   7.022]
 [-23.39  -11.29  -33.64  -26.51  -13.397]
 [-19.093 -16.768 -10.001 -13.315  -7.144]
 [  5.798   8.829  -2.098   2.222  -0.666]
 [ 21.95    8.749  30.907  23.458  12.498]
 [  7.808  12.602  -3.984   1.958  -1.084]
 [ 19.896  27.01   -2.804   9.587   0.672]]
```

## 5 · Derive the scores and inspect their failures

For a method let $`e_r=Y_r-y_r`$. Positive error raises the predicted products-minus-reactants value. A negative reference reaction with a positive error is predicted less exothermic. Define

```math
\bar e=\frac1N\sum_r e_r,\quad
{\rm MAE}=\frac1N\sum_r |e_r|,\quad
{\rm RMS}=\sqrt{\frac1N\sum_r e_r^2},\quad
M=\max_r|e_r|.
```

The triangle inequality gives $`|\bar e|\le\mathrm{MAE}`$. Cauchy–Schwarz gives $`\mathrm{MAE}\le\mathrm{RMS}`$, and each squared residual is bounded by $M^2$. The identity $`\mathrm{RMS}^2=\bar e^2+\mathrm{Var}(e)`$ uses the population variance. Opposite signs can hide large errors in the mean. An extreme case weighs more heavily in the squared score.

Each reaction here counts once. A weighted score would answer a different question. In particular, percentage errors diverge near a thermoneutral reference. The subset weights of GMTKN55 are tied to its own database and are not applied to this panel.

```python
def error_summary(errors):
    """Rows are reactions, columns are methods. Return signed mean, MAE, RMS, max."""
    e = np.asarray(errors,dtype=float)
    if e.ndim!=2 or not e.size or not np.isfinite(e).all():
        raise ValueError("Use a finite, nonempty reaction by method matrix")
    return np.array([e.mean(0),abs(e).mean(0),np.sqrt((e*e).mean(0)),abs(e).max(0)])

bias,mae,rms,worst = error_summary(errors)
np.testing.assert_allclose(rms**2,bias**2+errors.var(0))
assert np.all((abs(bias)<=mae+1e-10)&(mae<=rms+1e-10)&(rms<=worst+1e-10))
print("method, bias, MAE, RMS, maximum / kcal mol^-1, worst case")
for j,name in enumerate(methods):
    print(name,np.round([bias[j],mae[j],rms[j],worst[j]],3),cases[abs(errors[:,j]).argmax()][0])
for part in [slice(0,3),slice(3,5),slice(5,8)]:
    print(part,"MAE",np.round(error_summary(errors[part])[1],3))
```

```text
method, bias, MAE, RMS, maximum / kcal mol^-1, worst case
PBE [ 3.541 14.457 16.427 23.39 ] N₂ + 3H₂ → 2NH₃
BLYP [ 4.793 12.147 13.987 27.01 ] OF₂ + 2H₂ → H₂O + 2HF
PBE0 [-0.95  12.948 17.735 33.64 ] N₂ + 3H₂ → 2NH₃
SCAN [ 1.022 11.761 14.723 26.51 ] N₂ + 3H₂ → 2NH₃
B2PLYP [-0.34   5.388  7.403 13.397] N₂ + 3H₂ → 2NH₃
slice(0, 3, None) MAE [13.702  7.74  17.93  14.515  7.014]
slice(3, 5, None) MAE [12.445 12.798  6.049  7.769  3.905]
slice(5, 8, None) MAE [16.551 16.12  12.565 11.668  4.751]
```

## 6 · Ask which reactions decide a ranking

Deleting reaction $r$ changes the mean absolute error to $`(N\,\mathrm{MAE}-|e_r|)/(N-1)`$. This gives every leave-one-out comparison without another quantum calculation. Compare the result with literal row deletion. One reaction can matter even if its own reference energy is small.

For two methods $A,B$ define $`d_r=|e_{rA}|-|e_{rB}|`$. Their MAE difference is the mean of $d$. Resample reaction indices with replacement and use the same indices for both methods. This retains pairing. Independent draws would erase the covariance term in $`\mathrm{Var}(A-B)=\mathrm{Var}(A)+\mathrm{Var}(B)-2\mathrm{Cov}(A,B)`$.

The panel is small, deliberately selected and shares species. Interpret percentiles as sensitivity to resampling these eight rows. They cannot establish a universal probability of superiority. Choosing the two lowest observed scores after seeing the data adds selection bias.

```python
def paired_mae(errors, first, second, draws=10000, seed=33):
    """Resample matched reaction rows. Return MAE(first) minus MAE(second)."""
    e = np.asarray(errors,float)
    error_summary(e)
    diff = abs(e[:,first])-abs(e[:,second])
    indices = np.random.default_rng(seed).integers(len(e),size=(draws,len(e)))
    return diff[indices].mean(axis=1)

N = len(cases)
loo = (N*mae-abs(errors))/(N-1)
np.testing.assert_allclose(loo,[abs(np.delete(errors,i,axis=0)).mean(0) for i in range(N)])
a,b = np.argsort(mae)[:2]
draws = paired_mae(errors,a,b)
print("lowest MAE, then second",methods[a],methods[b],"difference",mae[a]-mae[b])
print("paired difference percentiles",np.percentile(draws,[2.5,50,97.5]))
print("lowest MAE after dropping each row")
for (label,_),row in zip(cases,loo):
    print(label,methods[row.argmin()])
```

```text
lowest MAE, then second B2PLYP SCAN difference -6.372586381645011
paired difference percentiles [-9.346787  -6.3428102 -3.529907 ]
lowest MAE after dropping each row
HCN → HNC B2PLYP
H₂CO → CO + H₂ B2PLYP
N₂ + 3H₂ → 2NH₃ B2PLYP
CO + H₂O → CO₂ + H₂ B2PLYP
H₂O₂ + H₂ → 2H₂O B2PLYP
CH₄ + H₂O → CO + 3H₂ B2PLYP
H₂ + F₂ → 2HF B2PLYP
OF₂ + 2H₂ → H₂O + 2HF B2PLYP
```

## 7 · Perturb the reference and the grid separately

If $`y^{\rm CCSD}=y^{\rm CCSD(T)}-\Delta_{(T)}`$, then $`e^{\rm CCSD}=e^{\rm CCSD(T)}+\Delta_{(T)}`$. This sign is easy to reverse. The second calculation below instead holds the reference fixed and recomputes SCAN on a finer grid. Differences in numerical resolution, timing and choice of comparator require separate tests.

```python
no_triples = errors+triples[:,None]
np.testing.assert_allclose(no_triples,prediction-kcal*(nu@parts[:,:2].sum(1))[:,None],atol=1e-8)
print("MAE vs CCSD, then CCSD(T)",methods)
print(np.round([abs(no_triples).mean(0),mae],4))
scan3 = np.array([predict(m,"SCAN",3) for m in mols.values()])
grid_change = kcal*(nu@(scan3-U[:,methods.index("SCAN")]))
print("SCAN level 3 minus 2 / kcal mol^-1",np.round(grid_change,5))
print("largest shift",cases[abs(grid_change).argmax()][0])
```

```text
MAE vs CCSD, then CCSD(T) ['PBE', 'BLYP', 'PBE0', 'SCAN', 'B2PLYP']
[[15.192  12.8828 11.8842 12.4963  5.6863]
 [14.4565 12.1474 12.9481 11.7608  5.3882]]
```

```text
SCAN level 3 minus 2 / kcal mol^-1 [-0.14486 -0.02456  0.11769  0.31857  0.15424 -0.02002  0.37281  0.28671]
largest shift H₂ + F₂ → 2HF
```

## 8 · Explore accuracy and cost

Choose one method to inspect its signed reaction errors. Change the metric and the comparator independently. A method is dominated on this plot if another has no larger cost and no larger error, with at least one strict improvement. The vertical coordinate changes with the score. The time axis reflects only the current notebook run.

```python
def benchmark_view(method="B2PLYP",score="MAE",reference_name="CCSD(T)"):
    j = methods.index(method)
    err = errors if reference_name=="CCSD(T)" else no_triples
    yscore = error_summary(err)[{"MAE":1,"RMS":2,"Max":3}[score]]
    fig,(l,r) = plt.subplots(1,2,figsize=(12,4.4),layout="constrained",gridspec_kw={"width_ratios":[1.2,1]})
    l.barh([x[0] for x in cases],err[:,j],color=np.where(err[:,j]<0,blue,red))
    l.axvline(0,color=".35",lw=.8)
    l.invert_yaxis()
    l.set(title=f"{method} vs {reference_name}",xlabel="Signed error / kcal mol⁻¹")
    for k,label in enumerate(methods):
        dom = (seconds<=seconds[k])&(yscore<=yscore[k])&((seconds<seconds[k])|(yscore<yscore[k]))
        r.scatter(seconds[k],yscore[k],s=120 if k==j else 65,label=label,
                  marker="X" if dom.any() else "o",color=[blue,red,gold,"#418468","#885a99"][k])
    r.legend(frameon=False,fontsize=9,loc="upper left",bbox_to_anchor=(1,1))
    r.margins(.14)
    r.set(title="Circles mark undominated runs",xlabel="Measured seconds per panel",
          ylabel=score+" / kcal mol⁻¹")
    plt.show()

benchmark_view()
```

![Signed errors on eight reactions and measured time versus error for five functionals](figures/33-functional-benchmarking-1.png)

```python
display(widgets.interactive(benchmark_view,method=widgets.Dropdown(options=methods,value="B2PLYP"),
        score=widgets.Dropdown(options=["MAE","RMS","Max"]),
        reference_name=widgets.Dropdown(options=["CCSD(T)","CCSD"],description="Reference")))
```

## 9 · Export a checkable reaction table

Keep predictions as well as errors so a new comparator can be substituted without rerunning the candidates. The [saved CSV](https://github.com/Dilawars9/inside-dft/blob/main/benchmarks/reactions-33.csv) uses kcal/mol throughout. Reconstruct it in memory here. Rounding to six decimal places is for interchange only. All scores above use full precision.

```python
from io import StringIO
import csv
stream = StringIO()
writer = csv.writer(stream,lineterminator="\n")
writer.writerow(["reaction","CCSD","CCSD(T)",*methods])
for (label,_),row in zip(cases,np.column_stack([y-triples,y,prediction])):
    writer.writerow([label,*[f"{v:.6f}" for v in row]])
csv_text = stream.getvalue()
print(csv_text,end="")
```

```text
reaction,CCSD,CCSD(T),PBE,BLYP,PBE0,SCAN,B2PLYP
HCN → HNC,18.258437,17.596530,16.416678,16.237689,14.530442,14.464418,16.973120
H₂CO → CO + H₂,6.277663,4.784428,21.322206,15.356743,21.869221,18.688457,11.806687
N₂ + 3H₂ → 2NH₃,-19.099576,-16.165346,-39.554921,-27.455142,-49.804969,-42.674885,-29.562553
CO + H₂O → CO₂ + H₂,-5.426621,-9.002704,-28.095913,-25.770773,-19.004057,-22.317458,-16.146497
H₂O₂ + H₂ → 2H₂O,-70.709591,-68.945044,-63.147277,-60.116538,-71.042654,-66.722617,-69.610873
CH₄ + H₂O → CO + 3H₂,54.960833,51.399405,73.349459,60.148883,82.306250,74.857764,63.897154
H₂ + F₂ → 2HF,-101.368584,-98.740085,-90.932144,-86.137770,-102.723754,-96.781803,-99.823905
OF₂ + 2H₂ → H₂O + 2HF,-163.793885,-158.552178,-138.656331,-131.542616,-161.356674,-148.965371,-157.880627
```

## 10 · Write a conclusion someone else can test

With these 14 molecular geometries, 6-31G and frozen-core CCSD(T) targets, B2PLYP has the lowest eight-reaction MAE, about 5.39 kcal/mol. It remains first after deleting any single row. Its mean signed error is only −0.34 kcal/mol because positive and negative deviations cancel. Its largest miss is about 13.40 kcal/mol for nitrogen hydrogenation. Even the smallest MAE on this panel leaves a substantial individual error.

The runner-up changes from SCAN against CCSD(T) to PBE0 against CCSD. On the same cases the largest SCAN grid change is about 0.37 kcal/mol for HF formation. Reference choice and integration resolution both deserve explicit controls. The cost plot can change across machines. The compact basis, shared species and small sample preclude extrapolating this ordering to general chemical accuracy.

**Final project.** Before looking at new results, define an independent reaction family and a larger basis. Record the primary metric, the tolerated energy error, the cost budget and how failed calculations will be reported. Repeat the comparison while varying one numerical setting at a time. Report changes of the reference and changes of candidate predictions separately. If transferring to weak complexes, add the counterpoise control from 32. A ranking on these reaction energies has no direct claim on barriers, spectra or long-range binding.

**Reading and code.** Compare [the CCSD(T) construction](https://doi.org/10.1016/S0009-2614(89)87395-6), [GMTKN55](https://doi.org/10.1039/C7CP04913G) and [Pernot and Savin on probabilistic performance](https://arxiv.org/abs/2003.00987). Inspect [PySCF CCSD](https://pyscf.org/_modules/pyscf/cc/ccsd.html), [triples](https://pyscf.org/_modules/pyscf/cc/ccsd_t.html#kernel), [grid construction](https://pyscf.org/_modules/pyscf/dft/gen_grid.html) and [Libxc parsing](https://pyscf.org/_modules/pyscf/dft/libxc.html#parse_xc). Return to [09](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-functional-design.md) to distinguish fitting, validation and the choice of reference.

[← 32](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [All 68 chapters](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md#find-a-subject)
