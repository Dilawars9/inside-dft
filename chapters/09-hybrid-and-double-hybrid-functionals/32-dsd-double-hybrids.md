# 32 · DSD double hybrids and the two spin channels of the HF dimer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb)

[← 31](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [33 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/10-benchmarking/33-functional-benchmarking.md)

**How much of a hydrogen bond comes from a scaled pair sum?** Reuse chapter 30's hydrogen fluoride dimer, solve a different set of orbital equations and decompose the interaction. Implement a specific DSD double hybrid, including a small, explicit two-element D3(BJ) model. Then isolate basis sharing by recomputing both monomers in the dimer basis.

Chapter 31 develops the transformation and perturbation denominators. Chapter 24 derives counterpoise. Here the two spin contributions get different weights. The only molecular elements supported by the dispersion code below are H and F. All calculations use real restricted orbitals.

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

## 1 · Identify the parameter set before doing arithmetic

DSD denotes dispersion-corrected, spin-component-scaled double hybrids. Similar functional names can refer to different parameter sets. This chapter uses the **2013 DSD-BLYP-D3(BJ) frozen-core** convention, with pairwise dispersion only. We spell out each weight because using a software alias from another parametrization would change the benchmark.

```math
\begin{aligned}
E_0 &= E_{NN}+\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}(DJ)
+0.71 E_x^{\rm HF}+0.29 E_x^{\rm B88}+0.54 E_c^{\rm LYP},\\[0pt]
E &= E_0+0.47 E_{\rm OS}+0.40 E_{\rm SS}+E_{\rm D3}.
\end{aligned}
```

$`E_0`$ alone determines the reference orbitals. B2PLYP would use different exchange and correlation fractions even before the pair sums. Reweighting its printed opposite-spin and same-spin energies cannot reconstruct this model. Freeze one occupied F 1s orbital per actual fluorine only when evaluating the perturbative terms. The density and semilocal integrals keep those electrons.

```python
from pyscf import mp
recipe = ".71*HF+.29*B88,.54*LYP"
print(dft.libxc.parse_xc(recipe))
assert np.isclose(dft.libxc.hybrid_coeff(recipe),.71)
def hf_pair(R):
    """Two rigid HF molecules, coordinates in angstrom and F-F distance R."""
    if not np.isfinite(R) or R <= 1.84:
        raise ValueError("Use an F-F separation above 1.84 angstrom")
    d = .917
    t = np.deg2rad(60.)
    return [("F",(0.,0.,0.)), ("H",(0.,0.,d)), ("F",(0.,0.,R)),
            ("H",(d*np.sin(t),0.,R+d*np.cos(t)))]

atoms = hf_pair(2.72)
for row in atoms:
    print(row)
```

```text
((0.71, 0.71, 0), ((106, 0.29), (np.int32(131), 0.54)))
('F', (0.0, 0.0, 0.0))
('H', (0.0, 0.0, 0.917))
('F', (0.0, 0.0, 2.72))
('H', (np.float64(0.7941452952703302), 0.0, np.float64(3.1785000000000005)))
```

## 2 · Recover the spin channels from pair symmetry

Starting from $`D=2C_oC_o^T`$, solve $`FC=SC\epsilon`$ with the occupied orbitals of $`E_0`$. For active occupied $i,j$ and virtual $a,b$ define $`g_{iajb}=(ia|jb)`$, $`h_{iajb}=g_{ibja}`$ and $`\Delta=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j`$. The pair energies for ordered $i,j$ are

```math
P_{ij}^{\rm OS}=-\sum_{ab}\frac{g^2}{\Delta},\qquad
P_{ij}^{\rm SS}=-\sum_{ab}\frac{g(g-h)}{\Delta}
=-\frac12\sum_{ab}\frac{(g-h)^2}{\Delta}.
```

The last equality follows from summing $h^2$ and relabeling $a,b$. It gives two strong tests. With a positive gap every same-spin pair is nonpositive, and $`P_{ii}^{\rm SS}=0`$ because the two-electron integral is invariant to exchanging its electron coordinates. Both spin directions are already included. The sum over ordered pairs counts off-diagonal entries twice relative to a triangular storage convention.

The wavefunction correction uses $`t=-g/\Delta`$. The occupied–virtual transformation below eliminates each AO index in sequence. The axes remain $iajb$ until the sum over axes one and three.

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

def electronic(mol,ncore,check=False):
    calc = dft.RKS(mol)
    calc.xc = recipe
    calc.grids.level = 2
    calc.conv_tol = 1e-11
    calc.kernel()
    assert calc.converged
    no = mol.nelectron//2
    c,e = calc.mo_coeff,calc.mo_energy
    co,cv = c[:,ncore:no],c[:,no:]
    g = ovov(mol.intor("int2e",aosym="s1"),co,cv)
    op,ss,t = pair_energies(g,e[ncore:no],e[no:])
    assert ss.max()<1e-12 and op.max()<1e-12
    np.testing.assert_allclose(np.diag(ss),0.,atol=1e-12)
    if check:
        gap = e[no:][None,:]-e[ncore:no,None]
        den = gap[:,:,None,None]+gap[None,None,:,:]
        square = -.5*((g-g.swapaxes(1,3))**2/den).sum(axis=(1,3))
        np.testing.assert_allclose(ss,square,atol=1e-12)
        ref = mp.MP2(calc,frozen=ncore)
        ref.exclude_t1 = True
        ref.kernel()
        print("active spaces",g.shape,"OS and SS / Eh",op.sum(),ss.sum())
        print("residuals",op.sum()-ref.e_corr_os,ss.sum()-ref.e_corr_ss)
        np.testing.assert_allclose([op.sum(),ss.sum()],[ref.e_corr_os,ref.e_corr_ss],atol=1e-10,rtol=0)
    return np.array([calc.e_tot,op.sum(),ss.sum()])

def molecule(atoms):
    return gto.M(atom=atoms,unit="Angstrom",basis="cc-pvdz",verbose=0)

center = molecule(atoms)
example = electronic(center,2,True)
print("E0 and two scaled terms / Eh",example*np.array([1.,.47,.40]))
```

```text
active spaces (8, 28, 8, 28) OS and SS / Eh -0.32558622638049806 -0.11811315381014006
residuals 1.6653345369377348e-16 1.3877787807814457e-17
E0 and two scaled terms / Eh [-200.4613384   -0.1530255   -0.0472453]
```

## 3 · Recover environment-dependent dispersion coefficients

In D3 the effective $`C_6^{AB}`$ changes with the coordination of both atoms. Compute the smooth coordination number

```math
N_A=\sum_{B\ne A}\frac{1}{1+\exp\{-16[(r_A+r_B)/R_{AB}-1]\}} .
```

The scaled covalent radii are $4/3$ times 0.32 Å and 0.64 Å for H and F. Convert to bohr before taking the ratio with PySCF coordinates. For each element the reference table supplies two environments $`N_{Ai}^{\rm ref}`$ and a $`2\times2`$ table $T^{AB}$ for each element pair.

```math
p_{Ai}=\frac{\exp[-4(N_A-N_{Ai}^{\rm ref})^2]}
{\sum_k\exp[-4(N_A-N_{Ak}^{\rm ref})^2]},\qquad
C_6^{AB}=p_A^T T^{AB}p_B.
```

A joint Gaussian on the two differences factorizes into these normalized weights. Subtracting the largest exponent leaves the ratio invariant. The hydrogen table lists the bonded environment first. Fluorine lists the isolated atom first. Keep that ordering even after sorting the atom pair. Transposing a mixed table incorrectly can still yield a plausible attractive energy.

## 4 · Reduce Becke–Johnson damping for this fit

The general pair term for power $m$ is $`-s_m C_m/[R^m+(a_1 R_0+a_2)^m]`$, where $`R_0=\sqrt{C_8/C_6}`$. In this parameter set $`s_8=0`$ and $`a_1=0`$. Thus the reference ratio drops out altogether,

```math
E_{\rm D3}=-0.57\sum_{A\lt B}\frac{C_6^{AB}}{R_{AB}^6+5.4^6}.
```

The sum is over unique atom pairs. At $R=5.4$ bohr the damped contribution is half the undamped value at fixed coefficient. No three-body term enters this convention. The teaching routine assumes a small isolated system and sums all distances without a periodic neighbor list.

```python
def hf_d3(numbers, xyz):
    """2013 DSD-BLYP pairwise D3(BJ) in hartree for compact H/F systems in bohr."""
    z = np.asarray(numbers)
    xyz = np.asarray(xyz,float)
    if z.ndim!=1 or xyz.shape!=(len(z),3) or not np.all(np.isin(z,[1,9])):
        raise ValueError("Supply H and F atomic numbers with one position each")
    d = np.linalg.norm(xyz[:,None]-xyz[None,:],axis=-1)
    np.fill_diagonal(d,np.inf)
    if np.any(d<1e-8) or not np.all(np.isfinite(xyz)):
        raise ValueError("Invalid positions")
    rc = (4/3)*np.where(z==1,.32,.64)/.529177210903
    contacts = 1/(1+np.exp(-16*((rc[:,None]+rc)/d-1)))
    np.fill_diagonal(contacts,0.)
    cn = contacts.sum(axis=1)
    # simple-dftd3 v1.2.1 reference.f90, first two environments for H and F
    ref = {1:np.array([.9118,0.]),9:np.array([0.,.9982])}
    c6 = {(1,1):[[3.0267,4.7379],[4.7379,7.5916]],
          (1,9):[[5.1616,4.2672],[7.7441,6.3000]],
          (9,9):[[9.6916,8.2739],[8.2739,7.1341]]}
    def weight(i):
        u = -4*(cn[i]-ref[z[i]])**2
        w = np.exp(u-u.max())
        return w/w.sum()
    total = 0.
    for i,j in zip(*np.triu_indices(len(z),1)):
        if z[i]>z[j]:
            i,j = j,i
        coeff = weight(i)@c6[z[i],z[j]]@weight(j)
        total -= .57*coeff/(d[i,j]**6+5.4**6)
    return total

def dispersion(atoms):
    real = molecule(atoms)
    return hf_d3(real.atom_charges(),real.atom_coords())

z,r = center.atom_charges(),center.atom_coords()
d3 = hf_d3(z,r)
print("dimer D3 / Eh",d3)
# Independent simple-dftd3 1.2.1 two-body reference, parameters above.
np.testing.assert_allclose(d3,-.00046937037339527205,rtol=0,atol=2e-12)
order = [1,3,2,0]
np.testing.assert_allclose(hf_d3(z[order],r[order]+2.),d3,atol=1e-14)
print("isolated monomer D3 / Eh",dispersion(atoms[:2]))
```

```text
dimer D3 / Eh -0.00046937037339525974
isolated monomer D3 / Eh -9.924549749845351e-05
```

## 5 · Distinguish basis centers from atoms

Define $`\Delta E=E_{AB}-E_A-E_B`$ with monomer internal coordinates fixed. In the counterpoise calculation $`E_A`$ retains basis functions on fragment B without its nuclear charges or electrons. With the superscript denoting the basis,

```math
\Delta E_{\rm CP}-\Delta E_{\rm own}
=(E_A^A-E_A^{AB})+(E_B^B-E_B^{AB}).
```

For this method apply the identity separately to $`E_0`$, OS and SS. The variational argument for the reference does not bound the individual perturbative increments. A ghost center can add virtual orbitals, but it supplies no core to freeze and no atom to the D3 calculation. The dispersion difference is identical for both basis conventions. Recompute the two isolated D3 energies so changes of intramolecular $`C_6`$ on complex formation are retained.

```python
def monomer(atoms,which):
    rows = [(element if i//2==which else "ghost-"+element,pos)
            for i,(element,pos) in enumerate(atoms)]
    m = molecule(rows)
    assert m.nelectron==10 and np.count_nonzero(m.atom_charges())==2
    return m

first,second = atoms[:2],atoms[2:]
free = electronic(molecule(first),1)+electronic(molecule(second),1)
free_d3 = dispersion(first)+dispersion(second)
kcal = 627.509474
def interaction(R):
    pair = hf_pair(R)
    ab = example if R==2.72 else electronic(molecule(pair),2)
    ghosts = sum(electronic(monomer(pair,i),1) for i in range(2))
    dd = dispersion(pair)-free_d3
    return kcal*np.array([np.r_[ab-free,dd],np.r_[ab-ghosts,dd]])

radii = [2.45,2.60,2.72,2.9,3.2,3.6,4.2]
raw = np.array([interaction(R) for R in radii])
coef = np.array([1.,.47,.40,1.])
weighted = raw*coef
totals = raw@coef
print("R / Å, own basis, counterpoise, shift / kcal mol^-1")
print(np.column_stack([radii,totals,totals[:,1]-totals[:,0]]))
print("At 2.72 Å, weighted reference, OS, SS and D3, own then CP")
print(weighted[2])
np.testing.assert_allclose(raw[:,0,-1],raw[:,1,-1],atol=1e-14)
```

```text
R / Å, own basis, counterpoise, shift / kcal mol^-1
[[ 2.45      -6.0984519 -2.2022049  3.896247 ]
 [ 2.6       -7.5258013 -4.1683364  3.3574649]
 [ 2.72      -7.6244773 -4.6818866  2.9425907]
 [ 2.9       -6.9777343 -4.5799347  2.3977996]
 [ 3.2       -5.2788308 -3.5662513  1.7125795]
 [ 3.6       -3.2378734 -2.2573518  0.9805216]
 [ 4.2       -1.5070553 -1.1988182  0.3082371]]
At 2.72 Å, weighted reference, OS, SS and D3, own then CP
[[-6.8549334 -0.2988139 -0.3007507 -0.1699794]
 [-4.558829   0.1791198 -0.132198  -0.1699794]]
```

## 6 · Which coefficient controls the interaction?

At fixed reference orbitals the energy is affine in the post-SCF weights. Let $`\Delta O`$ and $`\Delta S`$ be the unweighted spin contributions. Then

```math
\delta\Delta E=\Delta O\,\delta c_{\rm OS}+\Delta S\,\delta c_{\rm SS}.
```

If both terms are small, fitting the weights to this interaction is poorly informative. For a full scan, the design matrix $A$ has one column per unweighted spin term and one row per separation. A singular value near zero identifies a combination of coefficients poorly distinguished by the scan. The right singular vector with the smallest singular value minimizes $`\|A v\|`$ over unit changes. This is a sensitivity analysis. No weights are fitted.

```python
design = raw[:,1,1:3]
_,sv,vt = np.linalg.svd(design,full_matrices=False)
print("singular values",sv,"ratio",sv[0]/sv[-1])
print("least sensitive direction, arbitrary overall sign",vt[-1])
for step in [.01,.1]:
    change = raw[:,1]@(coef+np.r_[0.,step*vt[-1],0.])-totals[:,1]
    np.testing.assert_allclose(np.linalg.norm(change),step*sv[-1],atol=1e-12)
print("effect of turning off SS at fixed orbitals / kcal mol^-1",-weighted[:,1,2])
```

```text
singular values [1.3178894 0.1364705] ratio 9.656954657732063
least sensitive direction, arbitrary overall sign [0.6440074 0.7650193]
effect of turning off SS at fixed orbitals / kcal mol^-1 [ 0.2448441  0.1754503  0.132198   0.0848527  0.0384601  0.0102836
 -0.0025063]
```

## 7 · Explore a controlled change

The dashed curve retains the published coefficients. Change one multiplier or switch the basis convention. The bars show the new weighted interaction contributions at a selected distance. Changing the same-spin coefficient to zero produces a diagnostic variant. A published opposite-spin-only double hybrid generally has separately optimized parameters.

```python
def dsd_view(R=2.72,os_scale=.47,ss_scale=.40,cp=True):
    i,j = radii.index(R),int(cp)
    terms = raw[:,j]*np.array([1.,os_scale,ss_scale,1.])
    fig,(l,r) = plt.subplots(1,2,figsize=(10.8,3.7),layout="constrained")
    l.plot(radii,terms.sum(1),"o-",color=blue,label="Selected weights")
    l.plot(radii,totals[:,j],"--",color=gold,label="2013 fit")
    l.axvline(R,color=".6",ls=":")
    l.legend(frameon=False)
    l.set(xlabel="F–F distance / Å",ylabel="Interaction / kcal mol⁻¹",
          title="Counterpoise" if cp else "Own fragment bases")
    r.barh(["Reference","OS","SS","D3"],terms[i],color=[blue,red,gold,"#418468"])
    r.axvline(0,color=".4",lw=.8)
    r.set(xlabel="Contribution / kcal mol⁻¹",title=f"Sum at {R:g} Å = {terms[i].sum():.3f}")
    plt.show()

dsd_view()
```

![DSD-BLYP dimer interaction and reference, opposite-spin, same-spin and D3 contributions](figures/32-dsd-double-hybrids-1.png)

```python
display(widgets.interactive(dsd_view,R=widgets.SelectionSlider(options=radii,value=2.72,description="F–F / Å"),
    os_scale=widgets.FloatSlider(min=0,max=.8,step=.01,value=.47,description="OS"),
    ss_scale=widgets.FloatSlider(min=0,max=.8,step=.01,value=.40,description="SS"),
    cp=widgets.Checkbox(value=True,description="Counterpoise")))
```

## 8 · Read the decomposition

At 2.72 Å, counterpoise changes the interaction from about −7.6245 to −4.6819 kcal/mol. Of the +2.9426 kcal/mol shift, roughly +2.2961 comes from the first-stage energy. The scaled opposite-spin contribution changes from −0.2988 to +0.1791 kcal/mol. A difference of three negative correlation energies can have either sign. The D3 contribution stays at −0.1700 kcal/mol because the real atom coordinates are unchanged.

With counterpoise, deleting the same-spin term weakens the interaction here by about 0.1322 kcal/mol. The two singular values differ by a factor near 9.66. Moving the weights along the least sensitive direction perturbs the scan much less than the perpendicular move of identical length. A fit to many distances of one complex can still leave a poorly determined parameter combination.

**Extension.** Repeat at two separations with aug-cc-pVDZ. Estimate the size of the dense AO integral array before allocation. Compare the change of the counterpoise shift with the change of the dispersion term, which uses only atomic identities and positions. The rigid scan provides no vibrational zero-point correction or optimized binding energy.

**Reading and code.** Compare [Kozuch and Martin's 2013 parametrization](https://doi.org/10.1002/jcc.23391), [the D3 model](https://doi.org/10.1063/1.3382344), [BJ damping](https://doi.org/10.1002/jcc.21759) and [Boys–Bernardi counterpoise](https://doi.org/10.1080/00268977000101561). Check the H and F entries in [simple-dftd3 1.2.1](https://github.com/dftd3/simple-dftd3/blob/v1.2.1/src/dftd3/reference.f90) and the [rational damping implementation](https://github.com/dftd3/simple-dftd3/blob/v1.2.1/src/dftd3/damping/rational.f90). Trace [Libxc B88](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_x_b88.mpl), [LYP](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_c_lyp.mpl) and the [PySCF spin decomposition](https://pyscf.org/_modules/pyscf/mp/mp2.html#kernel).

[← 31](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [33 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/10-benchmarking/33-functional-benchmarking.md)
