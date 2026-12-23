# 24 · How revPBE, RPBE and PBEsol change water dimer binding

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb)

[← 23](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/23-pw91.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [Functional index →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/README.md)

**Are revPBE and RPBE two spellings of the same functional?** Inspect their exchange laws and the different choices in PBEsol. Rebuild all four PBE-family recipes from scalar inputs, compare the first derivatives with Libxc, then measure the effect on a hydrogen-bonded water dimer.

Use chapter 23 for the two reduced gradients and chapter 06 for the dimer orientation. We evaluate the four recipes on common RHF orbitals for each system. This isolates the effect of changing the energy formula. Interaction energies in this chapter are counterpoise corrected, with fixed monomer geometries.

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

## 1 · Identify the ingredients, including correlation

Start from explicit component identifiers. The two revisions aimed at changing exchange keep PBE correlation. PBEsol changes both pieces. Check the aliases in the installed library rather than inferring their meaning from capitalization.

```python
codes = {"PBE":(101,130),"revPBE":(102,130),"RPBE":(117,130),"PBEsol":(116,133)}
for name,pair in codes.items():
    hybrid,parts = dft.libxc.parse_xc(name)
    print(name,[(int(i),weight) for i,weight in parts])
    assert tuple(int(i) for i,w in parts)==pair and all(w==1 for i,w in parts)
```

```text
PBE [(101, 1), (130, 1)]
revPBE [(102, 1), (130, 1)]
RPBE [(117, 1), (130, 1)]
PBEsol [(116, 1), (133, 1)]
```

## 2 · Compare the enhancement factors analytically

For a closed shell put $`k_F=(3\pi^2n)^{1/3}`$, $`s^2=\sigma/(4k_F^2 n^2)`$ and $`u=\mu s^2/\kappa`$. Multiply local exchange $`\epsilon_x^{\rm LDA}=-3k_F/(4\pi)`$ by one of two functions,

```math
F_{\rm rat}=1+\kappa\frac{u}{1+u},\qquad
F_{\rm exp}=1+\kappa(1-e^{-u}).
```

| Recipe | Exchange | $`\kappa`$ | $`\mu`$ | Correlation $`\beta`$ |
|---|---|---:|---:|---:|
| PBE | Rational | 0.804 | 0.21951497… | 0.06672455… |
| revPBE | Rational | 1.245 | PBE | PBE |
| RPBE | Exponential | 0.804 | PBE | PBE |
| PBEsol | Rational | 0.804 | $10/81$ | 0.046 |

Both start at one and saturate at $`1+\kappa`$. Expand the two forms around zero,

```math
F_{\rm rat}=1+\mu s^2-\frac{\mu^2}{\kappa}s^4+O(s^6),\qquad
F_{\rm exp}=1+\mu s^2-\frac{\mu^2}{2\kappa}s^4+O(s^6).
```

RPBE and PBE have the same limiting value and quadratic coefficient. They differ at fourth order. The RPBE curve lies above PBE for $`s\gt0`$ since $`e^u\gt1+u`$. revPBE raises the rational ceiling. At small positive $s$, RPBE initially rises above revPBE because $`2(0.804)\gt1.245`$. At large $s$ the higher revPBE ceiling wins. We will locate the nonzero crossing.

## 3 · Rebuild correlation and inspect the response constraint

Set $`t^2=\pi k_F s^2/4`$, $`g=(1-\ln2)/\pi^2`$ and use chapter 21's modified PW92 local value $`\epsilon_0`$. The unpolarized PBE correction has the same rational damping pattern as the main PW91 term,

```math
A=\frac{\beta/g}{\exp(-\epsilon_0/g)-1},\quad y=At^2,\quad
H=g\ln\left[1+\frac{\beta}{g}t^2\frac{1+y}{1+y+y^2}\right].
```

At small gradients $`H=\beta t^2+O(t^4)`$. Adding the leading change of exchange per particle gives

```math
\Delta\epsilon_{xc}=\frac{k_F}{4}\left(\pi\beta-\frac{3\mu}{\pi}\right)s^2+O(s^4).
```

The quadratic corrections cancel for $`\mu=\pi^2\beta/3`$. PBE adopts this response condition. PBEsol restores the second-order exchange gradient coefficient $10/81$ and uses a separately chosen correlation coefficient. Its combined gradient correction need not vanish. For a consistent PBEsol computation replacing exchange alone is insufficient.

```python
def pw_unpolarized(n, modified):
    """Unpolarized PW92 correlation per electron for positive total density."""
    A = .0310907 if modified else .031091
    x = (3/(4*np.pi*n))**(1/6)
    P = x*(7.5957+x*(3.5876+x*(1.6382+.49294*x)))
    return -2*A*(1+.21370*x*x)*np.log1p(1/(2*A*P))

def pbe_family(n, sigma, name):
    """Unpolarized exchange and correlation per electron for four PBE variants."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n.real > 0) & (sigma.real >= 0) & np.isfinite(n) & np.isfinite(sigma)):
        raise ValueError("Require positive density and nonnegative gradient square")
    if name not in ("PBE","revPBE","RPBE","PBEsol"):
        raise ValueError("Unknown PBE variant")
    mu = 10/81 if name == "PBEsol" else .2195149727645171
    k = 1.245 if name == "revPBE" else .804
    beta = .046 if name == "PBEsol" else .06672455060314922
    kf = (3*np.pi**2*n)**(1/3)
    u = mu*sigma/(4*k*kf*kf*n*n)
    F = 1-k*np.expm1(-u) if name == "RPBE" else 1+k*u/(1+u)
    ex = -3*kf*F/(4*np.pi)
    e0 = pw_unpolarized(n,True)
    t2 = np.pi*sigma/(16*kf*n*n)
    g = (1-np.log(2))/np.pi**2
    y = (beta/g)*t2/np.expm1(-e0/g)
    ec = e0+g*np.log1p((beta/g)*t2*(1+y)/(1+y+y*y))
    return ex,ec

def gga_partials(recipe,n,sigma):
    """Return energy per electron and volume partials for an analytic GGA recipe."""
    h = 1e-24
    e = sum(recipe(n,sigma))
    dn = np.imag(sum(recipe(n+1j*h,sigma)))/h
    ds = np.imag(sum(recipe(n,sigma+1j*h)))/h
    return e,e+n*dn,n*ds

for mu,beta in [(.2195149727645171,.06672455060314922),(10/81,.046)]:
    print("μ, β and combined coefficient per kF",mu,beta,(np.pi*beta-3*mu/np.pi)/4)
```

```text
μ, β and combined coefficient per kF 0.2195149727645171 0.06672455060314922 -1.3877787807814457e-17
μ, β and combined coefficient per kF 0.12345679012345678 0.046 0.006655177906672374
```

## 4 · Find the crossing and check the partial derivatives

At a fixed density choose the gradient square to give the requested $s$. The ratio to local exchange removes the density prefactor. Bracket the crossing away from zero to avoid selecting the trivial uniform-gas solution. Bisection only needs a sign change and continuity.

To test the implementation independently, send Libxc four rows containing density and its three Cartesian derivatives. The hand-coded recipes use only $n$ and $`\sigma`$. As in chapter 22, complex steps act on the energy per particle and the product rule supplies the derivative of $`n\epsilon`$.

```python
def enhancement(name,s):
    n = .1
    kf = (3*np.pi**2*n)**(1/3)
    ex,_ = pbe_family(n,(2*kf*n*np.asarray(s))**2,name)
    return ex/(-3*kf/(4*np.pi))

def difference(s):
    return enhancement("revPBE",s)-enhancement("RPBE",s)

lo,hi = .5,8.
assert difference(lo)<0<difference(hi)
for _ in range(55):
    mid = (lo+hi)/2
    if difference(mid)>0:
        hi = mid
    else:
        lo = mid
cross = (lo+hi)/2
print("nonzero crossing",cross,"F",enhancement("RPBE",cross))

n = np.geomspace(1e-4,5.,81)
sigma = (np.linspace(0.,6.,81)*2*(3*np.pi**2*n)**(1/3)*n)**2
fields = np.stack([n,np.sqrt(sigma),0*n,0*n])
for name in codes:
    recipe = lambda n,s:pbe_family(n,s,name)
    e,v,_,_ = dft.libxc.eval_xc(name,fields,deriv=1)
    errors = []
    for val,ref in zip(gga_partials(recipe,n,sigma),(e,*v)):
        errors.append(float(np.max(abs(val-ref)/(1+abs(ref)))))
        np.testing.assert_allclose(val,ref,atol=2e-10,rtol=2e-9)
    print(name,"scaled errors",errors)
```

```text
nonzero crossing 2.6005634664377046 F 1.677134680455389
PBE scaled errors [2.7889847291724563e-16, 6.023817848798575e-16, 4.2183562882352585e-13]
revPBE scaled errors [4.1996014747739415e-16, 7.370047883624493e-16, 4.2183562882352585e-13]
RPBE scaled errors [3.151308822455222e-16, 7.060096564996946e-16, 4.2183562882352585e-13]
PBEsol scaled errors [3.332282520109127e-16, 5.471601968591334e-16, 1.9086087987783764e-14]
```

## 5 · Compare the same molecular states in the same basis

Use two water molecules in a fixed donor–acceptor orientation. One donor O–H bond points toward the second oxygen. Move the acceptor rigidly along $z$ so only the oxygen separation $R$ changes. Give both monomers access to the entire dimer basis. In a monomer calculation a ghost centre carries Gaussian functions but no nuclear charge.

The Boys–Bernardi counterpoise interaction is

```math
\Delta E_M(R)=E_M^{AB}(AB)-E_M^{AB}(A)-E_M^{AB}(B).
```

The superscript denotes the basis and the argument the physical nuclei and electrons. Omitting the partner basis from the monomer calculations gives the dimer a variational advantage. Counterpoise addresses basis sharing, while basis incompleteness remains.

For each of the three systems optimize RHF independently. Freeze that system's orbitals across the four energy formulas. Use a common quadrature grid from the real dimer, including for both ghost calculations. At each $R$, the AO centres and basis are identical. Evaluate the AO array once and verify the overlap matrices agree. These are density-functional energies on HF orbitals, often called HF-DFT.

```python
from scipy.constants import physical_constants, Avogadro
kcal = physical_constants["Hartree energy"][0]*Avogadro/4184
def geometry(R,fragment):
    atoms = [("O",(0,0,0)),("H",(0,0,.958)),("H",(.927,0,-.240)),
             ("O",(0,0,R)),("H",(0,.757,R+.586)),("H",(0,-.757,R+.586))]
    labels = ["A"]*3+["B"]*3
    xyz = [(el if lab in fragment else "ghost-"+el,r) for lab,(el,r) in zip(labels,atoms)]
    return gto.M(atom=xyz,basis="6-31g*",unit="Angstrom",verbose=0)

def states(R):
    refs = []
    for part in ("AB","A","B"):
        m = geometry(R,part)
        hf = scf.RHF(m).run(conv_tol=1e-11)
        assert hf.converged
        refs.append(hf)
        np.testing.assert_allclose(hf.get_ovlp(),refs[0].get_ovlp(),atol=2e-12)
    return refs

reference = states(2.91)
for hf in reference:
    print("nuclei charges",hf.mol.atom_charges(),"electrons",hf.mol.nelectron,
          "basis size",hf.mol.nao_nr())
```

```text
nuclei charges [8 1 1 8 1 1] electrons 20 basis size 36
nuclei charges [8 1 1 0 0 0] electrons 10 basis size 36
nuclei charges [0 0 0 8 1 1] electrons 10 basis size 36
```

## 6 · Assemble each total without retaining HF exchange

For a frozen spin-summed density matrix $D$ define a common part $`B=\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}(DJ)+E_{NN}`$. The RHF energy contains $`-\mathrm{Tr}(DK)/4`$ in addition to $B$. Check its removal explicitly before adding GGA energies.

For each model integrate $`E_x`$ and $`E_c`$ separately. Store the vector $`(B,E_x,E_c)`$ for each system, then subtract the two monomer rows. Never subtract component energies that use different prescriptions for the fragment densities.

```python
def calculate(refs,level):
    grid = dft.gen_grid.Grids(refs[0].mol)
    grid.level = level
    grid.build()
    ao = dft.numint.eval_ao(refs[0].mol,grid.coords,deriv=1)
    result = []
    for hf in refs:
        D = hf.make_rdm1()
        J,K = hf.get_jk(dm=D)
        base = np.trace(D@(hf.get_hcore()+.5*J))+hf.mol.energy_nuc()
        np.testing.assert_allclose(base-.25*np.trace(D@K),hf.e_tot,atol=1e-8,rtol=0)
        rho = np.einsum("gi,kgi->kg",ao[0]@D,ao)
        rho[1:] *= 2
        use = rho[0]>1e-12
        n = rho[0,use]
        sigma = (rho[1:,use]**2).sum(axis=0)
        mass = grid.weights[use]*n
        np.testing.assert_allclose(mass.sum(),hf.mol.nelectron,atol=5e-4,rtol=0)
        rows = []
        for name in codes:
            ex,ec = pbe_family(n,sigma,name)
            rows.append([base,mass@ex,mass@ec])
        result.append(rows)
    full,A,B = np.array(result)
    return kcal*(full-A-B)

parts = calculate(reference,2)
print("base, exchange, correlation, total / kcal mol⁻¹")
for name,row in zip(codes,parts):
    print(name,row,row.sum())
np.testing.assert_allclose(parts[:3,2],parts[0,2],atol=1e-9)
np.testing.assert_allclose(parts[:,0],parts[0,0],atol=1e-9)
print("PBEsol exchange with PBE correlation",parts[3,:2].sum()+parts[0,2])
```

```text
base, exchange, correlation, total / kcal mol⁻¹
PBE [ 3.5054429 -6.5102531 -1.8237276] -4.828537860634509
revPBE [ 3.5054429 -5.2034639 -1.8237276] -3.5217486298911584
RPBE [ 3.5054429 -5.4016086 -1.8237276] -3.7198933106206935
PBEsol [ 3.5054429 -7.0023942 -2.0347692] -5.531720486740333
PBEsol exchange with PBE correlation -5.320678888676635
```

### Repeat the subtraction using PySCF's energy driver

A pointwise match cannot catch an omitted nuclear term, a spin factor error in the common energy or an inconsistent fragment sign. Give PySCF each frozen density and the same underlying grid coordinates. Use a separate numerical integrator for each molecule. The explicit energy evaluation does not run an orbital update.

```python
def driver_values(refs):
    grid = dft.gen_grid.Grids(refs[0].mol)
    grid.level = 2
    grid.build()
    values = []
    for hf in refs:
        calc = dft.RKS(hf.mol)
        calc.small_rho_cutoff = 0.
        calc.grids.coords = grid.coords.copy()
        calc.grids.weights = grid.weights.copy()
        D = hf.make_rdm1()
        terms = []
        for name in codes:
            calc.xc = name
            terms.append(calc.energy_tot(dm=D))
        values.append(terms)
    return kcal*(np.array([1.,-1.,-1.])@values)

independent = driver_values(reference)
print("largest interaction difference / kcal mol⁻¹",abs(independent-parts.sum(axis=1)).max())
np.testing.assert_allclose(independent,parts.sum(axis=1),atol=2e-6,rtol=0)
```

```text
largest interaction difference / kcal mol⁻¹ 2.4732216274969687e-11
```

## 7 · Check the cancellation and scan distances

The absolute energies are much larger than the interaction. Repeat the subtraction at two grid levels without changing orbitals. Compare the grid shift with the spread between functionals. A tiny difference of two methods should be treated cautiously if it is comparable with that shift.

Negative energy means attraction relative to the specified separated fragments. Use the sampled points to compare curve shapes. The dimer orientation is fixed and these methods lack a full long-range dispersion description. Chapter 06 introduces nonlocal correlation.

```python
low = calculate(reference,1)
print("level 2 minus level 1 / kcal mol⁻¹",(parts-low).sum(axis=1))
distances = [2.55,2.75,2.91,3.1,3.4,3.8,4.5]
curves = np.array([parts if R==2.91 else calculate(states(R),2) for R in distances])
print("R followed by PBE, revPBE, RPBE, PBEsol / kcal mol⁻¹")
print(np.column_stack((distances,curves.sum(axis=2))))
```

```text
level 2 minus level 1 / kcal mol⁻¹ [-0.0002971 -0.0002897 -0.0011659  0.0000466]
```

```text
R followed by PBE, revPBE, RPBE, PBEsol / kcal mol⁻¹
[[ 2.55      -1.2431317  0.9909006  0.9200723 -2.874788 ]
 [ 2.75      -4.2507159 -2.5686741 -2.7246719 -5.2991001]
 [ 2.91      -4.8285379 -3.5217486 -3.7198933 -5.5317205]
 [ 3.1       -4.6218542 -3.6873963 -3.9098278 -5.0343552]
 [ 3.4       -3.7262638 -3.2288057 -3.4365604 -3.8863074]
 [ 3.8       -2.5716225 -2.3995443 -2.5144172 -2.6340427]
 [ 4.5       -1.3107887 -1.2813492 -1.275827  -1.3586655]]
```

### Read the component differences at 2.91 Å

PBE gives about $-4.829$ kcal/mol. Switching only the rational ceiling to revPBE changes the exchange contribution from $-6.510$ to $-5.203$ kcal/mol. The other terms are identical, so the interaction becomes less attractive by about 1.307 kcal/mol. RPBE instead gives a total near $-3.720$ kcal/mol.

The PBEsol exchange combined with PBE correlation gives about $-5.321$ kcal/mol. Applying the PBEsol correlation change too brings the result to $-5.532$ kcal/mol. That extra $-0.211$ kcal/mol is substantially larger than the grid shifts in this comparison. The largest shift between levels 1 and 2 at this geometry was about 0.0012 kcal/mol. This check concerns quadrature at a single distance. It cannot establish convergence of the Gaussian basis or the accuracy of any binding energy.

## 8 · Move from an enhancement to an interaction curve

Select a functional to highlight it in both panels. The dashed vertical line marks the nonzero revPBE–RPBE crossing. The right marker follows the chosen oxygen separation. A larger enhancement makes the local exchange energy more negative at a given density and gradient. The dimer energy **difference** combines contributions of either sign across three separate densities.

```python
def family_view(model,distance):
    fig,(l,r) = plt.subplots(1,2,figsize=(10.6,3.85),layout="constrained")
    s = np.linspace(0,5,251)
    j = distances.index(distance)
    for i,(name,color) in enumerate(zip(codes,[blue,gold,red,"#42774a"])):
        width = 3.1 if name==model else 1.4
        l.plot(s,enhancement(name,s),label=name,color=color,lw=width)
        y = curves[:,i,:].sum(axis=1)
        r.plot(distances,y,"o-",color=color,lw=width,ms=3)
        if name==model:
            r.scatter(distance,y[j],s=75,zorder=5,color=color)
            title = f"{name} · {y[j]:.2f} kcal/mol"
    l.axvline(cross,ls=":",color=".4")
    l.set(title="Exchange enhancement",xlabel="Reduced gradient s",ylabel="Fₓ")
    l.legend(fontsize=8)
    r.axhline(0,color=".4",ls=":")
    r.set(title=title,xlabel="O–O distance / Å",ylabel="Interaction / kcal mol⁻¹")
    plt.show()

family_view("revPBE",2.91)
```

![Exchange enhancement and counterpoise-corrected water dimer interaction curves](figures/24-revpbe-rpbe-and-pbesol-1.png)

```python
display(widgets.interactive(family_view,model=widgets.Dropdown(options=list(codes),value="revPBE"),
    distance=widgets.SelectionSlider(options=distances,value=2.91,description="O–O / Å",continuous_update=False)))
```

## 9 · What is responsible for the difference?

**PBE versus revPBE or RPBE.** At fixed orbitals the common part and correlation cancel exactly between recipes. Their interaction differences arise entirely from exchange. If each functional were solved self-consistently, the changed density would also affect the other terms.

**PBEsol versus PBE.** Compare the mixed recipe printed in section 6 with the full PBEsol result. Their difference isolates the correlation parameter change at fixed states. A stronger attraction at one point does not establish accuracy. That requires a reference interaction at the same geometry and a basis convergence study.

**Reading and source tour.** Compare [PBE](https://doi.org/10.1103/PhysRevLett.77.3865), [Zhang and Yang's revision](https://doi.org/10.1103/PhysRevLett.80.890), [Hammer, Hansen and Nørskov](https://doi.org/10.1103/PhysRevB.59.7413) and [PBEsol](https://doi.org/10.1103/PhysRevLett.100.136406). See [Boys and Bernardi](https://doi.org/10.1080/00268977000101561) for the fragment basis convention. Trace Libxc's [rational exchange parameters](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/gga_x_pbe.c), [RPBE expression](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/gga_x_rpbe.mpl) and [correlation parameters](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/gga_c_pbe.c) through [PySCF's parser](https://pyscf.org/_modules/pyscf/dft/libxc.html#parse_xc).

[← 23](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/23-pw91.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/semilocal/__init__.py) · [Functional index →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/08-local-and-semilocal-functionals/README.md)
