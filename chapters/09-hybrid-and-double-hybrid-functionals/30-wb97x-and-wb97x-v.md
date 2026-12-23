# 30 · ωB97X and ωB97X-V in a hydrogen-bonded dimer

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb)

[← 29](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [31 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md)

**Can we obtain ωB97X-V by adding VV10 to ωB97X?** Rebuild both functionals on the same molecular orbitals and make that proposed shortcut a numerical control. Resolve the energy difference into changes in Fock exchange, fitted semilocal terms and nonlocal correlation.

Use the hydrogen fluoride dimer, with a linear donor F–H···F axis and a tilted acceptor. The label HF in a formula for exchange denotes Hartree–Fock. Coordinates are in ångström and all internal equations use atomic units. Chapters 05, 06 and 28 explain the range split, VV10 variation and screened exchange integrals.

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

## 1 · Decode the mixing convention

Split $1/r$ using $`\mathrm{erfc}(\omega r)`$ and $`\mathrm{erf}(\omega r)`$. Write the exact-exchange fraction at separation $r$ as $`a_L+\beta\,\mathrm{erfc}(\omega r)`$. Then $`a_S=a_L+\beta`$ at the origin and $`a_L`$ survives at infinity. Both recipes have $`\omega=0.3`$ inverse bohr and $`a_L=1`$. Their negative increments leave different short-range fractions.

For real occupied orbitals set $`D=2C_o C_o^T`$ and $`K^w_{\mu\nu}=\sum_{\lambda\eta}D_{\lambda\eta}(\mu\lambda|\nu\eta)_w`$. Each spin contributes half of the total density. With the usual exchange pair factor the nonlocal orbital energy is

```math
E_x^{\rm orb}=-\frac14\mathrm{Tr}\{D[a_L K^{\rm full}+\beta K^{\rm SR}]\}.
```

The two appearances of $D$ give the potential $`-(a_L K^{\rm full}+\beta K^{\rm SR})/2`$. Keep the Hartree term unscreened. Libxc reports the range and coefficients but leaves the orbital integrals to PySCF.

```python
names = ["WB97X","WB97X_V"]
for name in names:
    omega,long,increment = dft.libxc.rsh_coeff(name)
    print(name, "ID",int(dft.libxc.parse_xc(name)[1][0][0]),
          "omega, short, long",omega,long+increment,long,
          "nonlocal",dft.libxc.nlc_coeff(name))
np.testing.assert_allclose(dft.libxc.rsh_coeff(names[1]),[.3,1.,-.833])
assert dft.libxc.nlc_coeff(names[1])[0][0]==(6.,.01)
```

```text
WB97X ID 464 omega, short, long 0.3 0.157706 1.0 nonlocal ()
WB97X_V ID 466 omega, short, long 0.3 0.16700000000000004 1.0 nonlocal (((6.0, 0.01), 1),)
```

## 2 · Integrate the short-range uniform-gas exchange

The screened local factor multiplying the exchange polynomial differs from the WPBEh model of 28. Derive it from two occupied Fermi spheres as in 20. For momentum transfer $q$ put $`x=q/(2k_F)`$ and $`k_F=(3\pi^2n)^{1/3}`$. Two spherical caps of height $`k_F(1-x)`$ give the fractional overlap $P(x)=1-3x/2+x^3/2$ for $`0\le x\le1`$.

The Fourier transform of the erfc kernel is $`4\pi[1-\exp(-q^2/(4\omega^2))]/q^2`$. Radial measure cancels $q^{-2}$. Divide by the full Coulomb result, using $`\int_0^1P(x)dx=3/8`$. With $`t=k_F/\omega`$,

```math
A(t)=\frac83\int_0^1P(x)\left[1-e^{-t^2x^2}\right]dx.
```

Integrate the three monomials separately. The first integral of the Gaussian is $`\sqrt{\pi}\,\mathrm{erf}(t)/(2t)`$. Substitution $u=t^2x^2$ gives $(1-e^{-t^2})/(2t^2)$ for the linear moment and $[1-(1+t^2)e^{-t^2}]/(2t^4)$ for the cubic moment. Combining them with $a=1/(2t)$ gives

```math
A=1-\frac{8a}{3}\left[\sqrt\pi\,\mathrm{erf}(t)+
2a\left((1-2a^2)(e^{-t^2}-1)-\tfrac12\right)\right].
```

In a dilute tail the last expression subtracts large terms. For $`t\lt1`$ instead integrate the exponential series. Term $`j\ge1`$ is $(-1)^{j+1}t^{2j}/j!$ times $8/3$ times the moment $1/(2j+1)-3/(4j+4)+1/(4j+8)$. Check both branches against direct quadrature.

```python
def sr_ratio(t):
    """Uniform short-range exchange fraction at t=kF/omega."""
    from scipy.special import erf
    t = np.asarray(t,dtype=float)
    if np.any(t < 0) or not np.all(np.isfinite(t)):
        raise ValueError("Expected finite nonnegative kF/omega")
    out = np.zeros_like(t)
    small = t < 1
    q = t[small]**2
    power = np.ones_like(q)
    for j in range(1,17):
        power *= -q/j
        out[small] -= (8/3)*power*(1/(2*j+1)-1.5/(2*j+2)+.5/(2*j+4))
    u = t[~small]
    a = .5/u
    out[~small] = 1-(8/3)*a*(np.sqrt(np.pi)*erf(u)
                             +2*a*((1-2*a*a)*np.expm1(-u*u)-.5))
    return out

from scipy.integrate import quad
for t in [0.,1e-4,.999,1.,2.,30.]:
    integral = quad(lambda x: (8/3)*(1-1.5*x+.5*x**3)*(-np.expm1(-(t*x)**2)),0,1)[0]
    print(t, float(sr_ratio(t)), integral)
    np.testing.assert_allclose(sr_ratio(t),integral,atol=2e-13,rtol=0)
```

```text
0.0 0.0 0.0
0.0001 1.1111111094444439e-09 1.1111111094444445e-09
0.999 0.09638169957090409 0.09638169957090414
1.0 0.09654935171923351 0.09654935171923304
2.0 0.27688275097422377 0.2768827509742236
30.0 0.9234456724700429 0.9234456724700428
```

## 3 · Build the three B97 polynomials

For a closed shell define $`\sigma=|\nabla n|^2`$ and $`X=(\sigma/4)/(n/2)^{8/3}`$. This is the squared reduced spin gradient. The opposite-spin average of the two equal values is also $X$. Each enhancement uses a different saturation scale,

```math
u_\gamma=\frac{\gamma X}{1+\gamma X},\qquad
P_\gamma(X)=\sum_j c_j u_\gamma^j .
```

The scales for exchange, same-spin and opposite-spin correlation are 0.004, 0.2 and 0.006. Set $`e_s=\epsilon_{\rm PW92}(n/2,1)`$, the sum of the two density-weighted polarized contributions, and $`e_o=\epsilon_{\rm PW92}(n,0)-e_s`$. The complete grid expression per electron is

```math
\epsilon_{\rm grid}=
-\frac{3k_F}{4\pi}A(t)P_x(X)+e_s P_s(X)+e_oP_o(X).
```

Use the original PW92 endpoint constants of chapter 21. The constant coefficient of exchange is $`1-a_S`$ in each fit. An additional multiplication by that complement would count the weight twice. The correlation constants for the V fit also change. The arrays below are in ascending order.

```python
def pw92_limit(n, polarized):
    """Original PW92 constants, unlike the modified PBE endpoints."""
    if polarized:
        A,a,b,c,d,e = .015545,.20548,14.1189,6.1977,3.3662,.62517
    else:
        A,a,b,c,d,e = .031091,.21370,7.5957,3.5876,1.6382,.49294
    x = (3/(4*np.pi*n))**(1/6)
    return -2*A*(1+a*x*x)*np.log1p(1/(2*A*x*(b+x*(c+x*(d+x*e)))))

def wb97(n, sigma, variant):
    """Unpolarized semilocal energy components per electron for positive n."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n>0)&(sigma>=0)&np.isfinite(n)&np.isfinite(sigma)):
        raise ValueError("Positive density and nonnegative gradient square required")
    if variant=="WB97X":
        cx = [.842294,.726479,1.04760,-5.70635,13.2794]
        cs = [1.,-4.33879,18.2308,-31.7430,17.2901]
        co = [1.,2.37031,-11.3995,6.58405,-3.78132]
    elif variant=="WB97X_V":
        cx,cs,co = [.833,.603,1.194],[.556,-.257],[1.219,-1.850]
    else:
        raise ValueError("Choose WB97X or WB97X_V")
    X = (sigma/4)/(n/2)**(8/3)
    def fit(g,c):
        return np.polynomial.polynomial.polyval(g*X/(1+g*X),c)
    k = (3*np.pi**2*n)**(1/3)
    ss = pw92_limit(n/2,True)
    os = pw92_limit(n,False)-ss
    return -3*k/(4*np.pi)*sr_ratio(k/.3)*fit(.004,cx),ss*fit(.2,cs),os*fit(.006,co)

n = np.geomspace(1e-8,10,80)
s = n**(8/3)*np.linspace(.01,5,len(n))**2
for name in names:
    ref = dft.libxc.eval_xc(name,np.array([n,s**.5,n*0,n*0]),deriv=0)[0]
    ours = sum(wb97(n,s,name))
    print(name,"largest local difference / Eh",abs(ours-ref).max())
    np.testing.assert_allclose(ours,ref,atol=2e-10,rtol=0)
```

```text
WB97X largest local difference / Eh 3.3306690738754696e-16
WB97X_V largest local difference / Eh 2.220446049250313e-16
```

## 4 · Add the nonlocal density integral once

For node mass $`m_i=w_i n_i`$, squared separation $`d_{ij}`$ and squared density gradient $`\sigma_i`$, define

```math
\begin{aligned}
\Omega_i&=\sqrt{4\pi n_i/3+C(\sigma_i/n_i^2)^2},\\[0pt]
\kappa_i&=\tfrac32\pi b(n_i/(9\pi))^{1/6},\qquad
g_{ij}=\Omega_i d_{ij}+\kappa_i,\\[0pt]
\Phi_{ij}&=-\frac{3}{2g_{ij}g_{ji}(g_{ij}+g_{ji})},\\[0pt]
E_{\rm VV10}&=\frac{(3/b^2)^{3/4}}{32}\sum_i m_i+
\frac12\sum_{ij}m_i m_j\Phi_{ij}.
\end{aligned}
```

Here $b=6$ and $C=0.01$. The kernel is symmetric even though $`g_{ij}`$ generally differs from $`g_{ji}`$. The diagonal is finite. Retain it, use both orderings and halve the sum. A block with $B$ rows uses $O(BN)$ memory instead of storing every pair. The work remains quadratic. Keep PySCF's density threshold on the separate pair grid.

```python
def vv10_energy(coords, weights, n, sigma, b=6., C=.01, block=96):
    """VV10 in bohr, including the counterterm. Use the PySCF density mask."""
    from scipy.spatial.distance import cdist
    if isinstance(block, (bool, np.bool_)) or not isinstance(block, (int, np.integer)) or block <= 0:
        raise ValueError("Use a positive integer block size")
    block = int(block)
    keep = n >= 1e-8
    r,d,s = coords[keep],n[keep],sigma[keep]
    mass = weights[keep]*d
    freq = np.sqrt(4*np.pi*d/3+C*(s/d**2)**2)
    k = 1.5*np.pi*b*(d/(9*np.pi))**(1/6)
    value = (3/b**2)**.75/32*mass.sum()
    for i in range(0,len(d),block):
        row = slice(i,i+block)
        r2 = cdist(r[row],r,"sqeuclidean")
        left = freq[row,None]*r2+k[row,None]
        right = freq*r2+k
        phi = -1.5/(left*right*(left+right))
        value += .5*mass[row]@(phi@mass)
    return value

def hf_pair(R):
    """Two rigid HF molecules, coordinates in angstrom and F-F distance R."""
    if not np.isfinite(R) or R <= 1.84:
        raise ValueError("Use an F-F separation above 1.84 angstrom")
    d = .917
    t = np.deg2rad(60.)
    return [("F",(0.,0.,0.)), ("H",(0.,0.,d)), ("F",(0.,0.,R)),
            ("H",(d*np.sin(t),0.,R+d*np.cos(t)))]

def sample(mol,D,grid):
    v,*g = dft.numint.eval_ao(mol,grid.coords,deriv=1)
    u = v@D
    n = (u*v).sum(1)
    grad = 2*np.einsum("gi,kgi->kg",u,g)
    return n,(grad**2).sum(0)

def grids(mol,rule):
    ordinary = dft.gen_grid.Grids(mol)
    ordinary.level = 2
    ordinary.build()
    pair = dft.gen_grid.Grids(mol)
    pair.atom_grid = rule
    pair.prune = None
    pair.build()
    return ordinary,pair
```

## 5 · Reconstruct each molecular energy

Use RHF/cc-pVDZ orbitals for each species and reuse them for both recipes. This makes the density dependence of the comparison explicit. Form $`\nabla n=2(\nabla\chi)D\chi^T`$ on each grid. The common energy is $`E_{NN}+\mathrm{Tr}[D(h+J/2)]`$. For short range PySCF's integral context requires a negative argument. Inspect the relative sign of the increment before combining the two Fock energies.

At the central geometry compare the sum with the independent driver on the same density and grids. The driver evaluates the hybrid and nonlocal terms internally. Calling its SCF kernel would change the question by relaxing the orbitals.

```python
def components(atoms,rule=(20,50),check=False):
    mol = gto.M(atom=atoms,basis="cc-pvdz",unit="Angstrom",verbose=0)
    hf = scf.RHF(mol).run(conv_tol=1e-12)
    assert hf.converged
    occ = hf.mo_coeff[:,hf.mo_occ>0]
    D = 2*occ@occ.T
    grid,pair = grids(mol,rule)
    n,s = sample(mol,D,grid)
    mask = (n>1e-12)&(grid.weights!=0)
    mass = grid.weights[mask]*n[mask]
    nl = vv10_energy(pair.coords,pair.weights,*sample(mol,D,pair))
    eri = mol.intor("int2e",aosym="s1")
    J = np.einsum("pqrs,rs->pq",eri,D)
    common = mol.energy_nuc()+np.sum(D*(hf.get_hcore()+.5*J))
    def exchange(eri):
        return -.25*np.einsum("pq,prqs,rs",D,eri,D,optimize=True)
    full = exchange(eri)
    with mol.with_range_coulomb(-.3):
        short = exchange(mol.intor("int2e",aosym="s1"))
    rows = []
    for name in names:
        _,long,inc = dft.libxc.rsh_coeff(name)
        local = [mass@e for e in wb97(n[mask],s[mask],name)]
        terms = [common,long*full+inc*short,*local,nl if name==names[1] else 0.]
        if check:
            calc = dft.RKS(mol)
            calc.xc = name
            calc.grids,calc.nlcgrids = grid,pair
            calc.small_rho_cutoff = 0
            ref = calc.energy_tot(dm=D)
            print(name,"total / Eh",sum(terms),"residual",sum(terms)-ref)
            assert abs(sum(terms)-ref)<2e-7
        rows.append(terms)
    return np.array(rows)

center = components(hf_pair(2.72),check=True)
print("common, orbital X, local X, parallel C, opposite C, VV10")
print(center)
```

```text
WB97X total / Eh -200.8363027241525 residual -5.684341886080802e-14
WB97X_V total / Eh -200.80829071321696 residual -2.842170943040401e-14
common, orbital X, local X, parallel C, opposite C, VV10
[[-179.1290091   -6.024313   -14.8792607   -0.1011252   -0.7025947
     0.       ]
 [-179.1290091   -6.1886641  -14.6757621   -0.2397874   -0.6612771
     0.086209 ]]
```

## 6 · Turn totals into an interaction curve

For a vector of components $E$ form $`\Delta E=E_{AB}-E_A-E_B`$ before summing over columns. Keep each monomer's orientation to match its quadrature. All fragments use their own basis here. This uncorrected scan includes basis-set superposition error. Use chapter 24 to extend it with ghost centers.

Compute the artificial shortcut $`\Delta E_{\rm X}+\Delta E_{\rm VV10}`$. Subtract it from the V result. The residual is exactly the effect of refitting exchange and correlation on the chosen states. Compare two pair grids to see how much of the signal can be attributed to quadrature.

```python
kcal = 627.509474
radii = [2.45,2.60,2.72,2.9,3.2,3.6,4.2]
def fragments(rule):
    atoms = hf_pair(2.72)
    return components(atoms[:2],rule)+components(atoms[2:],rule)

frag = fragments((20,50))
delta = kcal*(np.array([center if R==2.72 else components(hf_pair(R)) for R in radii])-frag)
total = delta.sum(axis=2)
shortcut = total[:,0]+delta[:,1,-1]
refit = total[:,1]-shortcut
np.testing.assert_allclose(refit,(delta[:,1,1:5]-delta[:,0,1:5]).sum(1),atol=1e-9)
print("R / Å, X, V, X plus VV10, refit / kcal mol^-1")
print(np.column_stack([radii,total,shortcut,refit]))
fine = (32,86)
v2 = kcal*(components(hf_pair(2.72),fine)-fragments(fine))[1,-1]
print("VV10 interaction on the two pair grids",delta[2,1,-1],v2)
```

```text
R / Å, X, V, X plus VV10, refit / kcal mol^-1
[[ 2.45      -5.9841819 -5.6366684 -6.6179961  0.9813277]
 [ 2.6       -7.3627276 -7.1727445 -7.8847381  0.7119936]
 [ 2.72      -7.4093488 -7.3537288 -7.8526406  0.4989119]
 [ 2.9       -6.6987479 -6.8010644 -7.0420904  0.241026 ]
 [ 3.2       -4.9632298 -5.1786498 -5.1810188  0.0023691]
 [ 3.6       -3.0329902 -3.1714426 -3.1466402 -0.0248023]
 [ 4.2       -1.4270756 -1.4718055 -1.4718838  0.0000783]]
```

```text
VV10 interaction on the two pair grids -0.4432917866552026 -0.4434760440635832
```

## 7 · Which terms move together?

Select a separation. The right panel shows the change from ωB97X to ωB97X-V in each interaction component, so its bars sum to the vertical separation between the solid curves. A large orbital contribution may be offset by fitted exchange. The dashed curve keeps the old fit.

```python
def wb_view(R=2.72):
    i = radii.index(R)
    diff = delta[i,1,1:]-delta[i,0,1:]
    fig,(l,r) = plt.subplots(1,2,figsize=(11,3.8),layout="constrained")
    for y,label,color,style in [(total[:,0],"ωB97X",blue,"o-"),(total[:,1],"ωB97X-V",red,"o-"),
                                 (shortcut,"X + VV10",gold,"--")]:
        l.plot(radii,y,style,label=label,color=color)
    l.axvline(R,color=".6",ls=":")
    l.legend(frameon=False)
    l.set(xlabel="F–F distance / Å",ylabel="Interaction / kcal mol⁻¹",title="(HF)₂ · common orbitals")
    r.barh(["Orbital X","Local X","Same C","Opposite C","VV10"],diff,color=np.where(diff<0,blue,red))
    r.axvline(0,color=".4",lw=.8)
    r.set(title=f"V minus X at {R:g} Å · {diff.sum():+.3f}",xlabel="Change / kcal mol⁻¹")
    plt.show()

wb_view()
```

![Hydrogen fluoride interaction curves and the change of individual terms from ωB97X to ωB97X-V](figures/30-wb97x-and-wb97x-v-1.png)

```python
display(widgets.interactive(wb_view,R=widgets.SelectionSlider(options=radii,value=2.72,description="F–F / Å")))
```

## 8 · Interpret a difference of differences

At 2.72 Å the isolated VV10 interaction is about −0.4433 kcal/mol. The finer pair grid changes it by only about 0.0002 kcal/mol. Refitting the other terms shifts the same interaction by +0.4989 kcal/mol. The net change from X to V is therefore **positive**, about +0.0556 kcal/mol, despite the attractive VV10 incremental contribution. Verify this by subtracting the two solid curves.

At 3.2 Å the refit residual is only about +0.0024 kcal/mol. A shortcut that happens to agree there misses nearly 1 kcal/mol at 2.45 Å. The sign of an isolated absolute VV10 energy is a different question again. The dimer term itself is positive, while subtracting the two monomer terms gives a negative interaction. These observations describe common RHF orbitals and the specified basis.

**Extension.** Repeat at 2.72 Å using separate self-consistent orbitals for each functional. Evaluate both recipes on both densities. Hold one density fixed when measuring the effect of the formula, then hold one recipe fixed when measuring relaxation. Do this for the monomers as well.

**Reading and code.** Compare [Chai and Head-Gordon](https://doi.org/10.1063/1.2834918), [Mardirossian and Head-Gordon](https://doi.org/10.1039/C3CP54374A) and [VV10](https://doi.org/10.1063/1.3521275). Inspect Libxc's [coefficient tables](https://gitlab.com/libxc/libxc/-/blob/7.1.2/src/hyb_gga_xc_wb97.c), [B97 expressions](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/gga_exc/hyb_gga_xc_wb97.mpl) and [attenuation](https://gitlab.com/libxc/libxc/-/blob/7.1.2/maple/attenuation.mpl). Follow [PySCF get_veff](https://pyscf.org/_modules/pyscf/dft/rks.html#get_veff) to [nr_nlc_vxc](https://pyscf.org/_modules/pyscf/dft/numint.html#nr_nlc_vxc).

[← 29](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [31 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md)
