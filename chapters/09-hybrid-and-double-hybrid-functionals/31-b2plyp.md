# 31 · B2PLYP from orbital integrals to the nitrogen stretch

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/31-b2plyp.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb)

[← 30](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [32 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md)

**What is missing after the hybrid SCF converges?** Build B2PLYP in two stages. Check the reference determinant with a direct B88/LYP quadrature. Transform the electron repulsion integrals by hand, form double excitations and use them to correct a nitrogen stretching curve. Test the spin factors against a second implementation.

Use chapter 22 for BLYP, 27 for the hybrid equations, M10 for tensor contractions and Q09 for determinant matrix elements. The model here uses real restricted orbitals, a frozen pair of nitrogen 1s-like orbitals, cc-pVDZ and no added dispersion correction. Energies are electronic plus nuclear repulsion unless labeled otherwise.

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

## 1 · Two stages with different variational status

For orbitals $C$ let $`D=2 C_o C_o^T`$. Separate the B2PLYP energy into

```math
\begin{aligned}
E_0[C]&=E_{NN}+\mathrm{Tr}(Dh)+\tfrac12\mathrm{Tr}(DJ)
+0.53E_x^{\rm HF}+0.47 E_x^{\rm B88}+0.73 E_c^{\rm LYP},\\[0pt]
E_{\rm B2PLYP}&=E_0[C_*]+0.27 E_2[C_*,\epsilon_*].
\end{aligned}
```

The fitted mixing fractions are inputs. The stationary orbitals $`C_*`$ minimize the first-stage expression on the chosen branch. The doubles correction uses their eigenvalues. Changing the denominator or optimizing a different reference defines a different calculation.

Varying the Fock exchange trace $`-\mathrm{Tr}(DK)/4`$ gives $-K/2$. The matrix diagonalized at every SCF step therefore contains $`h+J-0.265K+0.47 V_x^{\rm B88}+0.73 V_c^{\rm LYP}`$. No differentiated doubles amplitudes occur here. In a nuclear derivative of the final energy the response of those orbitals generally matters.

```python
from pyscf import mp, ao2mo
recipe = ".53*HF+.47*B88,.73*LYP"
print("reference ingredients",dft.libxc.parse_xc(recipe))
assert np.isclose(dft.libxc.hybrid_coeff(recipe),.53)

def reference(R,basis="cc-pvdz"):
    mol = gto.M(atom=f"N 0 0 0; N 0 0 {R}",unit="Angstrom",basis=basis,verbose=0)
    calc = dft.RKS(mol)
    calc.xc = recipe
    calc.grids.level = 2
    calc.small_rho_cutoff = 0
    calc.conv_tol = 1e-11
    calc.kernel()
    assert calc.converged
    return calc

calc = reference(1.098)
mol = calc.mol
C,e = calc.mo_coeff,calc.mo_energy
no = mol.nelectron//2
D = 2*C[:,:no]@C[:,:no].T
print("E0 / Eh",calc.e_tot,"occupied, virtual",no,C.shape[1]-no)
print("occupied eigenvalues / Eh",e[:no])
np.testing.assert_allclose(np.trace(D@calc.get_ovlp()),14,atol=1e-9)
```

```text
reference ingredients ((0.53, 0.53, 0), ((106, 0.47), (np.int32(131), 0.73)))
E0 / Eh -109.34162091203626 occupied, virtual 7 21
occupied eigenvalues / Eh [-14.9564826 -14.9541084  -1.2688288  -0.6416205  -0.522692   -0.522692
  -0.5066568]
```

## 2 · Verify the reference without its energy driver

Recompute the grid fields from AO values $v$ and gradients $`G_k`$. Since $D$ is symmetric, $n=vDv^T$ and $`\partial_k n=2G_kDv^T`$. Use $`\sigma=\sum_k(\partial_k n)^2`$. The B88 gradient argument obeys $`x^2=2^{2/3}\sigma/n^{8/3}`$. In B88 exchange per electron the local part is $`-3(3n/\pi)^{1/3}/4`$, so adding LDA exchange separately would duplicate it. LYP is linear in $`\sigma`$ at fixed $n$ for this restricted form. The full reduction in 22 gives the following function.

For the AO tensor $`I_{pqrs}=(pq|rs)`$, the Coulomb matrix contracts the last two indices. Exchange crosses the second and third indices. Use the original seven occupied orbitals in the density, including the two we will freeze in the correlation sum.

```python
def blyp_parts(n, sigma):
    """Closed-shell B88 and LYP per electron. n > 0 and sigma = |grad n|²."""
    n,sigma = np.broadcast_arrays(n,sigma)
    if not np.all((n.real > 0) & (sigma.real >= 0) & np.isfinite(n) & np.isfinite(sigma)):
        raise ValueError("Require positive density and nonnegative gradient square")
    beta = .0042
    y = sigma/n**(8/3)
    x = np.sqrt(2**(2/3)*y)
    ex = -.75*(3*n/np.pi)**(1/3)-beta*(n/2)**(1/3)*x**2/(1+6*beta*x*np.arcsinh(x))
    a,b,c,d = .04918,.132,.2533,.349
    r = n**(-1/3)
    L = 1+d*r
    delta = r*(c+d/L)
    cf = .3*(3*np.pi**2)**(2/3)
    ec = a*(-1+b*np.exp(-c*r)*(-cf+(3+7*delta)*y/72))/L
    return ex,ec

ao = dft.numint.eval_ao(mol,calc.grids.coords,deriv=1)
tmp = ao[0]@D
n = (ao[0]*tmp).sum(1)
sigma = ((2*np.einsum("kgi,gi->kg",ao[1:],tmp))**2).sum(0)
keep = n>1e-12
mass = n[keep]*calc.grids.weights[keep]
xb,cl = blyp_parts(n[keep],sigma[keep])
eri = mol.intor("int2e",aosym="s1")
J = np.einsum("pqrs,rs->pq",eri,D)
K = np.einsum("prqs,rs->pq",eri,D)
common = mol.energy_nuc()+np.sum(D*(calc.get_hcore()+.5*J))
manual = common-.53*.25*np.sum(D*K)+mass@(.47*xb+.73*cl)
print("reference energy error / Eh",manual-calc.e_tot)
assert abs(manual-calc.e_tot)<1e-8
```

```text
reference energy error / Eh 1.1297629498585593e-11
```

## 3 · Derive the doubles sum

Use a diagonal independent-orbital zeroth-order Hamiltonian. The double replacement $`ij\to ab`$ costs $`\Delta_{ij}^{ab}=\epsilon_a+\epsilon_b-\epsilon_i-\epsilon_j`$. Project the first-order wave equation onto this determinant. Orthogonality removes the reference energy correction, leaving

```math
\Delta_{ij}^{ab} t_{ij}^{ab}=-\langle ab\Vert ij\rangle,\qquad
E_2^{\rm doubles}=-\frac14\sum_{ijab}
\frac{|\langle ij\Vert ab\rangle|^2}{\Delta_{ij}^{ab}}.
```

Here the indices are **spin orbitals** and the quarter removes the independent permutations of the two holes and two particles. A one-body operator cannot connect determinants differing in two spin orbitals. Only the antisymmetrized two-electron integral survives. B2PLYP selects this MP2-like doubles expression. An argument about Brillouin's theorem for Hartree–Fock would not by itself discard every possible singles term for a density functional reference.

Now let $i,j,a,b$ denote spatial orbitals and set $g=(ia|jb)$, $h=(ib|ja)$. The direct term carries $`\delta_{s_i s_a}\delta_{s_j s_b}`$ and the exchange term carries $`\delta_{s_i s_b}\delta_{s_j s_a}`$. Each square has four allowed spin assignments. Both products are nonzero together only when all four spins coincide, giving two assignments. The sum is $4g^2+4h^2-4gh$. Interchange $a,b$ in the summed $h^2$ term. The result is

```math
E_2=-\sum_{ijab}\frac{g(2g-h)}{\Delta_{ij}^{ab}}.
```

The direct square alone gives opposite-spin energy. The remaining $g(g-h)$ gives the combined same-spin energy. This separation will become essential in 32.

## 4 · Transform only the needed block

Expand each molecular orbital in the AO basis,

```math
g_{iajb}=\sum_{pqrs} C_{pi}C_{qa}C_{rj}C_{sb}I_{pqrs}.
```

A direct eight-index loop scales as $N^8$ when all dimensions grow together. Four single-index contractions each scale at most as $N^5$. Transform the two smaller occupied dimensions first. Track the layout $`pqrs\to iqrs\to iqjs\to iajs\to iajb`$. With five active occupied orbitals and 21 virtuals, $g$ needs only $`5^2\,21^2`$ doubles. The initial dense AO array is still a memory bottleneck for larger molecules.

```python
def ovov(eri, occupied, virtual):
    """Transform real chemists' AO integrals in four steps. Result indexed iajb."""
    t = np.einsum("pqrs,pi->iqrs",eri,occupied,optimize=True)
    t = np.einsum("iqrs,rj->iqjs",t,occupied,optimize=True)
    t = np.einsum("iqjs,qa->iajs",t,virtual,optimize=True)
    return np.einsum("iajs,sb->iajb",t,virtual,optimize=True)

frozen = 2
O,V = C[:,frozen:no],C[:,no:]
g = ovov(eri,O,V)
library = ao2mo.general(mol,(O,V,O,V),compact=False).reshape(g.shape)
print("tensor shape, bytes, max transformation error",g.shape,g.nbytes,abs(g-library).max())
np.testing.assert_allclose(g,library,atol=1e-10)
np.testing.assert_allclose(g,g.transpose(2,3,0,1),atol=1e-10)
```

```text
tensor shape, bytes, max transformation error (5, 21, 5, 21) 88200 3.8719027983802334e-15
```

## 5 · Make the denominator shape visible

Subtract occupied energies down rows from virtual energies across columns to form $`d_{ia}`$. Broadcasting $`d_{ia}+d_{jb}`$ gives the same axis order as $g$. Only the virtual swap gives $h$. Interchanging both occupied and virtual pairs instead would return $g$ and eliminate the entire same-spin contribution.

```python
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

op,ss,t = pair_energies(g,e[frozen:no],e[no:])
E2 = op.sum()+ss.sum()
print("opposite, same, weighted correction, final / Eh",op.sum(),ss.sum(),.27*E2,manual+.27*E2)
print("ordered active pair matrix / mEh")
print(1000*(op+ss))
np.testing.assert_allclose(np.diag(ss),0.,atol=1e-12)
np.testing.assert_allclose(op+ss,(op+ss).T,atol=1e-12)
```

```text
opposite, same, weighted correction, final / Eh -0.2824013197110917 -0.10294554980677892 -0.10404365476982509 -109.44566456679479
ordered active pair matrix / mEh
[[-10.2711621  -3.9279453 -11.884528  -11.884528   -5.2235562]
 [ -3.9279453 -16.1586985 -11.7944358 -11.7944358 -11.6402918]
 [-11.884528  -11.7944358 -33.9874546 -36.6606629 -16.5403476]
 [-11.884528  -11.7944358 -36.6606629 -33.9874546 -16.5403476]
 [ -5.2235562 -11.6402918 -16.5403476 -16.5403476 -15.1599414]]
```

## 6 · Two independent checks of the spin reduction

Sum the 16 spin assignments explicitly using only a small virtual subspace. The resulting value should match the restricted expression for the same subset. Then compare the full correction with PySCF. Use the canonical doubles-only path with `exclude_t1` set explicitly. Check its denominators and amplitudes as well as the energy. PySCF returns amplitudes in $ijab$ order.

```python
from itertools import product
u = g[:,:4,:,:4]
diff = e[no:no+4][None,:]-e[frozen:no,None]
den = diff[:,:,None,None]+diff[None,None,:,:]
explicit = 0.
for i,j,a,b in product(range(2),repeat=4):
    direct = int(i==a and j==b)*u
    exchange = int(i==b and j==a)*u.swapaxes(1,3)
    explicit -= .25*np.sum((direct-exchange)**2/den)
po,ps,_ = pair_energies(u,e[frozen:no],e[no:no+4])
np.testing.assert_allclose(explicit,(po+ps).sum(),atol=1e-12)
driver = mp.MP2(calc,frozen=frozen)
driver.exclude_t1 = True
integrals = driver.ao2mo()
np.testing.assert_allclose(integrals.mo_energy,e[frozen:],atol=1e-10)
driver.kernel(eris=integrals)
print("spin check / Eh",explicit,"full correction residual / Eh",driver.e_corr-E2)
np.testing.assert_allclose([driver.e_corr_os,driver.e_corr_ss],[op.sum(),ss.sum()],atol=1e-10)
np.testing.assert_allclose(driver.t2,t.transpose(0,2,1,3),atol=1e-10)
```

```text
spin check / Eh -0.1090920194793242 full correction residual / Eh 5.551115123125783e-17
```

## 7 · Stretch a triple bond

At each distance solve the reference anew. Use the same two frozen orbitals by energy order and inspect the gap. A small denominator increases an amplitude only if its numerator is appreciable. Track both the minimum cost and the maximum absolute amplitude. The restricted path enforces spin pairing even as the fragments develop open shells. The stretched end is a stress test of perturbation theory.

```python
def stretch(R,nfreeze=2):
    mf = calc if R==1.098 else reference(R)
    c,en = mf.mo_coeff,mf.mo_energy
    ints = mf.mol.intor("int2e",aosym="s1")
    block = ovov(ints,c[:,nfreeze:no],c[:,no:])
    opposite,same,amp = pair_energies(block,en[nfreeze:no],en[no:])
    return [mf.e_tot,opposite.sum(),same.sum(),2*(en[no]-en[no-1]),abs(amp).max()]

lengths = [.95,1.,1.05,1.098,1.15,1.25,1.4,1.6,1.8,2.]
data = np.array([stretch(R) for R in lengths])
E0,OS,SS,cost,peak = data.T
final = E0+.27*(OS+SS)
print("R / Å, reference, final, min cost / Eh, max amplitude")
print(np.column_stack([lengths,E0,final,cost,peak]))
all_e = stretch(1.098,0)
print("extra scaled correlation if core is active / mEh",270*(sum(all_e[1:3])-E2))
```

```text
R / Å, reference, final, min cost / Eh, max amplitude
[[   0.95      -109.2524053 -109.3400966    1.3220437    0.0618155]
 [   1.        -109.3089319 -109.4016512    1.2574968    0.0554426]
 [   1.05      -109.3358826 -109.4341123    1.1961467    0.1048186]
 [   1.098     -109.3416209 -109.4456646    1.1403735    0.1194993]
 [   1.15      -109.3320364 -109.4430361    1.0833756    0.1409199]
 [   1.25      -109.2849834 -109.4115748    0.9402826    0.1487302]
 [   1.4       -109.1834548 -109.339842     0.7638781    0.225107 ]
 [   1.6       -109.0431601 -109.2529473    0.5910338    0.2830008]
 [   1.8       -108.9216019 -109.200961     0.4701452    0.3111922]
 [   2.        -108.8226121 -109.186661     0.3848907    0.5201933]]
extra scaled correlation if core is active / mEh -1.2612776858663388
```

## 8 · Read the profile and its warning signs

Shift each curve by its own value at 1.098 Å. This removes a constant energy offset. The change in shape is $`0.27[E_2(R)-E_2(R_0)]`$. The right panel reports a single largest spatial amplitude. Rotating degenerate orbitals can redistribute individual entries even when the summed energy stays invariant.

```python
def nitrogen_view(R=1.098):
    i,j = lengths.index(R),lengths.index(1.098)
    fig,(l,r) = plt.subplots(1,2,figsize=(10.6,3.6),layout="constrained")
    for curve,label,color in [(E0,"Reference",blue),(final,"B2PLYP",red)]:
        l.plot(lengths,(curve-curve[j])*627.509474,"o-",label=label,color=color)
    l.legend(frameon=False)
    l.set(xlabel="N–N distance / Å",ylabel="Energy change / kcal mol⁻¹",title="Restricted N₂ stretch")
    r.plot(lengths,peak,"o-",color=blue)
    r.scatter(R,peak[i],s=90,color=gold,zorder=3)
    r.set(xlabel="N–N distance / Å",ylabel="Largest |t|",title=f"Smallest cost = {cost[i]:.3f} Eh")
    for ax in (l,r): ax.axvline(R,ls=":",color=".5")
    plt.show()

nitrogen_view()
```

![Nitrogen stretch with and without the B2PLYP doubles correction and the largest amplitude](figures/31-b2plyp-1.png)

```python
display(widgets.interactive(nitrogen_view,R=widgets.SelectionSlider(options=lengths,value=1.098,
        description="N–N / Å",continuous_update=False)))
```

## 9 · Interpret the correction

At 1.098 Å the two spin sums are −0.2824013 and −0.1029455 hartree. Their sum times 0.27 lowers the first-stage energy by 0.1040437 hartree. The reference and final energies are roughly −109.3416209 and −109.4456646 hartree. Activating both core orbitals lowers the final energy by another 1.26 millihartree in this basis. A comparison that silently changes the frozen-core convention can therefore look like an error in the orbital transformation.

At 2.0 Å the smallest excitation cost is about 0.385 hartree, down from 1.140 hartree at 1.098 Å. The magnitude of the correction grows from about 0.104 to 0.364 hartree. The flatter final curve at the stretched end reflects increasingly important low-cost substitutions. A converged restricted reference and a correct PT2 contraction do not guarantee reliable dissociation physics.

**Extension.** Increase the basis at the single reference geometry before repeating the path. Compare changes in the two spin sums and the orbital gap. Convergence of the reference energy alone does not imply convergence of the virtual sum. For an independent symmetry check, change the sign of a single occupied column, rebuild the integrals and show why the pair energies are invariant.

**Reading and code.** See [Grimme's original B2PLYP paper](https://doi.org/10.1063/1.2148954), [B88](https://doi.org/10.1103/PhysRevA.38.3098) and [LYP](https://doi.org/10.1103/PhysRevB.37.785). Trace [PySCF's parser](https://pyscf.org/_modules/pyscf/dft/libxc.html#parse_xc), [AO-to-MO transformation](https://pyscf.org/_modules/pyscf/ao2mo/incore.html#general) and [MP2 contraction](https://pyscf.org/_modules/pyscf/mp/mp2.html#kernel). Compare the factor in `edi` to the spin trace above. Libxc provides the grid terms. The virtual-orbital sum is performed outside the evaluator.

[← 30](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/postscf/__init__.py) · [32 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.md)
