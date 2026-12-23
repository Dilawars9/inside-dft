# Q10 · Reduced density matrices and natural orbitals in stretched LiH

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q10-reduced-density-matrices.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q10-reduced-density-matrices.ipynb)

[← Q09](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)

**How much of a wavefunction can we discard and still recover the energy?** Build one- and two-particle reduced density matrices (RDMs) by applying signed orbital substitutions to a configuration interaction vector. Verify contractions, reconstruct the total energy, and follow natural occupations as neutral LiH dissociates.

Q08 integrated a determinant over unobserved coordinates. Q09 coupled determinants of three-electron LiH⁺. Here restore the fourth electron. The neutral $`M_S=0`$ sector of our six-orbital example is small enough to inspect explicitly. PySCF supplies the integrals and FCI eigenvector. We implement the reduction independently before calling the library RDM routines.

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

## 1 · Trace out unobserved electrons

Let $`x=(\mathbf r,\sigma)`$ and $`\Psi`$ be a normalized antisymmetric $N$-electron state. Define the first-order kernel by integrating the last $N-1$ electron coordinates. The second-order kernel keeps two electrons.

```math
\begin{aligned}
\gamma(x;x')&=N\int\Psi(x,X)\Psi^*(x',X)\,dX,\\[0pt]
\Gamma(x,y;x',y')&=N(N-1)\int\Psi(x,y,Y)\Psi^*(x',y',Y)\,dY .
\end{aligned}
```

The dummy lists $X$ and $Y$ have lengths $N-1$ and $N-2$. The prefactor counts labelled choices. We use **ordered** pairs. Thus the two traces are $N$ and $N(N-1)$, and setting $y'=y$ and integrating yields $`(N-1)\gamma(x;x')`$. A factor of one half will appear in the repulsion energy.

Set $x=x'$ and sum over spin to obtain the spatial density $`\rho(\mathbf r)`$. A one-body observable can be evaluated against $`\gamma`$. Electron repulsion depends on the diagonal pair density. The kinetic energy uses derivatives of the first-order kernel before setting its coordinates equal. The diagonal density alone cannot be substituted into every wavefunction formula.

## 2 · Translate to PySCF's index order

Use orthonormal spatial orbitals indexed by $p,q,r,s$. Define a spin-summed substitution operator $`E_{pq}=\sum_\sigma a^\dagger_{p\sigma}a_{q\sigma}`$. It removes an electron at $q$ and puts it at $p$ with unchanged spin. We adopt the following array conventions.

```math
D_{pq}=\langle E_{qp}\rangle,\qquad
G_{pqrs}=\sum_{\sigma\tau}
\langle a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}\rangle .
```

This four-index array pairs indices like chemists' integrals. In particular the contraction is $`\sum_r G_{pqrr}=(N-1)D_{qp}`$. Keep the transpose explicit. A real symmetric $D$ can conceal an ordering mistake.

Multiply two substitution operators and commute the middle annihilator past the next creator. Use $`a_i a_j^\dagger=\delta_{ij}-a_j^\dagger a_i`$. Swapping the final two annihilators introduces a second minus sign.

```math
E_{pq}E_{rs}=\delta_{qr}E_{ps}
+\sum_{\sigma\tau}a^\dagger_{p\sigma}a^\dagger_{r\tau}a_{s\tau}a_{q\sigma}.
```

Store the vectors $`F_{pq}=E_{pq}|\Psi\rangle`$. Because $`E_{pq}^\dagger=E_{qp}`$, the expectation of the product is a dot product. Only one-body actions are required to construct both RDMs.

```math
D_{pq}=\langle\Psi|F_{qp}\rangle,\qquad
G_{pqrs}=\langle F_{qp}|F_{rs}\rangle-\delta_{qr}D_{sp}.
```

The subtraction removes the term where the two substitutions effectively act on the same electron. A one-electron state must give an identically zero two-particle RDM. We test this first.

## 3 · Apply the operators from scratch

Q09 represented each determinant by increasing occupied labels. The same information fits in an integer with bit $p$ set for an occupied orbital. Alpha bits occupy the lower $n$ positions, beta bits the upper $n$. For example, alpha orbitals 0 and 2 give the mask $2^0+2^2=5$. PySCF flattens the beta string index fastest.

Removing an occupied position at bit $b=2^p$ requires moving past every occupied position below it. The mask $b-1$ selects precisely those bits. Count them before removal. Count the occupied bits below the insertion position **after** removal. A missing source or an occupied destination gives zero. Replacing an orbital by itself produces a positive number operator.

```python
def ci_rdms(ci, n, electrons):
    """Spin-summed 1- and 2-RDMs for small CI arrays in PySCF string order."""
    from itertools import combinations
    def masks(k):
        return sorted(sum(1 << p for p in occ) for occ in combinations(range(n),k))
    na,nb = electrons
    if not (0 <= na <= n and 0 <= nb <= n):
        raise ValueError("Invalid spin populations")
    basis = [a | (b << n) for a in masks(na) for b in masks(nb)]
    address = {bits:i for i,bits in enumerate(basis)}
    c = np.asarray(ci).ravel()
    if c.size != len(basis) or not np.isclose(np.vdot(c,c),1.,atol=1e-9,rtol=0):
        raise ValueError("Expected a normalized CI array of the full sector size")
    action = np.zeros((n,n,c.size),dtype=np.result_type(float,c))
    for j,ket in enumerate(basis):
        for offset in (0,n):
            for q in range(n):
                hole = 1 << (q+offset)
                if not ket & hole:
                    continue
                rest = ket ^ hole
                before = (ket & (hole-1)).bit_count()
                for p in range(n):
                    part = 1 << (p+offset)
                    if rest & part:
                        continue
                    moves = before + (rest & (part-1)).bit_count()
                    row = address[rest | part]
                    action[p,q,row] += (-1)**moves * c[j]
    dm1 = np.einsum("i,qpi->pq",c.conj(),action)
    gram = np.einsum("qpi,rsi->pqrs",action.conj(),action,optimize=True)
    dm2 = gram - np.einsum("qr,sp->pqrs",np.eye(n),dm1)
    return dm1,dm2

# One alpha electron in a complex superposition, no beta electrons.
w = np.array([1.,1j])/np.sqrt(2)
d_one,g_one = ci_rdms(w[:,None],2,(1,0))
print("complex one-electron D\n",d_one)
np.testing.assert_allclose(d_one,np.outer(w,w.conj()),atol=1e-14)
np.testing.assert_allclose(g_one,0,atol=1e-14)
```

```text
complex one-electron D
 [[0.5+0.j  0. -0.5j]
 [0. +0.5j 0.5+0.j ]]
```

## 4 · Generate a four-electron state

At each distance construct a symmetric orthogonalizer $X=S^{-1/2}$ for the six STO-3G AOs. Use these orbitals directly. Full CI within the complete spatial basis is invariant to the choice of orthonormal orbitals. We do not need a converged restricted reference at every stretched geometry.

Neutral LiH has two electrons of each spin in the chosen $`M_S=0`$ sector. There are $`\binom62^2=225`$ determinants. This fixes spin projection. We verify total spin separately. The CI solver receives electronic integrals only and we add nuclear repulsion explicitly.

```python
from pyscf import ao2mo,fci
from functools import lru_cache

@lru_cache(maxsize=32)
def molecule(distance):
    m = gto.M(atom=[("Li",(0.,0.,0.)),("H",(0.,0.,distance))],
              unit="Angstrom",basis="sto-3g",verbose=0)
    S = m.intor("int1e_ovlp")
    s,U = np.linalg.eigh(S)
    X = (U/np.sqrt(s))@U.T
    n = len(s)
    one = X.T@scf.hf.get_hcore(m)@X
    eri = ao2mo.kernel(m,X,compact=False).reshape((n,)*4)
    e,ci = fci.direct_spin1.kernel(one,eri,n,m.nelec,ecore=0.,tol=1e-12,pspace_size=400)
    D,G = ci_rdms(ci,n,m.nelec)
    return m,S,X,one,eri,e,ci,D,G

m,S,X,one,eri,e,ci,D,G = molecule(1.6)
N,n = m.nelectron,len(S)
print("CI, D, G shapes",ci.shape,D.shape,G.shape)
print("electronic and total / Eh",e,e+m.energy_nuc())
print("S² and multiplicity",fci.spin_op.spin_square(ci,n,m.nelec))
np.testing.assert_allclose(X.T@S@X,np.eye(n),atol=1e-13)
np.testing.assert_allclose(fci.spin_op.spin_square(ci,n,m.nelec)[0],0,atol=1e-8)
```

```text
CI, D, G shapes (15, 15) (6, 6) (6, 6, 6, 6)
electronic and total / Eh -8.874531649358484 -7.882324378883484
S² and multiplicity (np.float64(6.661338147750939e-16), np.float64(1.0000000000000013))
```

### Three independent consistency tests

Check the traces and the entire pair contraction. Then check Hermiticity and compare every element with PySCF's spin-traced matrices. Finally recover the energy by inserting the one- and two-electron operator expansions. Interchanging $q$ and $r$ in the integral array would change this energy even though every axis has length six.

```python
def energy_parts(one,eri,D,G):
    return np.einsum("pq,qp->",one,D),.5*np.einsum("pqrs,pqrs->",eri,G)

print("one- and two-particle traces",np.trace(D),np.einsum("pprr->",G))
np.testing.assert_allclose(np.trace(D),N)
np.testing.assert_allclose(np.einsum("pqrr->pq",G),(N-1)*D.T,atol=2e-12)
np.testing.assert_allclose(D,D.conj().T,atol=1e-13)
np.testing.assert_allclose(G,G.transpose(1,0,3,2).conj(),atol=1e-12)
ref1,ref2 = fci.direct_spin1.make_rdm12(ci,n,m.nelec)
for label,actual,ref in [("D",D,ref1),("G",G,ref2)]:
    print(label,"max difference",abs(actual-ref).max())
    np.testing.assert_allclose(actual,ref,atol=2e-11,rtol=0)
e1,e2 = energy_parts(one,eri,D,G)
print("one-body, repulsion, nuclei / Eh",e1,e2,m.energy_nuc())
np.testing.assert_allclose(e1+e2,e,atol=2e-10,rtol=0)
```

```text
one- and two-particle traces 4.000000000000002 12.000000000000007
D max difference 2.220446049250313e-16
G max difference 2.5218542532012833e-16
one-body, repulsion, nuclei / Eh -12.413344824734656 3.5388131753761707 0.992207270475
```

## 5 · Natural orbitals and the AO metric

The natural orbitals diagonalize the one-particle density. A normalized spin orbital can be occupied at most once. After tracing spin, the occupation of a spatial orbital lies between zero and two. For a doubly occupied determinant the spatial eigenvalues are exactly 2 or 0 and $D^2=2D$. An open-shell determinant can have eigenvalues of one. Fractional occupations must be interpreted with the spin and state preparation specified.

In the orthonormal representation $D U=U n$. Transform to AO coordinates with $`D_{\rm AO}=X D X^\dagger`$ and $`C_{\rm NO}=XU`$. Then

```math
D_{\rm AO} S C_{\rm NO}=X D (X^\dagger S X)U=C_{\rm NO} n,
\quad \mathrm{Tr}(D_{\rm AO}S)=N.
```

Directly diagonalizing the AO density as if the basis were orthonormal can even yield apparent occupations above two. Check the correct reconstruction on a spatial line as well as in the overlap metric.

```python
def natural(D):
    values,U = np.linalg.eigh(D)
    return values[::-1],U[:,::-1]

occ,U = natural(D)
D_ao = X@D@X.T
Cno = X@U
print("natural occupations",occ)
print("naive eigenvalues of AO density",np.linalg.eigvalsh(D_ao)[::-1])
np.testing.assert_allclose(D_ao@S@Cno,Cno*occ,atol=2e-12)
np.testing.assert_allclose(np.trace(D_ao@S),N)
z = np.linspace(-3,7,501)
ao = m.eval_gto("GTOval_sph",np.column_stack([0*z,0*z,z]))
rho = np.einsum("gi,ij,gj->g",ao,D_ao,ao)
np.testing.assert_allclose(rho,abs(ao@Cno)**2@occ,atol=2e-12)
```

```text
natural occupations [1.9999109 1.9543036 0.0426893 0.0015182 0.0015182 0.0000599]
naive eigenvalues of AO density [2.09012   1.1780377 0.1090302 0.0015182 0.0015182 0.0000682]
```

## 6 · Stretch LiH and follow the occupations

Use a set of fixed geometries from 1.2 to 5.2 Å. At each distance order occupations from largest to smallest. The ranks track occupations. Individual orbital shapes can change rank. Near degeneracy the orbitals can rotate while the subspace stays well defined.

Define $`d=\sum_i n_i(2-n_i)=2N-\mathrm{Tr}(D^2)`$ in the orthonormal frame. It is zero for a closed-shell determinant and grows as occupations depart from 0 and 2. Use this diagnostic to compare spin-summed densities within the sequence. It does not measure a unique number of unpaired electrons. For comparison with the bond length, plot the electronic plus nuclear energy on its own axis.

```python
distances = np.round(np.arange(1.2,5.21,.2),2)
def record(R):
    mol,S,X,h,v,e,ci,d,g = molecule(float(R))
    vals,_ = natural(d)
    assert vals.min()>-1e-9 and vals.max()<2+1e-9
    np.testing.assert_allclose(sum(energy_parts(h,v,d,g)),e,atol=2e-10,rtol=0)
    np.testing.assert_allclose(fci.spin_op.spin_square(ci,len(S),mol.nelec)[0],0,atol=1e-7)
    return e+mol.energy_nuc(),vals

rows = [record(R) for R in distances]
totals = np.array([row[0] for row in rows])
occupations = np.array([row[1] for row in rows])
defect = (occupations*(2-occupations)).sum(axis=1)
for k in [0,2,9,15,20]:
    print(distances[k],"Å",occupations[k],"d =",round(defect[k],6))
np.testing.assert_allclose(occupations.sum(axis=1),4,atol=1e-10)
```

```text
1.2 Å [1.9999249 1.967887  0.0278693 0.0021334 0.0021334 0.000052 ] d = 0.126935
1.6 Å [1.9999109 1.9543036 0.0426893 0.0015182 0.0015182 0.0000599] d = 0.179227
3.0 Å [1.9998679 1.5301576 0.4691348 0.0002958 0.0002958 0.000248 ] d = 1.439058
4.2 Å [1.9998634 1.1337367 0.8661155 0.0000963 0.0000941 0.0000941] d = 1.965032
5.2 Å [1.9998634 1.0361959 0.963689  0.000084  0.0000838 0.0000838] d = 1.998148
```

The second and third occupations approach one as Li and H separate into open-shell fragments coupled to a singlet. The most occupied orbital remains close to doubly occupied. The FCI treatment is exact within this tiny orbital space. Basis incompleteness can shift the shape and location of charge redistribution substantially.

Move the distance selector. The energy curve is referenced to the lowest **sampled** energy. The last panel shows the whole occupation spectrum with two-decimal labels. The printed table above resolves smaller values.

```python
def natural_view(distance):
    k = np.argmin(abs(distances-distance))
    fig,(ax,bx,cx) = plt.subplots(1,3,figsize=(11.5,3.7),layout="constrained")
    rel = 1000*(totals-totals.min())
    ax.plot(distances,rel,color=blue)
    ax.scatter(distances[k],rel[k],color=red,zorder=3)
    ax.set(xlabel="Li–H / Å",ylabel="ΔE / mEh",title="FCI energy")
    for i,color in [(1,blue),(2,red)]:
        bx.plot(distances,occupations[:,i],color=color,label=f"Rank {i+1}")
    bx.axvline(distances[k],color=gold,ls=":")
    bx.set(xlabel="Li–H / Å",ylabel="Occupation",title=f"Defect {defect[k]:.3f}",ylim=(-.08,2.08))
    bx.legend(frameon=False,fontsize=8)
    bars = cx.bar(np.arange(1,n+1),occupations[k],color=[gold,blue,red,blue,blue,blue])
    cx.bar_label(bars,fmt="%.2f",fontsize=8,padding=3)
    cx.set(xticks=range(1,n+1),ylim=(0,2.3),xlabel="Natural orbital rank",title=f"LiH  ·  {distances[k]:.1f} Å")
    plt.show()

natural_view(3.6)
```

![Natural occupations and correlation in LiH as the bond stretches](figures/Q10-reduced-density-matrices-1.png)

```python
display(widgets.interactive(natural_view,distance=widgets.SelectionSlider(
    options=list(distances),value=3.6,description="Li–H / Å",continuous_update=False)))
```

## 7 · Same one-particle density, different repulsion

Can we infer the two-particle energy of an arbitrary state from its one-particle matrix? Use two spatial orbitals and the normalized singlets $`(|0^2\rangle\pm|1^2\rangle)/\sqrt2`$. These determinants differ by a double substitution. Q09 tells us no one-electron operator connects them, so the relative sign disappears from $D$. The pair coupling survives in $G$.

Use the first two orthogonalized LiH orbitals at 1.6 Å as a deliberately restricted two-electron example. These are constructed trial states, not the four-electron LiH ground state.

```python
two = np.s_[:2,:2,:2,:2]
energies = []
matrices = []
for sign in [1.,-1.]:
    pair_ci = np.diag([1.,sign])/np.sqrt(2)
    d,g = ci_rdms(pair_ci,2,(1,1))
    matrices.append(d)
    parts = energy_parts(one[:2,:2],eri[two],d,g)
    energies.append(sum(parts))
    print("relative sign",sign,"one-body and repulsion",parts,"pair coherence",g[0,1,0,1])
np.testing.assert_allclose(matrices[0],matrices[1],atol=1e-14)
np.testing.assert_allclose(energies[0]-energies[1],2*eri[0,1,0,1],atol=1e-12)
assert abs(energies[0]-energies[1])>1e-6
```

```text
relative sign 1.0 one-body and repulsion (np.float64(-5.899304153682612), np.float64(1.0014363400936788)) pair coherence 0.9999999999999998
relative sign -1.0 one-body and repulsion (np.float64(-5.899304153682612), np.float64(0.9927028405025566)) pair coherence -0.9999999999999998
```

This does not contradict ground-state DFT. The constrained search minimizes over all admissible states yielding a chosen density. It does not require every trial state with that density to have the same interaction energy. See P05 for the distinction.

## 8 · Worked scaling and reading

**What did the reduction save?** In this six-orbital example the full CI vector has 225 coefficients while an unpacked four-index array has 1296 entries. Reduction means retaining only lower-order information. For small systems that need not reduce storage. At fixed filling the determinant count eventually grows much faster than the fourth power of the orbital count. Our explicit $F$ array also scales with the CI dimension. Production codes block the contractions.

**What would reveal a missing self term?** The one-electron test would produce spurious pair density and the two-particle trace would count $N^2$ instead of $N(N-1)$. Always check a full contraction as well as one scalar energy.

Read [Löwdin on natural spin orbitals](https://doi.org/10.1103/PhysRev.97.1474) and compare the spin trace here with [PySCF's FCI conventions](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html#make_rdm12). Follow [the string routines](https://pyscf.org/_modules/pyscf/fci/cistring.html) to compare signs, then [the RDM implementation](https://pyscf.org/_modules/pyscf/fci/rdm.html) to see how index reordering is handled. P01 returns to the AO representation and P02 compares correlation across molecules.

[← Q09](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)
