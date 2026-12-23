# Q09 · Slater–Condon rules and the LiH⁺ Hamiltonian

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q09-slater-condon-rules.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q09-slater-condon-rules.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q09-slater-condon-rules.ipynb)

[← Q08](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q10 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md)

**How can six spatial orbitals produce ninety determinants, and why are many of their Hamiltonian couplings exactly zero?** Build every electronic matrix element for LiH⁺ by comparing occupied lists. Check the whole matrix against an independent PySCF contraction, recover the correlation energy and isolate a Coulomb–exchange splitting.

We keep Q08's doublet reference at 1.60 Å. M10 covers the four-index integral transformation. Q05 supplies the two-spin algebra. The orbital integrals are real. All energies are in hartree. We will distinguish a model with two frozen spatial orbitals from the full three-electron calculation.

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

## 1 · Fix one determinant convention

Use six spatial orbitals and twelve spin orbitals. Labels 0 through 5 are alpha. Labels 6 through 11 are beta. A determinant is an increasing tuple of occupied spin-orbital labels. An interchange of two entries reverses the determinant sign. PySCF orders occupied strings by their integer bit patterns. Build the same order by assigning weight $2^p$ to occupied spatial orbital $p$.

Fix $`N_\alpha=2`$ and $`N_\beta=1`$. The number of possible determinants is $`\binom62\binom61=90`$. This fixes $`M_S=1/2`$ but also permits components of higher spin multiplets. We check the ground-state spin after diagonalization.

```python
from itertools import combinations
from pyscf import ao2mo,fci
mol = gto.M(atom="Li 0 0 0; H 0 0 1.60",basis="sto-3g",unit="Angstrom",
            charge=1,spin=1,verbose=0)
mf = scf.ROHF(mol).run(conv_tol=1e-12)
assert mf.converged
C = mf.mo_coeff
n = C.shape[1]
ne = mol.nelec
def occupied(k):
    return sorted(combinations(range(n),k),key=lambda occ: sum(1<<i for i in occ))

alpha,beta = (occupied(k) for k in ne)
dets = [a+tuple(n+i for i in b) for a in alpha for b in beta]
shape = (len(alpha),len(beta))
print("CI array shape",shape,"dimension",len(dets))
print("first eight determinants",dets[:8])
assert dets[0] == (0,1,6) and len(dets)==90
```

```text
CI array shape (15, 6) dimension 90
first eight determinants [(0, 1, 6), (0, 1, 7), (0, 1, 8), (0, 1, 9), (0, 1, 10), (0, 1, 11), (0, 2, 6), (0, 2, 7)]
```

## 2 · Relate chemists' integrals to antisymmetrized spin integrals

A spin orbital is a product of a spatial orbital and a normalized alpha or beta spin function. Let the same lowercase letter denote its spatial index when inside parentheses. The first two labels in the physics bra are the orbitals on electrons 1 and 2 respectively. The chemists' integral instead groups both orbitals on electron 1 together.

```math
\begin{aligned}
h_{pq}&=h^{\rm spatial}_{pq}\delta_{\sigma_p\sigma_q},\\[0pt]
\langle pq|rs\rangle&=(pr|qs)\delta_{\sigma_p\sigma_r}\delta_{\sigma_q\sigma_s},\\[0pt]
g_{pqrs}=\langle pq\Vert rs\rangle&=\langle pq|rs\rangle-\langle pq|sr\rangle.
\end{aligned}
```

The first term keeps the ket assignments. The second exchanges them. Their difference is antisymmetric in either pair. For opposite spins in the same ordered bra and ket the exchange term vanishes. A spin-independent operator can still couple two determinants differing by an exchange of spin assignments.

```python
one = C.T@mf.get_hcore()@C
eri = ao2mo.kernel(mol,C,compact=False).reshape((n,)*4)
spatial = np.arange(2*n)%n
spin = np.arange(2*n)//n
same = spin[:,None] == spin[None,:]
h = one[np.ix_(spatial,spatial)]*same
# In direct[p,q,r,s], the first spatial integral must be (p r | q s).
direct = eri.transpose(0,2,1,3)[np.ix_(spatial,spatial,spatial,spatial)]
direct *= same[:,None,:,None]*same[None,:,None,:]
g = direct-direct.swapaxes(2,3)
np.testing.assert_allclose(g,-g.swapaxes(0,1),atol=1e-12)
np.testing.assert_allclose(g,g.transpose(2,3,0,1),atol=1e-12)
print("same-spin repulsion",g[0,1,0,1],"opposite-spin",g[0,1+n,0,1+n])
print("self term",g[0,0,0,0])
```

```text
same-spin repulsion 0.3377215997492143 opposite-spin 0.34397732209041254
self term 0.0
```

## 3 · Derive the selection rules

Expand both determinants as in Q08. A one-electron operator acts on a chosen coordinate. Integrating the other $N-1$ coordinates supplies $N-1$ orbital overlaps. For orthonormal spin orbitals each overlap is a Kronecker delta. Thus all but at most one orbital must match. A two-electron operator can leave two mismatches. Three or more substitutions give zero for this Hamiltonian.

On a diagonal each one-electron integral occurs once after normalization. For each unordered pair there are two surviving assignments, direct and exchanged, with opposite signs. Writing ordered pairs instead requires a half. In the following expressions first move the differing orbitals to the front of each list, leaving the common tail in identical order. The product of the two permutation signs is $`\eta`$.

```math
\begin{aligned}
H_{II} &= \sum_{i\in I}h_{ii}+\frac12\sum_{i,j\in I}g_{ijij},\\[0pt]
H_{aC,iC} &= \eta\left(h_{ai}+\sum_{j\in C}g_{ajij}\right),\\[0pt]
H_{abC,ijC} &= \eta\,g_{abij}.
\end{aligned}
```

For a single substitution the changed electron can interact with any common spectator. The two possible placements of the changed electron cancel the half in the ordered sum. For a double substitution both electron slots are already specified. There is no remaining spectator sum. These rules depend on orthogonality and a Hamiltonian with at most two-body interactions.

## 4 · Obtain the signs from actual row moves

Compare bra $(0,2,6)$ with ket $(1,2,6)$. Both differing orbitals are already first and the phase is positive. Instead compare bra $(0,1,6)$ with ket $(1,2,6)$. Now 0 is first in the bra, while 2 must move past 1 in the ket. The common tail is $(1,6)$ and the sign is negative.

For several differing labels, if their zero-based original positions are $`p_k`$ in ascending order, the label at index $k$ has to move past $`p_k-k`$ common entries. Count those moves on both sides. The order of the unique labels inside each group must match the corresponding integral indices.

```python
def slater_condon(bra, ket, h, g):
    """Electronic matrix element for sorted tuples. g[p,q,r,s] = <pq||rs>."""
    if len(bra) != len(ket) or any(tuple(sorted(set(d))) != d for d in (bra,ket)):
        raise ValueError("Expected equal-length increasing tuples of occupied indices")
    left = [i for i in bra if i not in ket]
    right = [i for i in ket if i not in bra]
    common = [i for i in ket if i in bra]
    rank = len(left)
    if rank > 2:
        return 0.
    moves = sum(bra.index(i)-k for k,i in enumerate(left))
    moves += sum(ket.index(i)-k for k,i in enumerate(right))
    phase = (-1)**moves
    if rank == 0:
        one = sum(h[i,i] for i in common)
        return one + .5*sum(g[i,j,i,j] for i in common for j in common)
    if rank == 1:
        a,i = left[0],right[0]
        return phase*(h[a,i]+sum(g[a,j,i,j] for j in common))
    a,b = left
    i,j = right
    return phase*g[a,b,i,j]

bra,ket = (0,1,6),(1,2,6)
manual = -(h[0,2]+g[0,1,2,1]+g[0,6,2,6])
print("signed single / Eh",manual)
np.testing.assert_allclose(slater_condon(bra,ket,h,g),manual,atol=1e-14)
```

```text
signed single / Eh -0.0006405672352588765
```

## 5 · Assemble the matrix and count structural zeros

For one determinant there are $2(6-2)+1(6-1)=13$ spin-preserving singles. Double substitutions include two alphas or one electron of each spin. Their count is $`\binom42+2\cdot4\cdot5=46`$. There are 30 triples. Together with the diagonal these sum to 90. Spatial symmetry and cancellations can make additional entries vanish. A small numerical element does not tell us its substitution rank.

```python
size = len(dets)
H = np.empty((size,size))
rank = np.zeros((size,size),int)
for row,I in enumerate(dets):
    for col,J in enumerate(dets):
        rank[row,col] = len(set(I)-set(J))
        H[row,col] = slater_condon(I,J,h,g)
np.testing.assert_allclose(H,H.T,atol=1e-12)
np.testing.assert_array_equal(np.bincount(rank[0]),[1,13,46,30])
assert np.all(H[rank>2]==0)
for k in range(4):
    mask = rank[0]==k
    print(k,"substitutions",mask.sum(),"entries above 1e-10",np.count_nonzero(abs(H[0,mask])>1e-10))
np.testing.assert_allclose(H[0,0]+mol.energy_nuc(),mf.e_tot,atol=1e-10,rtol=0)
```

```text
0 substitutions 1 entries above 1e-10 1
1 substitutions 13 entries above 1e-10 7
2 substitutions 46 entries above 1e-10 17
3 substitutions 30 entries above 1e-10 0
```

### Test all columns with a different algorithm

Multiplying by unit vector $`e_j`$ extracts column $j$. PySCF's `direct_spin1.contract_2e` acts through excitation strings in an alpha-by-beta CI array. Its input uses a special contracted tensor. Fold the one-electron terms into that tensor with `absorb_h1e` and the factor one half expected for this application. Passing the original electron repulsion tensor alone would test a different operator.

The comparison checks determinant ordering, spin labels, phases and both diagonal and off-diagonal values. Spectra alone cannot catch a consistent change of determinant signs.

```python
from pyscf.fci import direct_spin1
effective = direct_spin1.absorb_h1e(one,eri,n,ne,.5)
reference = np.empty_like(H)
for col in range(size):
    unit = np.zeros(shape)
    unit.ravel()[col] = 1.
    reference[:,col] = direct_spin1.contract_2e(effective,unit,n,ne).ravel()
print("largest discrepancy over",H.size,"elements / Eh",abs(reference-H).max())
np.testing.assert_allclose(H,reference,atol=2e-11,rtol=0)

energies,vectors = np.linalg.eigh(H)
ground = vectors[:,0].reshape(shape)
total = energies[0]+mol.energy_nuc()
s2,multiplicity = fci.spin_op.spin_square(ground,n,ne)
print("ROHF, FCI, correlation / Eh",mf.e_tot,total,total-mf.e_tot)
print("reference weight",abs(ground[0,0])**2,"S², multiplicity",s2,multiplicity)
np.testing.assert_allclose(s2,.75,atol=1e-8)
assert total <= mf.e_tot+1e-10
```

```text
largest discrepancy over 8100 elements / Eh 1.7763568394002505e-15
ROHF, FCI, correlation / Eh -7.613946168391892 -7.614156498992691 -0.0002103306007992245
reference weight 0.9999579647534427 S², multiplicity 0.7499999999999993 1.9999999999999993
```

Here full configuration interaction (FCI) means all determinants in the chosen basis and spin-projection sector. The finite basis and clamped nuclei still limit the result. The off-diagonal couplings mix determinants and lower the energy below the single-reference diagonal.

## 6 · Recover a singlet–triplet splitting from the same integrals

As a separate two-electron exercise, keep one electron in each of spatial orbitals 0 and 1. This two-configuration subproblem isolates the exchange contribution. Its splitting is specific to the frozen two-electron model. In the alpha-first convention the determinants are $`|0\alpha,1\beta\rangle`$ and $`|1\alpha,0\beta\rangle`$. The diagonal contains $J=(00|11)$ and the off-diagonal is $K=(01|10)$.

In the second determinant, reversing the orbital order to list orbital 0 first adds a minus sign. With our convention the symmetric **coefficient** combination therefore has antisymmetric spin and is the singlet. The two eigenvalues are $`h_{00}+h_{11}+J\pm K`$. The triplet is lower by $2K$.

```python
pair = [(0,n+1),(1,n)]
block = np.array([[slater_condon(I,J,h,g) for J in pair] for I in pair])
Jc,K = eri[0,0,1,1],eri[0,1,1,0]
print("two-electron block\n",block)
print("J, K, singlet minus triplet / Eh",Jc,K,2*K)
base = h[0,0]+h[1,1]+Jc
np.testing.assert_allclose(block,[[base,K],[K,base]],atol=1e-12)
np.testing.assert_allclose(np.diff(np.linalg.eigvalsh(block)),[2*K],atol=1e-12)
```

```text
two-electron block
 [[-5.876224   0.0062557]
 [ 0.0062557 -5.876224 ]]
J, K, singlet minus triplet / Eh 0.34397732209041254 0.006255722341198248 0.012511444682396495
```

## 7 · Explore the couplings

Pick a column and vary the display threshold. The heat map masks the diagonal to reveal smaller couplings. The bars compare the number allowed by substitution rank with those actually above the threshold in the selected column. Thresholding affects the display only. No matrix element is deleted from the diagonalization.

```python
def coupling_view(column,power):
    threshold = 10.**(-power)
    mag = abs(H).copy()
    np.fill_diagonal(mag,0)
    display_matrix = np.log10(np.maximum(mag,threshold))
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.9),layout="constrained")
    im = ax.imshow(display_matrix,cmap="viridis",vmin=-power,vmax=0,interpolation="nearest")
    fig.colorbar(im,ax=ax,shrink=.8,label="log₁₀ |Hᵢⱼ| in Eh")
    ax.axvline(column,color="white",ls=":",lw=1)
    ax.set(title="Off-diagonal couplings",xlabel="Ket index",ylabel="Bra index")
    ranks = np.arange(1,4)
    count = [np.count_nonzero(rank[:,column]==k) for k in ranks]
    active = [np.count_nonzero((rank[:,column]==k)&(mag[:,column]>threshold)) for k in ranks]
    bx.bar(ranks-.18,count,width=.36,color=blue,label="All of this rank")
    bx.bar(ranks+.18,active,width=.36,color=red,label="Above cutoff")
    bx.set(xticks=ranks,xlabel="Substitutions",ylabel="Determinants",ylim=(0,59),
           title=f"Ket {column}  ·  {dets[column]}")
    bx.legend(frameon=False,fontsize=8,ncol=2)
    plt.show()

coupling_view(0,8)
```

![LiH⁺ Hamiltonian couplings and allowed substitutions from the selected determinant](figures/Q09-slater-condon-rules-1.png)

```python
display(widgets.interactive(coupling_view,
    column=widgets.IntSlider(min=0,max=size-1,value=0,description="Ket",continuous_update=False),
    power=widgets.IntSlider(min=2,max=12,value=8,description="Cutoff p",continuous_update=False)))
```

## 8 · Worked diagnostic and source tour

**Change a determinant's phase.** Reverse the reference sign. This multiplies its row and column by minus one, so the diagonal is unchanged. Transform the eigenvector too. A physically consistent sign change preserves all energies whereas a single erroneous coupling need not.

```python
phases = np.ones(size)
phases[0] = -1
changed = phases[:,None]*H*phases[None,:]
new_ground = phases*vectors[:,0]
np.testing.assert_allclose(changed@new_ground,energies[0]*new_ground,atol=1e-12)
print("maximum matrix entry change / Eh",abs(changed-H).max())
```

```text
maximum matrix entry change / Eh 0.04707271505181328
```

**Why can a triple appear in the FCI wavefunction?** A direct reference-to-triple element is zero, but a sequence through intermediate singles or doubles can connect the two. A sparse Hamiltonian need not have sparse eigenvectors.

Read [Simons on the Slater–Condon rules](https://chem.libretexts.org/Bookshelves/Physical_and_Theoretical_Chemistry_Textbook_Maps/Advanced_Theoretical_Chemistry_%28Simons%29/06%3A_Electronic_Structure/6.06%3A_The_Slater-Condon_Rules) and [Sherrill and Schaefer on CI](https://doi.org/10.1016/S0065-3276%2808%2960532-8). Compare [PySCF's string ordering](https://pyscf.org/_modules/pyscf/fci/cistring.html) and [direct spin solver](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html) with sections 1 and 5. Q10 keeps the determinant machinery but contracts the wavefunction into smaller objects.

[← Q08](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q08-antisymmetry-and-determinants.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q10 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md)
