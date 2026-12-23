# M10 · Tensor contractions from AO integrals to LiH correlation

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M10-tensors-and-einsum.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M10-tensors-and-einsum.ipynb)

[← M09](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)

**How can swapping two indices change a correlation energy while leaving every array shape unchanged?** Start with the molecular integrals of lithium hydride. Build Coulomb and exchange matrices, transform a four-index tensor into molecular orbitals, and calculate an MP2 energy using both loops and array contractions.

M04 introduced operator matrices and M05 introduced orbital energies. The calculation here is a preview of electron correlation. We use real canonical restricted Hartree–Fock orbitals throughout the energy calculation. PySCF evaluates AO integrals and supplies a converged reference. We explicitly implement the contractions, including the direct and exchange terms, and verify each stage against a separate route.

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

## 1 · A tensor starts with an index contract

A scalar needs no index, an orbital coefficient vector needs one, and a density matrix needs two. A two-electron integral has four basis labels because there is a bra and a ket on each of two electrons. Tensor order here counts indices. It is distinct from matrix rank in M06.

Use chemists' notation. Positions 1 and 2 include the spatial coordinates of different electrons. The first pair of indices describes a charge distribution at position 1, the second at position 2.

```math
(\mu\nu|\lambda\eta)=
\iint \chi_\mu^*(1)\chi_\nu(1)
\frac{1}{r_{12}}\chi_\lambda^*(2)\chi_\eta(2)\,d^3r_1d^3r_2.
```

For real orbitals, swapping partners in either pair preserves the product. Exchanging the two pairs renames the integration variables. These operations generate up to eight equal entries. Exchanging only the middle two indices generally changes which products occupy the same point.

Choose a fixed distance of 1.60 Å along z and a minimal basis. This is a reproducible teaching geometry. We make no claim about a converged equilibrium length or basis limit.

```python
from pyscf import ao2mo, mp
mol = gto.M(atom="Li 0 0 0; H 0 0 1.60",basis="sto-3g",unit="Angstrom",verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-13,conv_tol_grad=1e-9)
assert mf.converged
C,eps = mf.mo_coeff,mf.mo_energy
n = C.shape[0]
o = mol.nelectron//2
v = n-o
O,V = C[:,:o],C[:,o:]
eri = mol.intor("int2e",aosym="s1")
print("AO labels",mol.ao_labels())
print("occupied, virtual",o,v,"orbital energies / Eh",eps)
print("shape, bytes",eri.shape,eri.nbytes)
print("(00|55)",eri[0,0,5,5]," (05|05)",eri[0,5,0,5])
for axes in [(1,0,2,3),(0,1,3,2),(2,3,0,1)]:
    np.testing.assert_allclose(eri,eri.transpose(axes),atol=1e-13)
```

```text
AO labels ['0 Li 1s    ', '0 Li 2s    ', '0 Li 2px   ', '0 Li 2py   ', '0 Li 2pz   ', '1 H 1s    ']
occupied, virtual 2 4 orbital energies / Eh [-2.3487619 -0.2852707  0.0782166  0.1639413  0.1639413  0.5477084]
shape, bytes (6, 6, 6, 6) 10368
(00|55) 0.3294958325435602  (05|05) 0.003969330675308946
```

The array has six choices on each axis. `aosym="s1"` requests all entries so that indexing is transparent. Packed formats exploit symmetry to store fewer numbers. Always identify a packed pair before reshaping a returned array.

## 2 · Read a contraction without guessing the transpose

Take the spin-summed density $D=2OO^T$ where $O$ contains occupied columns. The Coulomb and exchange builds for real orbitals are

```math
J_{\mu\nu}=\sum_{\lambda\eta}(\mu\nu|\lambda\eta)D_{\lambda\eta},
\qquad
K_{\mu\nu}=\sum_{\lambda\eta}(\mu\lambda|\nu\eta)D_{\lambda\eta}.
```

In `einsum` label the first operand in its **actual storage order**, then label the second operand, then write the desired output. Letters absent from the output are summed. Use u, v, w, x for the four Greek labels. Coulomb keeps the first two axes. Exchange keeps the first and third. The same four loops compute both.

```python
D = 2*O@O.T
J = np.zeros((n,n))
K = np.zeros_like(J)
for u in range(n):
    for k in range(n):
        for w in range(n):
            for x in range(n):
                J[u,k] += eri[u,k,w,x]*D[w,x]
                K[u,k] += eri[u,w,k,x]*D[w,x]

np.testing.assert_allclose(J,np.einsum("uvwx,wx->uv",eri,D),atol=1e-12)
np.testing.assert_allclose(K,np.einsum("uwvx,wx->uv",eri,D),atol=1e-12)
Jref,Kref = mf.get_jk(mol,D)
np.testing.assert_allclose(J,Jref,atol=1e-11)
np.testing.assert_allclose(K,Kref,atol=1e-11)
print("Coulomb and exchange at AO 0",J[0,0],K[0,0])
```

```text
Coulomb and exchange at AO 0 4.073123736782878 3.3648540802181346
```

For a closed shell the density of either spin is $D/2$. Coulomb sees both spins. Exchange acts only between equal spins. The restricted Fock matrix is therefore $F=h+J-K/2$. Pair interactions enter the energy with a further half to avoid counting both particle orders. The one-electron part has no such factor.

```python
h = mf.get_hcore()
F = h+J-.5*K
E = np.einsum("uv,vu->",D,h)+.5*np.einsum("uv,vu->",D,J-.5*K)+mol.energy_nuc()
print("reconstructed RHF / Eh",E," reference",mf.e_tot)
np.testing.assert_allclose(E,mf.e_tot,rtol=0,atol=1e-10)
np.testing.assert_allclose(C.T@F@C,np.diag(eps),atol=1e-7)
```

```text
reconstructed RHF / Eh -7.861864769808643  reference -7.861864769808645
```

## 3 · Transform four indices one at a time

Insert $`\phi_p=\sum_\mu\chi_\mu C_{\mu p}`$ at each orbital position. Coefficients from the two conjugated orbitals acquire stars. Pull the coefficients outside the integrals. No extra overlap matrix belongs here. The AO integrals already contain the products of basis functions.

```math
(pq|rs)=
\sum_{\mu\nu\lambda\eta} C_{\mu p}^* C_{\nu q}
C_{\lambda r}^* C_{\eta s}
(\mu\nu|\lambda\eta).
```

For one output element this is a sum over four AO indices. Computing all $n^4$ outputs independently would take order $n^8$ work. First contract $`\mu`$ once for all the other indices, then reuse the result.

```math
T_{p\nu\lambda\eta}=\sum_\mu C_{\mu p}^*(\mu\nu|\lambda\eta),
\qquad U_{pq\lambda\eta}=\sum_\nu T_{p\nu\lambda\eta} C_{\nu q}.
```

Two further contractions complete the transformation. Each step computes order $n^4$ elements with one sum of length $n$. The leading cost is order $n^5$ for four full index ranges. Restricting the ranges early often saves considerable work. The first array below has shape $(o,n,n,n)$ when the first matrix is $O$.

```python
def transform_eri(eri, C1, C2, C3, C4):
    """Four successive contractions of real AO integrals in chemists' order."""
    a = np.einsum("up,uvwx->pvwx",C1.conj(),eri,optimize=True)
    b = np.einsum("vq,pvwx->pqwx",C2,a,optimize=True)
    c = np.einsum("wr,pqwx->pqrx",C3.conj(),b,optimize=True)
    return np.einsum("xs,pqrx->pqrs",C4,c,optimize=True)

full = transform_eri(eri,C,C,C,C)
G = transform_eri(eri,O,V,O,V)
print("full and occupied–virtual shapes",full.shape,G.shape)
print("block entries",G.size,"versus",full.size)
np.testing.assert_allclose(G,full[:o,o:,:o,o:],atol=1e-13)
check = ao2mo.kernel(mol,(O,V,O,V),compact=False).reshape(o,v,o,v)
np.testing.assert_allclose(G,check,atol=1e-11)
```

```text
full and occupied–virtual shapes (6, 6, 6, 6) (2, 4, 2, 4)
block entries 64 versus 1296
```

### Test one integral at the lowest level

Choose the largest magnitude entry so that a zero from symmetry cannot mask a bug. Local virtual index zero labels full MO number $o$. Converting a local virtual index into a global MO number twice is as dangerous as omitting the offset.

```python
i,a,j,b = np.unravel_index(abs(G).argmax(),G.shape)
element = 0.
for u,k,w,x in np.ndindex(eri.shape):
    element += C[u,i]*C[k,o+a]*C[w,j]*C[x,o+b]*eri[u,k,w,x]
print("local iajb",tuple(map(int,(i,a,j,b))))
print("MO indices",tuple(map(int,(i,o+a,j,o+b))))
print("direct summation",element,"four stages",G[i,a,j,b])
np.testing.assert_allclose(element,G[i,a,j,b],atol=1e-13)
```

```text
local iajb (1, 3, 1, 3)
MO indices (1, 5, 1, 5)
direct summation 0.12392645812233943 four stages 0.12392645812233938
```

## 4 · From a tensor to a correlation energy

For the rest of the chapter use $i,j$ for occupied and $a,b$ for virtual spatial orbitals. In second-order perturbation theory each coupled excitation contributes a squared coupling divided by the unperturbed reference energy minus the excited energy. For canonical HF orbitals single excitations have zero coupling to the reference. A double excitation replaces $i,j$ by $a,b$, giving

```math
\Delta_{ij}^{ab}=\epsilon_i+\epsilon_j-\epsilon_a-\epsilon_b.
```

Build the denominator with four one-dimensional arrays on four different axes. A singleton dimension tells NumPy which axis can be repeated. The stored order here is **i, a, j, b** throughout.

For clarity, derive the closed-shell spin factors. Write $A=(ia|jb)$ and $B=(ib|ja)$. The antisymmetrized spin-orbital coupling is $`A\delta_{\sigma_i\sigma_a}\delta_{\sigma_j\sigma_b}-B\delta_{\sigma_i\sigma_b}\delta_{\sigma_j\sigma_a}`$. Sum its square over the four spin labels. Each squared term has four allowed assignments. The cross term requires all four spins equal and has two assignments.

```math
\frac14(4A^2+4B^2-4AB)=A^2+B^2-AB.
```

The quarter corrects the ordered spin-orbital sum for permutations of both the occupied and virtual pairs. In a full sum over $a,b$ the $B^2$ term becomes $A^2$ by relabeling, since the denominator is unchanged. The restricted second-order energy is therefore

```math
E^{(2)}=\sum_{iajb}\frac{(ia|jb)\left[2(ia|jb)-(ib|ja)\right]}{\Delta_{ij}^{ab}}.
```

This last relabeling applies to the sum. Individual displayed entries need not have the same interpretation as spin-resolved excitation probabilities.

```python
eo,ev = eps[:o],eps[o:]
den = (eo[:,None,None,None] - ev[None,:,None,None]
       +eo[None,None,:,None] - ev[None,None,None,:])
assert den.shape == G.shape and den.max() < 0
exchanged = G.transpose(0,3,2,1)
terms = G*(2*G-exchanged)/den
pairs = terms.sum(axis=(1,3))
corr = pairs.sum()
print("range of denominators / Eh",den.min(),den.max())
print("occupied pair contributions / mEh\n",1000*pairs)
print("MP2 correlation / Eh",corr,"total / Eh",E+corr)
ref = mp.MP2(mf).run()
np.testing.assert_allclose(corr,ref.e_corr,atol=1e-9,rtol=0)
```

```text
range of denominators / Eh -5.792940703448271 -0.7269746165276243
occupied pair contributions / mEh
 [[ -0.1497387  -0.0392433]
 [ -0.0392433 -12.6758702]]
MP2 correlation / Eh -0.012904095468131777 total / Eh -7.874768865276775
```

## 5 · Verify by enumerating spins

There are just sixteen spin assignments per spatial quartet. Sum the original expression, without a tensor transpose or a reduced spin factor. This independent check isolates the derivation from the optimized contraction. The two Kronecker products become Python equality tests.

```python
from itertools import product
spin_sum = 0.
for i,a,j,b in np.ndindex(G.shape):
    denominator = eo[i]+eo[j]-ev[a]-ev[b]
    for si,sa,sj,sb in product((0,1),repeat=4):
        direct = G[i,a,j,b] if si==sa and sj==sb else 0.
        exchange = G[i,b,j,a] if si==sb and sj==sa else 0.
        spin_sum += .25*(direct-exchange)**2/denominator
print("explicit spin sum",spin_sum,"PySCF",ref.e_corr)
np.testing.assert_allclose(spin_sum,corr,rtol=0,atol=1e-12)
wrong = np.sum(G*(2*G-G.transpose(2,3,0,1))/den)
print("mistaking pair interchange for exchange shifts E by",1000*(wrong-corr),"mEh")
assert abs(wrong-corr) > 1e-9
```

```text
explicit spin sum -0.012904095468131776 PySCF -0.012904095468131776
mistaking pair interchange for exchange shifts E by 0.0007828800294915061 mEh
```

Swapping both electron pairs gives $(jb|ia)=(ia|jb)$. It preserves the shape and silently removes the difference between direct and exchange. An H₂ minimal-basis example with just one occupied and one virtual orbital could never expose that mistake. LiH has enough distinct indices.

## 6 · Inspect a pair block

Select two occupied indices. Each image has local virtual indices $a$ on rows and $b$ on columns. The first two panels share a colour scale and transpose into each other. The third uses its own scale for signed energy contributions. For $i=j$ the integral block is symmetric. Switch to $`i\ne j`$ and find which virtual pair makes the difference visible. A simultaneous sign change of an MO can alter integral colours without changing the energy.

```python
def pair_view(i,j):
    direct = G[i,:,j,:]
    exchange = exchanged[i,:,j,:]
    contribution = 1000*terms[i,:,j,:]
    bound = abs(direct).max()
    fig,axes = plt.subplots(1,3,figsize=(11,3.7),layout="constrained")
    for ax,data,title,scale in zip(axes,[direct,exchange,contribution],
            ["Direct / Eh","Exchange / Eh",f"Pair sum {contribution.sum():.4f} mEh"],
            [bound,bound,abs(contribution).max()]):
        scale = max(scale,1e-15)
        img = ax.imshow(data,cmap="RdBu_r",vmin=-scale,vmax=scale)
        ax.set(xticks=range(v),yticks=range(v),xlabel="Virtual b",ylabel="Virtual a",title=title)
        fig.colorbar(img,ax=ax,shrink=.72)
    fig.suptitle(f"LiH   ·   occupied orbitals {i} and {j}")
    plt.show()

pair_view(0,1)
```

![Direct and exchange integrals and MP2 pair contributions in LiH](figures/M10-tensors-and-einsum-1.png)

```python
display(widgets.interactive(pair_view,
    i=widgets.IntSlider(min=0,max=o-1,value=0,description="Occupied i",continuous_update=False),
    j=widgets.IntSlider(min=0,max=o-1,value=1,description="Occupied j",continuous_update=False)))
```

## 7 · Two practical extensions

**Freeze the lowest occupied orbital.** Keep the original Hartree–Fock reference and exclude double excitations involving occupied orbital zero. In the pair table this removes row zero and column zero. The remaining diagonal term should match a separate frozen-core calculation.

```python
frozen = mp.MP2(mf,frozen=1).run()
print("frozen-core correction / Eh",frozen.e_corr)
np.testing.assert_allclose(pairs[1:,1:].sum(),frozen.e_corr,atol=1e-9,rtol=0)
for size in [6,50,100,300]:
    print(f"{size:3d} AOs   {8*size**4/2**20:12.3f} MiB for one dense real tensor")
```

```text
frozen-core correction / Eh -0.01267587021530609
  6 AOs          0.010 MiB for one dense real tensor
 50 AOs         47.684 MiB for one dense real tensor
100 AOs        762.939 MiB for one dense real tensor
300 AOs      61798.096 MiB for one dense real tensor
```

**Estimate memory before allocating.** At 300 AOs even a single unpacked tensor is tens of GiB. This code holds the AO integrals and intermediate arrays simultaneously. Transforming a block reduces later dimensions, but cannot remove the original allocation. Look for packed pairs, direct integral evaluation, disk-backed transformations or density fitting for larger applications. The small basis here illustrates indices and is inadequate for a quantitative correlation benchmark.

**Source tour.** Read [Møller and Plesset's perturbation theory paper](https://doi.org/10.1103/PhysRev.46.618) for the reference partition. Follow [PySCF's in-core AO transformation](https://pyscf.org/_modules/pyscf/ao2mo/incore.html) and [restricted MP2 implementation](https://pyscf.org/_modules/pyscf/mp/mp2.html). Identify the occupied–virtual block, the denominator and the exchange permutation. Compare with [Helgaker, Jørgensen and Olsen](https://onlinelibrary.wiley.com/doi/book/10.1002/9781119019572) for the spin-orbital derivation.

You now have two ways of reading a scientific array. Its shape says which operations can run. Its index definitions say which operations compute the intended physics. Continue with P01 to put the overlap, density and operator contractions together.

[← M09](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)
