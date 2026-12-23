# M05 · Eigenvalues, eigenvectors and the π system of benzene

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.ipynb)

[← M04](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M04-matrices-and-operators.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)

**Why does benzene have six π orbitals but only four distinct π energies?** We will solve ethylene by hand, construct the benzene eigenvectors without a diagonalization routine, and compare with a self-consistent all-electron calculation. You can then weaken a single link and watch the degenerate levels separate.

M02 supplies complex phases, M03 the overlap metric and M04 the density matrix. We use an ideal planar hexagon and a nearest-neighbour Hückel model to isolate what symmetry predicts. Only the last experiment uses actual atomic orbitals and energies in hartree.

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

## 1 · An eigenvector keeps its direction

For a square matrix $H$, a nonzero vector $v$ is an eigenvector if $Hv=Ev$. Multiplication may reverse direction or return zero. Any nonzero multiple of $v$ is also a solution with the same eigenvalue. Normalization fixes the length, leaving an arbitrary phase.

Rearranging gives $(H-EI)v=0$. If the matrix were invertible, multiplying by its inverse would give only $v=0$. Thus the determinant must vanish. For a two-by-two matrix the determinant $ad-bc$ is zero precisely when the two columns fail to span a plane.

A Hermitian Hamiltonian has real eigenvalues. Multiply on the left by $`v^\dagger`$ to get $`E=v^\dagger Hv/(v^\dagger v)`$. The numerator equals its own conjugate. For two eigenvectors compare the two ways of evaluating the same scalar.

```math
\langle u|Hv\rangle=E_v\langle u|v\rangle,\qquad
\langle Hu|v\rangle=E_u\langle u|v\rangle.
```

Their equality implies $`(E_v-E_u)\langle u|v\rangle=0`$. Distinct energies force orthogonality. Equal energies allow a choice of orthonormal basis within their shared subspace.

## 2 · Ethylene without a solver

Retain one perpendicular p orbital on each carbon, neglect overlap between distinct sites, and assign the same on-site energy $`\alpha`$ and a negative hopping integral $`\beta`$. These approximations define the model. The two π electrons occupy the lower spatial orbital.

```math
H=\begin{pmatrix}\alpha&\beta\\\beta&\alpha\end{pmatrix},
\qquad \det(H-EI)=(\alpha-E)^2-\beta^2=0.
```

The first row gives $`(\alpha-E)c_1+\beta c_2=0`$. At $`E=\alpha+\beta`$ the coefficients have equal signs. At $`\alpha-\beta`$ they have opposite signs. With unit overlap metric the normalization is $`1/\sqrt{2}`$. The gap is $`2|\beta|`$. Use $`\alpha=0`$ as energy origin and $`|\beta|=1`$ as energy unit.

```python
def huckel(n, ring=False, beta=-1.0, alpha=0.0, closing=1.0):
    """Nearest-neighbor chain or ring. closing scales only the last link."""
    if n < 2 or (ring and n < 3):
        raise ValueError("Need two sites for a chain or three for a ring")
    h = np.eye(n)*alpha
    i = np.arange(n-1)
    h[i, i+1] = h[i+1, i] = beta
    if ring:
        h[0, -1] = h[-1, 0] = beta*closing
    return h

H2 = huckel(2)
vectors = np.array([[1,1],[1,-1]])/np.sqrt(2)
energies = np.array([-1.,1.])
print("H times both columns\n",H2@vectors)
print("transformed H\n",vectors.T@H2@vectors)
np.testing.assert_allclose(H2@vectors,vectors*energies)
np.testing.assert_allclose(vectors.T@vectors,np.eye(2),atol=1e-14)
```

```text
H times both columns
 [[-0.7071068  0.7071068]
 [-0.7071068 -0.7071068]]
transformed H
 [[-1.  0.]
 [-0.  1.]]
```

## 3 · Close a ring and derive the allowed phases

Number the carbon sites $`j=0,\ldots,5`$ cyclically. The Hamiltonian at one site sees two neighbours. A shift by one site should multiply a travelling wave by the same phase everywhere. Try $`v_j=A e^{ikj}`$. Inserting this into the row equation gives

```math
\begin{aligned}
(Hv)_j&=\alpha v_j+\beta(v_{j-1}+v_{j+1})\\[0pt]
&=[\alpha+\beta(e^{-ik}+e^{ik})]v_j,\\[0pt]
E(k)&=\alpha+2\beta\cos k.
\end{aligned}
```

Single-valuedness requires $`v_{j+6}=v_j`$, hence $e^{6ik}=1$ and $`k_m=2\pi m/6`$. Six equal squared magnitudes give $`A=1/\sqrt6`$. Distinct waves are orthogonal since the sum of six powers of a nontrivial sixth root of unity vanishes. Pairing $m$ with $6-m$ leaves the cosine unchanged. The modes 0 and 3 are their own partners.

```python
nsite = 6
sites = np.arange(nsite)
k = 2*np.pi*sites/nsite
waves = np.exp(1j*sites[:,None]*k[None,:])/np.sqrt(nsite)
analytic = -2*np.cos(k)
H = huckel(nsite, ring=True)
print("Hamiltonian\n",H)
for m in sites:
    print(f"m={m}   k/π={k[m]/np.pi:6.3f}   E/|β|={analytic[m]:5.2f}")
np.testing.assert_allclose(waves.conj().T@waves,np.eye(6),atol=2e-15)
np.testing.assert_allclose(H@waves,waves*analytic,atol=2e-15)
```

```text
Hamiltonian
 [[ 0. -1.  0.  0.  0. -1.]
 [-1.  0. -1.  0.  0.  0.]
 [ 0. -1.  0. -1.  0.  0.]
 [ 0.  0. -1.  0. -1.  0.]
 [ 0.  0.  0. -1.  0. -1.]
 [-1.  0.  0.  0. -1.  0.]]
m=0   k/π= 0.000   E/|β|=-2.00
m=1   k/π= 0.333   E/|β|=-1.00
m=2   k/π= 0.667   E/|β|= 1.00
m=3   k/π= 1.000   E/|β|= 2.00
m=4   k/π= 1.333   E/|β|= 1.00
m=5   k/π= 1.667   E/|β|=-1.00
```

## 4 · Diagonalization is a basis change

Stack orthonormal eigenvectors as columns of $V$. The relation $`HV=V\Lambda`$ implies $`V^\dagger HV=\Lambda`$ and $`H=V\Lambda V^\dagger`$. Multiplying a two-dimensional array by a final-axis vector in NumPy scales its columns. This implements the product $`V\Lambda`$ without constructing the diagonal matrix.

Use `eigh` for the real symmetric matrix. It sorts energies in ascending order. Sorting the independently derived levels gives an energy test. A residual checks the accompanying vectors. A trace check alone is weak because many different spectra sum to zero.

```python
e,V = np.linalg.eigh(H)
print("ascending energies",e)
print("largest residual",np.max(np.abs(H@V-V*e)))
np.testing.assert_allclose(e,np.sort(analytic),atol=1e-13)
np.testing.assert_allclose((V*e)@V.T,H,atol=1e-13)
np.testing.assert_allclose(np.trace(H),e.sum(),atol=1e-13)
np.testing.assert_allclose(np.trace(H@H),sum(e**2))
```

```text
ascending energies [-2. -1. -1.  1.  1.  2.]
largest residual 5.551115123125783e-16
```

### Why matching columns fails

The real solver returns standing waves. Our constructed columns are complex travelling waves. If $W$ holds an orthonormal pair with the same eigenvalue, $WU$ is another valid pair for every two-dimensional unitary $U$. A basis-independent comparison uses the projector $`P=WW^\dagger`$. Rotating the pair cancels $`U U^\dagger`$ and $P^2=P$.

Compare the pair at $E=-1$ using modes 1 and 5. The entries of the overlap matrix can vary across machines. Its columns must still be orthonormal.

```python
W = waves[:,[1,5]]
B = V[:,1:3]
overlap = W.conj().T@B
print("magnitudes of overlaps\n",abs(overlap))
P = W@W.conj().T
np.testing.assert_allclose(P,B@B.T,atol=1e-13)
np.testing.assert_allclose(P@P,P,atol=1e-13)
np.testing.assert_allclose(overlap.conj().T@overlap,np.eye(2),atol=1e-13)
```

```text
magnitudes of overlaps
 [[0.7071068 0.7071068]
 [0.7071068 0.7071068]]
```

## 5 · Turn eigenvectors into a chemical prediction

There are six π electrons. Doubly occupy modes 0, 1 and 5. The sum of occupied energies in this independent-electron model is $2(-2-1-1)=-8$ in our units. Three isolated ethylene π systems have total energy $-6$. The difference is a **model** estimate of π stabilization. It excludes changes in the σ framework, electron repulsion beyond the parametrization and nuclear terms.

For a separation of $d$ sites, the density element is a sum of three occupied phase factors.

```math
D_{j,j+d}=\frac{2}{6}\left[1+2\cos(2\pi d/6)\right].
```

At $d=0$ each site carries one electron. At $d=1$ each edge has π bond order $2/3$. This quantity belongs to the orthogonal Hückel basis. A raw off-diagonal AO density element from a different basis does not have that interpretation.

```python
D = 2*V[:,:3]@V[:,:3].T
print("density\n",D)
print("π energy, electron count",np.trace(D@H),np.trace(D))
np.testing.assert_allclose(D[0],(1+2*np.cos(k))/3,atol=1e-14)
np.testing.assert_allclose(D@D,2*D,atol=1e-13)
np.testing.assert_allclose(np.trace(D@H),-8)
```

```text
density
 [[ 1.         0.6666667  0.        -0.3333333  0.         0.6666667]
 [ 0.6666667  1.         0.6666667  0.        -0.3333333 -0.       ]
 [ 0.         0.6666667  1.         0.6666667  0.        -0.3333333]
 [-0.3333333  0.         0.6666667  1.         0.6666667 -0.       ]
 [ 0.        -0.3333333  0.         0.6666667  1.         0.6666667]
 [ 0.6666667 -0.        -0.3333333 -0.         0.6666667  1.       ]]
π energy, electron count -8.000000000000004 6.000000000000002
```

## 6 · Weaken one link

Let the edge between sites 5 and 0 have coupling $`\lambda\beta`$. At zero the **graph** is an open six-site chain. The displayed hexagon keeps site labels fixed. This parameter is a change of the electronic model, not a molecular reaction coordinate. At one, the two degenerate pairs return. Watch how the eigenvectors rearrange and how their occupied sum restores the uniform bond orders.

The first panel offsets coincident levels horizontally for visibility. In the middle panel the sign is encoded by colour and the area by the squared coefficient. A solver can reverse all signs. Moving the orbital selector within a degenerate pair can show different patterns with identical energy.

```python
edges = (sites+1)%6
xy = np.column_stack((np.cos(k),np.sin(k)))
def ring_view(link, orbital):
    h = huckel(6,ring=True,closing=link)
    vals,vec = np.linalg.eigh(h)
    density = 2*vec[:,:3]@vec[:,:3].T
    state = vec[:,orbital-1]
    fig,(ax,bx,cx)=plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    for j,en in enumerate(vals):
        ax.hlines(en,j-.4,j+.4,lw=4,color=red if j==orbital-1 else blue)
    ax.set(xticks=sites,xticklabels=sites+1,xlabel="Orbital",ylabel="E / |β|",
           title=f"Gap {vals[3]-vals[2]:.3f}",ylim=(-2.25,2.25))
    for i,j in zip(sites,edges):
        bx.plot(*xy[[i,j]].T,color=".6",lw=1.8 if i!=5 else 1.8*link,zorder=0)
        bx.text(*(1.38*xy[i]),str(i),ha="center",va="center")
    bx.scatter(*xy.T,s=1900*state**2,c=np.where(state>0,blue,red))
    bx.set(aspect="equal",xlim=(-1.65,1.65),ylim=(-1.6,1.6),title=f"Orbital {orbital}")
    bx.axis("off")
    cx.bar(sites,density[sites,edges],color=[blue]*5+[gold])
    cx.axhline(2/3,color=red,ls="--",lw=1)
    cx.set(xticks=sites,xticklabels=[f"{i}–{j}" for i,j in zip(sites,edges)],
           ylim=(0,1.05),ylabel="π bond order",title=f"Closing link {link:.2f}")
    plt.show()

ring_view(1.,2)
ring_view(.4,2)
```

![Benzene pi levels, orbital amplitudes and bond orders](figures/M05-eigenvalues-and-eigenvectors-1.png)

![Benzene pi levels, orbital amplitudes and bond orders](figures/M05-eigenvalues-and-eigenvectors-2.png)

```python
display(widgets.interactive(ring_view,
    link=widgets.FloatSlider(min=0,max=1,step=.02,value=1.,description="Link",continuous_update=False),
    orbital=widgets.IntSlider(min=1,max=6,value=2,description="Orbital",continuous_update=False)))
```

## 7 · Check the symmetry prediction against an all-electron calculation

Construct a planar regular hexagon with C–C = 1.397 Å and outward C–H = 1.080 Å. These are chosen model lengths. For a regular hexagon the radius equals the side because the angle at the centre is 60°. In STO-3G the six carbon $`2p_z`$ functions span the entire space odd under reflection through the plane. The other functions are even. The product of an even and odd function integrates to zero. The closed-shell Fock operator preserves the reflection symmetry for the symmetric solution.

Solve the full 42-electron RHF problem first. Then select the odd block by AO labels. In a larger basis higher angular momenta or multiple radial functions would expand this block. Hard-coding six indices would silently break the test.

```python
atoms = [(label,(radius*x,radius*y,0.))
         for label,radius in [("C",1.397),("H",2.477)] for x,y in xy]
mol = gto.M(atom=atoms,unit="Angstrom",basis="sto-3g",verbose=0)
mf = scf.RHF(mol).run(conv_tol=1e-11,conv_tol_grad=1e-8)
assert mf.converged
pz = [i for i,s in enumerate(mol.ao_labels(fmt=False)) if s[1:] == ("C","2p","z")]
rest = np.setdiff1d(np.arange(mol.nao_nr()),pz)
assert len(pz)==6
F,S = mf.get_fock(),mol.intor("int1e_ovlp")
print("electrons, AOs, odd AO indices",mol.nelectron, mol.nao_nr(), pz)
for M in [F,S]:
    print("max odd-even coupling",abs(M[np.ix_(pz,rest)]).max())
    np.testing.assert_allclose(M[np.ix_(pz,rest)],0,atol=1e-7)
```

```text
electrons, AOs, odd AO indices 42 36 [4, 9, 14, 19, 24, 29]
max odd-even coupling 6.402529657962837e-16
max odd-even coupling 0.0
```

Here the basis has nonzero overlap. Projecting the orbital equation onto each bra gives $`F_\pi C_\pi=S_\pi C_\pi\epsilon`$. Solve the generalized problem with SciPy and compare with the Fourier basis. Planar cyclic symmetry makes both Fock and overlap matrices invariant under a common shift of the site labels. The same travelling waves diagonalize both. The energy of a wave is now a ratio of two expectation values.

```python
from scipy.linalg import eigh
block = np.ix_(pz,pz)
Fp,Sp = F[block],S[block]
eps,Cp = eigh(Fp,Sp)
def diagonal_of(M):
    return np.diag(waves.conj().T@M@waves).real
pred = diagonal_of(Fp)/diagonal_of(Sp)
print("π orbital energies / Eh",eps)
print("Fourier predictions / Eh",np.sort(pred))
print("adjacent spacings / Eh",np.diff(eps))
np.testing.assert_allclose(Cp.T@Sp@Cp,np.eye(6),atol=1e-10)
np.testing.assert_allclose(Fp@Cp,(Sp@Cp)*eps,atol=1e-10)
np.testing.assert_allclose(np.sort(pred),eps,atol=1e-6,rtol=0)
np.testing.assert_allclose(eps[[1,3]],eps[[2,4]],atol=1e-6,rtol=0)
Dpi = mf.make_rdm1()[block]
print("π electrons from full SCF",np.trace(Dpi@Sp))
np.testing.assert_allclose(np.trace(Dpi@Sp),6,atol=1e-7)
```

```text
π orbital energies / Eh [-0.4549714 -0.2792583 -0.2792583  0.2679252  0.2679252  0.5018783]
Fourier predictions / Eh [-0.4549714 -0.2792583 -0.2792583  0.2679252  0.2679252  0.5018783]
adjacent spacings / Eh [0.1757132 0.        0.5471835 0.        0.2339531]
π electrons from full SCF 6.0000000000000036
```

Two pairs remain degenerate within numerical precision. The nonzero spacings need not have the Hückel ratio of 1 to 2 to 1. Longer-range matrix elements and overlap enter the all-electron result. Neither orbital spectrum directly measures optical excitation energies. Chapter 08 builds a response calculation for that purpose.

## 8 · Worked extensions and sources

**How sensitive is one bond?** At a nondegenerate occupied–empty boundary, the derivative of the sum of doubly occupied eigenvalues is $`\mathrm{Tr}(D\,dH/d\lambda)`$. Differentiate $Hv=Ev$, left-multiply by $`v^\dagger`$ and cancel $`v^\dagger H\,dv=E v^\dagger dv`$. Inside a fully occupied degenerate pair take the trace over the pair. Both symmetric matrix entries vary, giving $`2\beta D_{05}`$.

```python
def occupied_energy(lam):
    return 2*np.linalg.eigvalsh(huckel(6,ring=True,closing=lam))[:3].sum()

step = 1e-5
fd = (occupied_energy(1+step)-occupied_energy(1-step))/(2*step)
print("finite difference and density prediction",fd,-2*D[0,5])
np.testing.assert_allclose(fd,-2*D[0,5],atol=1e-8,rtol=0)
```

```text
finite difference and density prediction -1.3333333333420683 -1.3333333333333337
```

**What fails for a four-membered ring?** The same construction gives energies $-2,0,0,2$. With four electrons the middle pair is partially filled. Doubly occupying an arbitrary single member makes the density depend on which vector was selected. The six-site closed-shell projector argument required an entire occupied pair.

Read [MIT 5.61, lecture 26 on Hückel theory](https://ocw.mit.edu/courses/5-61-physical-chemistry-fall-2017/0d3d7427e4180c2e1b59bb0c09827092_MIT5_61F17_lec26.pdf) alongside the hand solution. Compare [SciPy's Hermitian generalized eigensolver](https://docs.scipy.org/doc/scipy/reference/generated/scipy.linalg.eigh.html) with [PySCF's SCF implementation](https://pyscf.org/_modules/pyscf/scf/hf.html), especially `eig` and `get_fock`. [Szabo and Ostlund](https://store.doverpublications.com/products/9780486691862) provide a route into secular equations.

Continue with P01 to apply these ideas to a complete molecular density in a nonorthogonal basis.

[← M04](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M04-matrices-and-operators.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)
