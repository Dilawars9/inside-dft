# Q02 · Hilbert spaces, bras and kets in HeH⁺

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.ipynb)

[← Q01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q03 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q03-operators-and-observables.md)

**How can two legitimate squared overlaps add up to more than one?** Work with the occupied orbital of helium hydride, HeH⁺. Translate between functions, Dirac notation and arrays. Build the dual basis and a projector from scratch, then compare two ways of asking where an orbital lies.

Use M03 for projection and Q01 for the Born rule. HeH⁺ contains two electrons. We study one normalized spatial orbital of a closed-shell Hartree–Fock determinant. Its squared overlaps are single-orbital diagnostics. They do not define a unique atomic charge.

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

## 1 · From vectors to a Hilbert space

A ket $`|\psi\rangle`$ denotes a vector independently of the coordinates chosen to represent it. Its bra $`\langle\psi|`$ is the rule that takes a ket $`|\phi\rangle`$ to the complex number $`\langle\psi|\phi\rangle`$. We use the physics convention of linearity in the second argument.

```math
\langle a\psi+b\eta|\phi\rangle
=a^*\langle\psi|\phi\rangle+b^*\langle\eta|\phi\rangle,\qquad
\langle\psi|\phi\rangle=\int\psi^*(\mathbf r)\phi(\mathbf r)\,d^3r.
```

A Hilbert space is an inner-product space complete in the norm induced by that product. Completeness means that if a sequence becomes arbitrarily close to itself in the tail, it has a limit inside the space. Square-integrable functions, identified when equal almost everywhere, form such a space. A finite collection of independent Gaussian functions spans a complete finite-dimensional subspace. Its span still misses most molecular wavefunctions.

In a discrete orthonormal basis, taking the bra is conjugate transposition of the coordinate column. With nonorthogonal AOs arranged as a row $`X=(|\chi_1\rangle,\ldots,|\chi_K\rangle)`$, write $`|\psi\rangle=Xc`$. Then $`\langle\psi|=c^\dagger X^\dagger`$ and the row acting on **another coefficient column** is $`c^\dagger S`$, where $`S=X^\dagger X`$.

## 2 · A two-function molecular example

Place He at the origin and H at 1.46 bohr. With nuclear charges 2 and 1 and total charge +1 there are two electrons in a singlet. A minimal basis gives exactly two normalized 1s-like functions. This choice makes every entry visible. Later we repeat the projection with a larger target space.

```python
def hydride(basis):
    mol = gto.M(atom="He 0 0 0; H 0 0 1.46",unit="Bohr",basis=basis,
                charge=1,spin=0,verbose=0)
    mf = scf.RHF(mol).run(conv_tol=1e-12)
    assert mf.converged and mol.nelectron == 2
    return mol,mf

mol,mf = hydride("sto-3g")
S = mol.intor("int1e_ovlp")
c = mf.mo_coeff[:,0].copy()
if c[0] < 0:
    c *= -1
print("basis order",mol.ao_labels())
print("S\n",S,"\ncoefficient ket",c)
print("bra acting on coefficients",c.conj()@S)
np.testing.assert_allclose(np.vdot(c,S@c),1)
np.testing.assert_allclose(mf.make_rdm1(),2*np.outer(c,c),atol=1e-12)
```

```text
basis order ['0 He 1s    ', '1 H 1s    ']
S
 [[1.        0.5379978]
 [0.5379978 1.       ]]
coefficient ket [0.8763708 0.2025121]
bra acting on coefficients [0.9853219 0.6739977]
```

## 3 · Coordinates and overlaps answer different questions

The expansion coefficients are $`c^\mu`$ in $`|\psi\rangle=\sum_\mu|\chi_\mu\rangle c^\mu`$. Contract with a basis bra. Each result is an overlap $`b_\nu`$, sometimes called a covariant component.

```math
b_\nu=\langle\chi_\nu|\psi\rangle=\sum_\mu S_{\nu\mu}c^\mu,\qquad b=Sc.
```

For each normalized AO the squared overlap is the probability for a separate yes/no projection. Adding them would give $`\sum_\nu |b_\nu|^2=c^\dagger S^2c`$. The required normalization is $`c^\dagger S c`$. The difference is an overlap of alternatives. The outcomes of the two questions are not mutually exclusive.

```python
b = S@c
print("coefficients",c," overlaps",b)
print("separate yes probabilities",abs(b)**2," sum",np.vdot(b,b).real)
print("correct total",np.vdot(c,b))
assert np.all(abs(b)**2 <= 1+1e-12)
assert np.vdot(b,b).real > 1
```

```text
coefficients [0.8763708 0.2025121]  overlaps [0.9853219 0.6739977]
separate yes probabilities [0.9708592 0.4542728]  sum 1.4251320328269603
correct total 1.0
```

For a direct counterexample take the He function itself as the target. Its overlap with itself is one. The H test still has probability $`|S_{12}|^2`$. These probabilities refer to different experiments on identically prepared copies.

## 4 · Construct the dual basis

We need bras that extract coefficients exactly. Seek a second list $Y=XM$ satisfying $`Y^\dagger X=I`$. This gives $`M^\dagger S=I`$. Hermiticity implies $M=S^{-1}$. In a two-function real basis with off-diagonal overlap $s$, the first dual function is $`(\chi_1-s\chi_2)/(1-s^2)`$. Taking its overlap with $`\chi_2`$ cancels both terms.

```math
\langle\chi^\mu|\chi_\nu\rangle=\delta^\mu_\nu,\qquad
\sum_\mu|\chi_\mu\rangle\langle\chi^\mu|
= X S^{-1}X^\dagger.
```

The last operator acts as the identity inside the span and as zero on its orthogonal complement. To see the reconstruction, apply it to $Xc$ and cancel $S^{-1}S$. In code solve a linear system against the identity only when all dual vectors are needed.

```python
I = np.eye(len(S))
dual = np.linalg.solve(S,I)
s = S[0,1]
np.testing.assert_allclose(dual[:,0],np.array([1.,-s])/(1-s*s))
print("dual coefficients\n",dual)
print("dual against original\n",dual.T@S)
np.testing.assert_allclose(dual.T@S,I,atol=1e-13)
np.testing.assert_allclose(dual.T@S@c,c)
print("squared norms of the duals",np.diag(dual.T@S@dual))
```

```text
dual coefficients
 [[ 1.407344 -0.757148]
 [-0.757148  1.407344]]
dual against original
 [[ 1.  0.]
 [-0.  1.]]
squared norms of the duals [1.407344 1.407344]
```

An individual outer product $`|\chi_\mu\rangle\langle\chi^\mu|`$ extracts one expansion term. It is generally an oblique projection. A dual bra has no reason to equal the original ket's adjoint, so individual terms in this resolution do not automatically describe physical yes/no measurements.

## 5 · Orthogonal projection in coefficient space

Let columns of $B$ select a subspace in AO coordinates. Minimize $`\|Xc-XBa\|^2`$. Requiring the residual to be perpendicular to all columns of $XB$ gives $`B^\dagger S(c-Ba)=0`$. Back substitution gives a map on coefficients.

```math
Pc=B(B^\dagger S B)^{-1}B^\dagger S c,\qquad
P^2=P,\qquad P^\dagger S=SP.
```

Multiplying two copies cancels the central Gram matrix. The last identity follows by taking the adjoint and using the Hermiticity of $S$ and $`B^\dagger S B`$. In this representation $P$ can look asymmetric even for a physically self-adjoint projection. The AO **integral** matrix of the projector is $SP$. For a normalized state its probability is $`\langle\psi|\hat P|\psi\rangle=c^\dagger SPc=\|XPc\|^2`$.

```python
def metric_projector(B, S):
    """Coefficient map onto independent columns of B in positive metric S."""
    bra = B.conj().T @ S
    return B @ np.linalg.solve(bra @ B, bra)

Phe = metric_projector(I[:,[0]],S)
Ph = metric_projector(I[:,[1]],S)
print("He projector as a coefficient map\n",Phe)
print("He projector as integrals\n",S@Phe)
for k,P in enumerate([Phe,Ph]):
    np.testing.assert_allclose(P@P,P,atol=1e-13)
    np.testing.assert_allclose(P.T@S,S@P,atol=1e-13)
    np.testing.assert_allclose(np.vdot(P@c,S@(P@c)),abs(b[k])**2)
print("projector commutator norm",np.linalg.norm(Phe@Ph-Ph@Phe))
print("H alone",c@S@Ph@c," complement of He",c@S@(I-Phe)@c)
```

```text
He projector as a coefficient map
 [[1.        0.5379978]
 [0.        0.       ]]
He projector as integrals
 [[1.        0.5379978]
 [0.5379978 0.2894416]]
projector commutator norm 0.8639654116229214
H alone 0.4542728389969444  complement of He 0.029140806169984327
```

## 6 · Build an exclusive pair of alternatives

Choose two orthonormal directions by symmetric orthogonalization. Diagonalize $`S=U s U^\dagger`$ and form $`L=U s^{-1/2}U^\dagger`$. Now $`L^\dagger S L=I`$. The columns of $XL$ are orthonormal mixtures of the original functions. Their two projectors sum to the identity on our span. The resulting probabilities depend on this choice of orthonormal directions.

```python
e,U = np.linalg.eigh(S)
L = (U/np.sqrt(e))@U.T
np.testing.assert_allclose(L.T@S@L,I,atol=1e-13)
orthogonal_prob = abs(L.T@S@c)**2
print("orthogonalized probabilities",orthogonal_prob,"sum",orthogonal_prob.sum())
np.testing.assert_allclose(orthogonal_prob.sum(),1)
Psum = sum(metric_projector(L[:,[j]],S) for j in range(2))
np.testing.assert_allclose(Psum,I,atol=1e-13)
```

```text
orthogonalized probabilities [0.8064171 0.1935829] sum 0.9999999999999998
```

### Move beyond the minimal basis

Use a cc-pVDZ target orbital and ask how well the entire original STO-3G span represents it. The cross-basis overlap $`B_{\mu i}=\langle\chi_\mu|\eta_i\rangle`$ gives the two overlaps $b=Bd$ with the larger target $`|\varphi\rangle=Y_{\rm large}d`$. The squared norm retained is $`b^\dagger S^{-1}b`$. Compare with PySCF's orbital projection. Verify the argument order in the source.

```python
from pyscf.scf.addons import project_mo_nr2nr
big,big_mf = hydride("cc-pvdz")
d = big_mf.mo_coeff[:,0]
cross = gto.intor_cross("int1e_ovlp",mol,big)
overlaps = cross@d
fit = np.linalg.solve(S,overlaps)
reference = project_mo_nr2nr(big,d[:,None],mol)[:,0]
np.testing.assert_allclose(fit,reference,atol=1e-12)
retained = np.vdot(overlaps,fit).real
print("retained norm²",retained," outside minimal span",1-retained)
assert 0 < retained < 1
```

```text
retained norm² 0.9871144629236702  outside minimal span 0.012885537076329778
```

## 7 · Rotate the question and hold the state fixed

Draw the two initial AOs as unit vectors in orthonormal coordinates. Their angle comes from $`S_{12}`$. Rotate the first test direction by a chosen angle from He towards H. The second test can either stay on H or follow the exact perpendicular. The occupied orbital never moves. Each probability is a squared projection.

At zero rotation, select the fixed H test to reproduce section 3. Switch to its perpendicular alternative and watch the sum. Rotate the first test through the black arrow to obtain probability one.

```python
basis_xy = np.array([[1.,s],[0.,np.sqrt(1-s*s)]])
state = basis_xy@c
np.testing.assert_allclose(basis_xy.T@basis_xy,S,atol=1e-14)

def projection_view(angle,exclusive):
    t = np.deg2rad(angle)
    first = np.array([np.cos(t),np.sin(t)])
    second = np.array([-np.sin(t),np.cos(t)]) if exclusive else basis_xy[:,1]
    p = abs(np.array([first,second])@state)**2
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9.5,3.8),layout="constrained")
    circle = np.linspace(0,2*np.pi,241)
    ax.plot(np.cos(circle),np.sin(circle),color=".85")
    for direction,color,label in [(first,blue,"A"),(second,red,"B"),(state,".15","ψ")]:
        ax.annotate("",xy=direction,xytext=(0,0),arrowprops=dict(arrowstyle="->",lw=2,color=color))
        ax.text(*(1.12*direction),label,ha="center",va="center",color=color)
    ax.set(aspect="equal",xlim=(-1.3,1.3),ylim=(-1.3,1.3),title="Orthonormal coordinates")
    bx.bar(["A","B","Sum"],[*p,p.sum()],color=[blue,red,gold])
    bx.axhline(1,color=".5",ls="--")
    bx.set(ylim=(0,2.05),title=f"Sum of squared overlaps  {p.sum():.3f}",ylabel="Squared overlap")
    plt.show()

projection_view(0,False)
```

![Nonorthogonal measurement directions and projection probabilities for HeH⁺](figures/Q02-hilbert-spaces-and-brakets-1.png)

```python
display(widgets.interactive(projection_view,
    angle=widgets.IntSlider(min=-90,max=90,value=0,description="Angle (°)",continuous_update=False),
    exclusive=widgets.Checkbox(value=False,description="Use perpendicular B")))
```

## 8 · Worked challenge and source tour

**Scale a basis vector.** Multiplying the first AO by three changes the expansion coefficient by one third. For a one-column projector the numerator gains a factor nine and the Gram inverse gains one ninth. The physical projection stays fixed. A raw squared coefficient cannot pass that test.

```python
np.testing.assert_allclose(metric_projector(3*I[:,[0]],S),Phe)
# Check a complex superposition too. A plain transpose of its bra would fail.
w = L@np.array([1.,1j])/np.sqrt(2)
Pw = metric_projector(w[:,None],S)
np.testing.assert_allclose(Pw.conj().T@S,S@Pw,atol=1e-13)
np.testing.assert_allclose(Pw@w,w,atol=1e-13)
print("complex test probability",np.vdot(c,S@Pw@c).real)
```

```text
complex test probability 0.49999999999999983
```

Read [MIT 8.05 on Dirac notation](https://ocw.mit.edu/courses/8-05-quantum-physics-ii-fall-2013/resources/lecture-9-diracs-bra-and-ket-notation/) together with [Löwdin's nonorthogonality paper](https://doi.org/10.1063/1.1747632). In [PySCF's SCF add-ons](https://pyscf.org/_modules/pyscf/scf/addons.html#project_mo_nr2nr), find the cross integral and the solve with the destination overlap. M03 gives a geometric interpretation of the same residual.

Q03 uses this difference between integral matrices and coefficient maps to explain why multiplying two finite matrices can underestimate the spread of a physical measurement.

[← Q01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q03 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q03-operators-and-observables.md)
