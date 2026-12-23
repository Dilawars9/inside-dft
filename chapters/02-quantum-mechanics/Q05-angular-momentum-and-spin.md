# Q05 · Angular momentum, spin and the open shells of O₂

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q05-angular-momentum-and-spin.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q05-angular-momentum-and-spin.ipynb)

[← Q04](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)

**How can a real p orbital have zero average angular momentum about z while every measurement gives a nonzero result?** Derive the ladder matrices, connect them to real atomic functions, then examine what survives in a linear molecule. Finish by coupling two spin-½ particles and checking a triplet oxygen calculation.

Bring Q03's distinction between a mean and an eigenvalue and M10's index conventions. We use $`\hbar=1`$. Restore one factor of $`\hbar`$ for a component and two for its square. The angular algebra is exact. The oxygen orbitals come from an approximate nonrelativistic calculation. We do not include spin–orbit coupling.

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

## 1 · Derive a commutator from the operator action

The commutator is $[A,B]=AB-BA$. Apply $x$ and $`p_x=-i\partial_x`$ in both orders to a differentiable test function. The product rule leaves $`[x,p_x]f=if`$. A derivative in y commutes with multiplication by x. Collect these results as $`[r_i,p_j]=i\delta_{ij}`$.

Define $`\mathbf L=\mathbf r\times\mathbf p`$. Then $`L_x=yp_z-zp_y`$ and $`L_y=zp_x-xp_z`$. Expand their commutator. Two terms vanish because the factors commute. In the first surviving term $`p_z z=z p_z-i`$. In the other $`z p_z=p_z z+i`$.

```math
[L_x,L_y]=[yp_z,zp_x]+[zp_y,xp_z]
=-iyp_x+ixp_y=iL_z.
```

Cyclic permutations give the other two. With $[AB,C]=A[B,C]+[A,C]B$, the contributions to $`[L_x^2+L_y^2,L_z]`$ cancel. Therefore $`[L^2,L_z]=0`$. We can choose joint eigenstates of the squared magnitude and one component even though the three components do not commute with one another.

## 2 · Find the matrix elements without memorizing a table

Use $`\mathbf J`$ for any angular momentum with this algebra. Set $`J_\pm=J_x\pm iJ_y`$. The commutator $`[J_z,J_\pm]=\pm J_\pm`$ shows that applying a ladder operator changes $m$ by one. Since $`J_- = J_+^\dagger`$,

```math
\|J_+|jm\rangle\|^2
=\langle jm|J_-J_+|jm\rangle
=\langle J^2\rangle-m^2-m.
```

Call the largest allowed projection $j$. At the top this norm vanishes, fixing the squared angular momentum to $j(j+1)$. The lowering norm vanishes at $m=-j$. The number of steps from $-j$ to $j$ is the integer $2j$. Orbital functions on the sphere have integer $`\ell`$. Spin may also be half-integer.

Choose phases so the raising element is nonnegative. In descending order of $m$, a raise moves one row upwards from the source column.

```math
J_+|jm\rangle=\sqrt{(j-m)(j+m+1)}\,|j,m+1\rangle,\quad
J_x=\frac{J_++J_-}{2},\quad J_y=\frac{J_+-J_-}{2i}.
```

```python
def angular_momentum(j):
    """Return Jx, Jy, Jz in descending m order with hbar=1."""
    if j < 0 or not float(2*j).is_integer():
        raise ValueError("j must be a nonnegative integer or half-integer")
    m = j-np.arange(int(2*j)+1)
    raising = np.zeros((len(m),len(m)),complex)
    for col in range(1,len(m)):
        raising[col-1,col] = np.sqrt((j-m[col])*(j+m[col]+1))
    lowering = raising.conj().T
    return (raising+lowering)/2, (raising-lowering)/(2j), np.diag(m)

def comm(A,B):
    return A@B-B@A

def square(operators):
    return sum(A@A for A in operators)

for j in [0,.5,1,1.5,2]:
    ops = angular_momentum(j)
    for k in range(3):
        x,y,z = ops[k],ops[(k+1)%3],ops[(k+2)%3]
        np.testing.assert_allclose(x,x.conj().T)
        np.testing.assert_allclose(comm(x,y),1j*z,atol=2e-14)
    np.testing.assert_allclose(square(ops),j*(j+1)*np.eye(len(z)),atol=2e-14)
    print("j",j," m values",ops[2].diagonal()," J²",j*(j+1))
L = np.array(angular_momentum(1))
print("Lx in the m basis\n",L[0].real)
```

```text
j 0  m values [0]  J² 0
j 0.5  m values [ 0.5 -0.5]  J² 0.75
j 1  m values [ 1  0 -1]  J² 2
j 1.5  m values [ 1.5  0.5 -0.5 -1.5]  J² 3.75
j 2  m values [ 2  1  0 -1 -2]  J² 6
Lx in the m basis
 [[0.        0.7071068 0.       ]
 [0.7071068 0.        0.7071068]
 [0.        0.7071068 0.       ]]
```

In Python `2j` is the imaginary number $2i$. It is independent of the function argument named `j`. The conjugate transpose of the raising matrix fixes the lowering convention. The tests check all three commutators, so an accidental sign reversal of $`J_y`$ is visible.

## 3 · Move between real 2p functions and spherical states

For hydrogen the three 2p orbitals share a radial factor. Write $`p_x=x f(r)`$ and $`p_y=y f(r)`$ with matching normalization. The radial derivatives cancel in $`L_z=-i(x\partial_y-y\partial_x)`$. Acting on the two angular functions gives $`L_z p_x=i p_y`$ and $`L_z p_y=-i p_x`$. Also $`L_z p_z=0`$.

With the conventional spherical-harmonic phases the normalized columns in the order $m=+1,0,-1$ are

```math
|1,+1\rangle=-\frac{p_x+i p_y}{\sqrt2},\qquad
|1,0\rangle=p_z,\qquad
|1,-1\rangle=\frac{p_x-i p_y}{\sqrt2}.
```

Evaluate angular integrals for a real hydrogen p shell in cc-pVDZ. The label 2p here identifies a Gaussian basis shell. Its radial part differs from the exact hydrogenic 2p radial function. The following angular test works for any normalized common radial factor.

PySCF's `int1e_cg_irxp` returns the real integrals of $`i(\mathbf r-\mathbf O)\times\mathbf p`$ about the chosen origin. Multiply by $-i$ to obtain physical angular momentum matrices. Test all three against the ladder construction.

```python
atom = gto.M(atom="H 0 0 0",basis="cc-pvdz",spin=1,verbose=0)
labels = atom.ao_labels(fmt=False)
p = [labels.index((0,"H","2p",axis)) for axis in "xyz"]
with atom.with_common_orig((0.,0.,0.)):
    raw = atom.intor("int1e_cg_irxp",comp=3)
cart = -1j*raw[:,p,:][:,:,p]
W = np.array([[-1.,0.,1.],[-1j,0.,-1j],[0.,np.sqrt(2),0.]])/np.sqrt(2)
np.testing.assert_allclose(W.conj().T@W,np.eye(3),atol=1e-14)
print("Lz in real orbital coordinates\n",cart[2])
print("max mismatch after changing basis",abs(W.conj().T@cart@W-L).max())
np.testing.assert_allclose(W.conj().T@cart@W,L,atol=1e-12)
```

```text
Lz in real orbital coordinates
 [[0.+0.j 0.-1.j 0.-0.j]
 [0.+1.j 0.-0.j 0.-0.j]
 [0.+0.j 0.-0.j 0.-0.j]]
max mismatch after changing basis 2.220446049250313e-16
```

**Measure $`L_z`$ in $`p_x`$.** Project the Cartesian vector onto the spherical columns. Only $`m=\pm1`$ occur, with equal probability. The mean vanishes, but the mean square is one. A $`p_z`$ orbital also has zero mean. Its mean square vanishes. A single expectation value cannot distinguish these preparations.

```python
for name,vector in zip(["px","py","pz"],np.eye(3)):
    weights = abs(W.conj().T@vector)**2
    print(name,"P(+1,0,-1)",weights,"mean",weights@[1,0,-1],"second",weights@[1,0,1])
```

```text
px P(+1,0,-1) [0.5 0.  0.5] mean 0.0 second 0.9999999999999998
py P(+1,0,-1) [0.5 0.  0.5] mean 0.0 second 0.9999999999999998
pz P(+1,0,-1) [0. 1. 0.] mean 0.0 second 0.0
```

## 4 · Spin-½ and a physical rotation

The spin generators are obtained at $j=1/2$. Their matrices equal one half the Pauli matrices. Spin is intrinsic. It does not come from applying a spatial derivative to an orbital. A rotation about y by $`\theta`$ is $`U_y=e^{-i\theta S_y}`$. Since $`S_y^2=I/4`$, even powers sum to a cosine and odd powers sum to a sine.

```math
U_y=\cos(\theta/2)I-2i\sin(\theta/2)S_y,\qquad
U_y|\alpha\rangle=\cos(\theta/2)|\alpha\rangle+\sin(\theta/2)|\beta\rangle.
```

A full $`2\pi`$ turn reverses the sign of the spinor. Its isolated probabilities are unchanged. The original spinor returns after $`4\pi`$. A sign becomes observable if compared coherently with a branch that did not undergo the rotation.

```python
from scipy.linalg import expm
spin = angular_momentum(.5)
alpha,beta = np.eye(2)
def rotate_y(angle):
    return np.cos(angle/2)*np.eye(2)-2j*np.sin(angle/2)*spin[1]

for angle in [0,np.pi/2,np.pi,2*np.pi,4*np.pi]:
    U = rotate_y(angle)
    np.testing.assert_allclose(U,expm(-1j*angle*spin[1]),atol=2e-14)
    print("turns",angle/(2*np.pi),"spinor",(U@alpha).real," probabilities",abs(U@alpha)**2)
```

```text
turns 0.0 spinor [1. 0.]  probabilities [1. 0.]
turns 0.25 spinor [0.7071068 0.7071068]  probabilities [0.5 0.5]
turns 0.5 spinor [0. 1.]  probabilities [0. 1.]
turns 1.0 spinor [-1.  0.]  probabilities [1. 0.]
turns 2.0 spinor [ 1. -0.]  probabilities [1. 0.]
```

## 5 · Add two spins in a product basis

Use the ordered spin products $`\alpha\alpha,\alpha\beta,\beta\alpha,\beta\beta`$. Acting on the first slot leaves the second untouched. The matrix element is $`(S_k)_{ac}\delta_{bd}`$, implemented by a Kronecker product. Add the action on the second slot to obtain total spin.

```math
S_k^{\rm tot}=S_k\otimes I+I\otimes S_k,\qquad
(\mathbf S^{\rm tot})^2=\tfrac32 I+2\,\mathbf S_1\cdot\mathbf S_2.
```

In the middle two basis states the diagonal $`2 S_{1z}S_{2z}`$ contributes $-1/2$. The ladder products flip the two opposite spins. The resulting block of total spin squared has ones in all four positions. Its symmetric eigenvector has eigenvalue 2, while the antisymmetric one has eigenvalue zero. Both have $`M_S=0`$.

```python
eye = np.eye(2)
total = [np.kron(s,eye)+np.kron(eye,s) for s in spin]
S2 = square(total)
trip = S2/2
sing = np.eye(4)-trip
print("total spin squared\n",S2.real)
print("eigenvalues",np.linalg.eigvalsh(S2))
for P in [trip,sing]:
    np.testing.assert_allclose(P@P,P,atol=1e-14)
np.testing.assert_allclose(trip@sing,np.zeros((4,4)),atol=1e-14)
ab,ba = np.kron(alpha,beta),np.kron(beta,alpha)
for state in [ab,(ab+ba)/np.sqrt(2),(ab-ba)/np.sqrt(2)]:
    print("Mz, singlet, triplet",*[round(np.vdot(state,A@state).real,6)
                                  for A in [total[2],sing,trip]])
```

```text
total spin squared
 [[2. 0. 0. 0.]
 [0. 1. 1. 0.]
 [0. 1. 1. 0.]
 [0. 0. 0. 2.]]
eigenvalues [0. 2. 2. 2.]
Mz, singlet, triplet 0.0 0.5 0.5
Mz, singlet, triplet 0.0 0.0 1.0
Mz, singlet, triplet 0.0 1.0 0.0
```

The operator $S^2/2$ is a projector only because the two-spin space here contains exactly the eigenvalues 0 and 2. A larger space may include other spin sectors. These products describe spin factors. For actual electrons a triplet spin function must accompany an antisymmetric spatial factor to give an antisymmetric total state. P02 and chapter 10 build that determinant description.

## 6 · Test the open-shell picture in molecular oxygen

Use the [NIST O₂ ground-state entry](https://webbook.nist.gov/cgi/cbook.cgi?ID=C7782447&Mask=1000) and a bond length of 1.20752 Å. Align the axis along z. For a high-spin triplet choose $`M_S=1`$ so `spin=2` in PySCF, the difference $`N_\alpha-N_\beta`$. This label selects an electron count sector. It does not by itself prove a general wavefunction is spin pure.

A restricted open-shell Hartree–Fock (ROHF) calculation supplies two singly occupied π orbitals. Resolve their angular projections by compressing $`L_z`$ to that pair. The molecule has cylindrical symmetry around the bond. Only the axial projection is being assigned. The molecular potential does not have the spherical symmetry required to assign an atomic $`\ell`$ to each MO.

```python
R = 1.20752
oxygen = gto.M(atom=[("O",(0,0,-R/2)),("O",(0,0,R/2))],
               unit="Angstrom",basis="cc-pvdz",spin=2,verbose=0)
mf = scf.ROHF(oxygen).run(conv_tol=1e-11)
assert mf.converged
B = mf.mo_coeff[:,mf.mo_occ==1]
assert B.shape[1]==2
G = oxygen.intor("int1e_ovlp")
with oxygen.with_common_orig((0.,0.,0.)):
    Lz = -1j*oxygen.intor("int1e_cg_irxp",comp=3)[2]
block = B.conj().T@Lz@B
lam,Y = np.linalg.eigh(block)
circular = B@Y
print("alpha, beta electrons",oxygen.nelec,"ROHF energy / Eh",mf.e_tot)
print("open-shell block\n",block)
print("axial projections",lam," spin squared and multiplicity",mf.spin_square())
np.testing.assert_allclose(lam,[-1.,1.],atol=1e-6)
np.testing.assert_allclose(circular.conj().T@G@circular,np.eye(2),atol=1e-10)
np.testing.assert_allclose(B@B.T,circular@circular.conj().T,atol=1e-10)
np.testing.assert_allclose(mf.spin_square(),[2.,3.],atol=1e-8)
```

```text
alpha, beta electrons (9, 7) ROHF energy / Eh -149.60808056565594
open-shell block
 [[0.-0.j 0.-1.j]
 [0.+1.j 0.+0.j]]
axial projections [-1.  1.]  spin squared and multiplicity (2.0, 3.0)
```

A diagonalization inside a subspace always returns numbers. Check that applying $`L_z`$ to the pair actually stays in the pair, within the finite AO space. By Q02 the coefficient action is $`G^{-1}L_z`$. A leakage test compares that action to $`B(B^\dagger L_z B)`$.

```python
outside = np.linalg.solve(G,Lz@B)-B@block
leakage = np.sqrt(np.trace(outside.conj().T@G@outside).real)
print("finite AO leakage",leakage)
assert leakage < 1e-5
```

```text
finite AO leakage 3.879382837517284e-14
```

The two axial projections cancel when both spatial directions carry one alpha electron. Their contribution is consistent with zero total orbital projection in the triplet Σ state. The sign of a real off-diagonal representation can change when an MO phase flips. The two eigenvalues and the sum of the occupied densities are invariant. This check alone does not determine inversion parity or the reflection sign of the full term symbol.

## 7 · Compare three preparations interactively

The panels describe independent experiments. In the first one vary the relative phase in $`(p_x+e^{i\phi}p_y)/\sqrt2`$. In the second rotate a single up spin. In the third vary the phase in $`(\alpha\beta+e^{i\gamma}\beta\alpha)/\sqrt2`$. Every state in the last panel has zero total z projection. Its probability of a triplet is $`(1+\cos\gamma)/2`$.

```python
def spin_view(orbital,rotation,relative):
    phi,t,gamma = np.deg2rad([orbital,rotation,relative])
    p = np.array([1,np.exp(1j*phi),0])/np.sqrt(2)
    w = rotate_y(t)@alpha
    pair = (ab+np.exp(1j*gamma)*ba)/np.sqrt(2)
    pt = np.vdot(pair,trip@pair).real
    np.testing.assert_allclose(pt,(1+np.cos(gamma))/2,atol=1e-13)
    fig,axes = plt.subplots(1,3,figsize=(10.5,3.4),layout="constrained")
    panels = [(["+1","0","−1"],abs(W.conj().T@p)**2,"Orbital Lz"),
              (["Up","Down"],abs(w)**2,"One spin along z"),
              (["Singlet","Triplet"],[1-pt,pt],"Coupled spins")]
    for ax,(names,values,title) in zip(axes,panels):
        bars = ax.bar(names,values,color=[blue,red,gold][:len(names)])
        ax.bar_label(bars,fmt="%.2f",padding=3)
        ax.set(title=title,ylim=(0,1.16))
    axes[0].set_ylabel("Probability")
    plt.show()

spin_view(60,120,45)
```

![Angular momentum probabilities, rotating spin and the singlet and triplet sectors](figures/Q05-angular-momentum-and-spin-1.png)

```python
def control(name,end,start):
    return widgets.IntSlider(description=name,min=0,max=end,step=5,value=start,continuous_update=False)

display(widgets.interactive(spin_view,orbital=control("Orbital (°)",360,60),
                            rotation=control("Spin (°)",720,120),relative=control("Pair (°)",360,45)))
```

## 8 · Worked predictions and reading

**Set the first phase to 90°.** The state differs from the $m=+1$ ket only by a global minus sign. The probability of +1 becomes one. Reverse the phase to 270° and the orbital projection reverses. For these two preparations the real-space density is identical because the orbitals are complex conjugates.

**Compare 0° and 180° in the third panel.** The first state is entirely triplet and the second entirely singlet. Separate measurements of the two z components return opposite spins in both cases. The relative phase carries information lost by a list of z probabilities.

For the algebra consult [MIT 8.05 lecture notes](https://ocw.mit.edu/courses/8-05-quantum-physics-ii-fall-2013/pages/lecture-notes/) and [its angular momentum discussion](https://ocw.mit.edu/courses/8-05-quantum-physics-ii-fall-2013/e765f050b2fd50a9d87d2ae801e9c52f_MIT8_05F13_Chap_09.pdf). Inspect [PySCF's integral definitions](https://pyscf.org/_modules/pyscf/gto/moleintor.html) and the [ROHF implementation](https://pyscf.org/_modules/pyscf/scf/rohf.html) for the angular convention and occupation logic. Continue to [spin algebra in chapter 10](https://github.com/Dilawars9/inside-dft/blob/main/chapters/10-spin-algebra.md) for a determinant-space treatment.

[← Q04](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [P01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P01-molecular-linear-algebra.md)
