# M04 · Matrices, operators and the dipole of water

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M04-matrices-and-operators.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M04-matrices-and-operators.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M04-matrices-and-operators.ipynb)

[← M03](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M05 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md)

**Rotate the molecule, rotate its occupied orbitals, or move the origin. Which operations can change the dipole vector?** Use water to separate the three operations. Along the way we will construct a density matrix by hand and measure a property with it.

M01 introduced water's coordinates, M02 conjugation, and M03 the AO overlap matrix. Here a matrix will represent a map, an operator integral, or an ensemble of occupied orbitals. We will distinguish them by the indices they carry. The calculation uses closed-shell restricted Hartree–Fock with cc-pVDZ.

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

## 1 · Read a matrix by columns

A linear map $A$ respects addition and multiplication by scalars. If the coordinate unit vectors are $`e_j`$, linearity forces $`Ax=\sum_j x_j A e_j`$. Column $j$ is the image of $`e_j`$. Row $i$ tells us how to assemble output component $i$.

```math
(Ax)_i=\sum_j A_{ij}x_j,\qquad
(AB)_{ik}=\sum_j A_{ij}B_{jk}.
```

For a counterclockwise active rotation about z, the unit x vector moves to $`(\cos t,\sin t,0)^T`$. The unit y vector stays perpendicular and moves to $`(-\sin t,\cos t,0)^T`$. Stack these images as columns.

```math
R_z(t)=\begin{pmatrix}
\cos t&-\sin t&0\\[0pt]
\sin t&\cos t&0\\[0pt]
0&0&1
\end{pmatrix}.
```

Its columns have unit length and zero pairwise dot products, so $R^T R=I$. Consequently $(Ra)^T(Rb)=a^Tb$. The inverse is the transpose. Storing a collection of vectors as **rows** requires multiplying on the right by $R^T$.

```python
def rz(degrees):
    t = np.deg2rad(degrees)
    c,s = np.cos(t), np.sin(t)
    return np.array([[c,-s,0],[s,c,0],[0,0,1]])

r = .9578
t = np.deg2rad(104.478/2)
xyz = r*np.array([[0.,0.,0.],[np.cos(t),np.sin(t),0.],[np.cos(t),-np.sin(t),0.]])
R = rz(37)
manual = [sum(R[i,j]*xyz[1,j] for j in range(3)) for i in range(3)]
print("H1 rotated",manual)
np.testing.assert_allclose(R.T@R,np.eye(3),atol=1e-14)
np.testing.assert_allclose(manual,(xyz@R.T)[1])
np.testing.assert_allclose((xyz@R.T)@(xyz@R.T).T, xyz@xyz.T,atol=1e-14)
```

```text
H1 rotated [np.float64(0.0127210830515605), np.float64(0.9577155183278567), np.float64(0.0)]
```

### Why multiplication order matters

Let $F$ reflect y. Reflecting a rotated vector and rotating a reflected vector produce different results. The commutator $[F,R]=FR-RF$ measures that difference. In quantum mechanics commutators compare the action of two operators on the same state.

```python
F = np.diag([1.,-1.,1.])
print("rotate then reflect",F@R@xyz[1])
print("reflect then rotate",R@F@xyz[1])
print("commutator\n",F@R-R@F)
np.testing.assert_allclose(F@R@F,rz(-37))
```

```text
rotate then reflect [ 0.0127211 -0.9577155  0.       ]
reflect then rotate [ 0.9241216 -0.2517539  0.       ]
commutator
 [[ 0.      -1.20363  0.     ]
 [-1.20363  0.       0.     ]
 [ 0.       0.       0.     ]]
```

## 2 · How an operator becomes an integral matrix

A position operator acts on a function by multiplication, for example $`(\hat x\psi)(\mathbf r)=x\psi(\mathbf r)`$. In an AO basis define $`X_{\mu\nu}=\int\chi_\mu^* x\chi_\nu\,d^3r`$. The integral of a real coordinate makes $X$ Hermitian, meaning $`X^\dagger=X`$. An expectation value is real because taking its complex conjugate returns the same scalar.

```math
\langle\psi_i|\hat x|\psi_j\rangle
=\sum_{\mu\nu} C_{\mu i}^* X_{\mu\nu} C_{\nu j}
=(C^\dagger X C)_{ij}.
```

There is a subtlety. $Xc$ contains **overlaps** with the transformed function. To obtain coefficients representing its projection, solve $Sy=Xc$ as in M03. A useful test is the identity operator. Its integral matrix is $S$, so its action on coefficients is the solution of $Sy=Sc$, namely $y=c$.

```python
def calculate(coords):
    m = gto.M(atom=list(zip(["O","H","H"],coords)),unit="Angstrom",
              basis="cc-pvdz",verbose=0)
    mf = scf.RHF(m).run(conv_tol=1e-12,conv_tol_grad=1e-9)
    assert mf.converged
    return m,mf

mol,mf = calculate(xyz)
C,n = mf.mo_coeff,mf.mo_occ
S = mol.intor("int1e_ovlp")
position = mol.intor("int1e_r",comp=3)  # component, AO bra, AO ket
X = position[0]
print("C, occupations, position tensor",C.shape,n.shape,position.shape)
print("occupations",n)
np.testing.assert_allclose(X,X.conj().T,atol=1e-12)
np.testing.assert_allclose(C.T@S@C,np.eye(C.shape[1]),atol=2e-12)
print("first five diagonal elements of C†XC (bohr)",np.diag(C.T@X@C)[:5])
```

```text
C, occupations, position tensor (24, 24) (24,) (3, 24, 24)
occupations [2. 2. 2. 2. 2. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0. 0.]
first five diagonal elements of C†XC (bohr) [ 0.000245   0.3228915  0.4231366 -0.0878738  0.0452521]
```

## 3 · From occupied columns to an observable

Let $`n_i`$ be the electron count in orbital $i$. The five occupied spatial orbitals of neutral water each carry two electrons. Collect the counts in the diagonal matrix $N$. Each outer product contributes a matrix with two AO indices.

```math
D_{\mu\nu}=\sum_i n_i C_{\mu i} C_{\nu i}^*,
\qquad D=CNC^\dagger.
```

Sum the expectation values and reorder the finite sums. The trace is the sum of diagonal entries. Notice the reversed pair $`\nu\mu`$ in the final contraction.

```math
\sum_i n_i (C^\dagger X C)_{ii}
=\sum_{\mu\nu}D_{\nu\mu} X_{\mu\nu}
=\mathrm{Tr}(DX).
```

As a first check, replacing $X$ by $S$ counts the electrons. Multiplying out $DSD$ inserts $`C^\dagger S C=I`$ in the middle. Here $N^2=2N$, giving $DSD=2D$. The factor two belongs to this occupation convention.

```python
D = np.zeros_like(S)
for i in range(C.shape[1]):
    D += n[i]*np.outer(C[:,i],C[:,i].conj())
print("Tr D, Tr DS",np.trace(D),np.trace(D@S))
np.testing.assert_allclose(D,mf.make_rdm1(),atol=1e-12)
np.testing.assert_allclose(D@S@D,2*D,atol=1e-11)
np.testing.assert_allclose(np.trace(D@S),10)
np.testing.assert_allclose(np.trace(D@X),sum(n*np.diag(C.T@X@C)))
```

```text
Tr D, Tr DS 6.524225511618878 10.00000000000001
```

## 4 · Measure the dipole of water

Each nucleus contributes its positive charge times its position. The electron charge in atomic units is $-1$. The sign changes the entire electronic term. Coordinates and AO position integrals below are in bohr. The resulting vector is in elementary-charge bohr. The two hydrogen y components cancel by symmetry. The x axis bisects the H–O–H angle.

```math
\boldsymbol\mu=\sum_A Z_A\mathbf R_A-
\left(\mathrm{Tr}(DX),\mathrm{Tr}(DY),\mathrm{Tr}(DZ)\right).
```

```python
def dipole_parts(m,density):
    integrals = m.intor("int1e_r",comp=3)
    nuclear = m.atom_charges() @ m.atom_coords()
    electronic = -np.einsum("ij,kji->k",density,integrals)
    return nuclear,electronic

nuc,el = dipole_parts(mol,D)
mu = nuc+el
print("nuclear",nuc,"electronic",el,"total",mu)
print("magnitude (Debye)",np.linalg.norm(mf.dip_moment(unit="Debye",verbose=0)))
np.testing.assert_allclose(mu,mf.dip_moment(unit="AU",verbose=0),atol=1e-10)
np.testing.assert_allclose(mu[1:],0,atol=1e-7)
```

```text
nuclear [2.2167512 0.        0.       ] electronic [-1.4073029  0.         0.       ] total [0.8094483 0.        0.       ]
magnitude (Debye) 2.0574122472209146
```

### Move the origin

If the new origin is at $d$ in the old frame, each coordinate becomes $`r_k-d_k`$. The integral matrix becomes $`X_k-d_k S`$. Replacing $S$ by an ordinary identity here would give the wrong electron count. The full dipole changes by $`-(\sum Z_A-N_e)d`$. Neutral water is invariant. An ion requires a reported origin.

```python
shift = np.array([1.,2.,-.4])  # bohr
new_integrals = position - shift[:,None,None]*S
new_mu = mol.atom_charges()@(mol.atom_coords()-shift)-np.einsum("ij,kji->k",D,new_integrals)
np.testing.assert_allclose(new_mu,mu,atol=1e-11)
other,rotated_mf = calculate(xyz@R.T)
observed = sum(dipole_parts(other,rotated_mf.make_rdm1()))
print("rotated prediction",R@mu," fresh SCF",observed)
np.testing.assert_allclose(observed,R@mu,atol=2e-7)
np.testing.assert_allclose(rotated_mf.e_tot,mf.e_tot,atol=1e-9,rtol=0)
```

```text
rotated prediction [0.6464541 0.4871381 0.       ]  fresh SCF [0.6464541 0.4871381 0.       ]
```

## 5 · Rotate in orbital space instead

Now leave every nucleus fixed. Mix two columns with a unitary matrix $U$ satisfying $`U^\dagger U=I`$. The orbital list becomes $CU$, still orthonormal in the AO metric. Keep the occupation numbers in their original slots.

```math
D'=(CU)N(CU)^\dagger=C(UNU^\dagger)C^\dagger.
```

When both occupations are equal, their block of $N$ is a multiple of the identity. Its rotation cancels. If one orbital is empty and one is full, a rotation generally changes the density. Electron count alone cannot distinguish those cases. The mixed orbitals can cease to be individual Fock eigenvectors even when their density is unchanged.

```python
def rotate_density(coeff, occupations, rotation):
    """Rotate orbital columns with fixed occupations and form an AO density."""
    rotated = coeff @ rotation
    return (rotated * np.asarray(occupations)) @ rotated.conj().T

def turn(i,j,angle):
    U = np.eye(len(n))
    U[np.ix_([i,j],[i,j])] = rz(angle)[:2,:2]
    return U

for j in [3,5]:
    U = turn(1,j,35)
    test = rotate_density(C,n,U)
    print("pair",1,j,"occupations",n[[1,j]],"ΔD norm",np.linalg.norm(test-D),
          "electron count",np.trace(test@S))
    np.testing.assert_allclose(np.trace(test@S),10)
    if n[1] == n[j]:
        np.testing.assert_allclose(test,D,atol=1e-12)
    else:
        assert np.linalg.norm(test-D) > .1
```

```text
pair 1 3 occupations [2. 2.] ΔD norm 4.858769739000788e-16 electron count 10.00000000000001
pair 1 5 occupations [2. 0.] ΔD norm 2.626623793701546 electron count 10.00000000000001
```

## 6 · Two independent controls

The left control turns the nuclear frame and its dipole together. The right control mixes orbitals 1 and 3 using zero-based indexing in the original frame. Each curve is the electronic x contribution $`-2\langle i|\hat x|i\rangle`$ for one mixed orbital. Their sum is horizontal. The nuclear term and the other three occupied orbitals have been left out of that panel. Individual curves can be reflected by arbitrary signs of the original orbitals.

```python
def contributions(angle):
    W = C @ turn(1,3,angle)
    return -2*np.diag(W.T@X@W)[[1,3]]

angles = np.arange(181)
parts = np.array([contributions(x) for x in angles])
np.testing.assert_allclose(parts.sum(axis=1),parts[0].sum(),atol=1e-12)

def two_rotations(space, orbitals):
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    points = xyz@rz(space).T
    vec = rz(space)@mu
    ax.plot(*points[[1,0,2],:2].T,"o-",color=blue,lw=3)
    ax.scatter(0,0,color=red,s=80,zorder=3)
    ax.annotate("",xy=vec[:2],xytext=(0,0),arrowprops=dict(arrowstyle="->",lw=3,color=gold))
    ax.set(xlim=(-1.2,1.2),ylim=(-1.2,1.2),aspect="equal",xlabel="x / Å",ylabel="y / Å",
           title=f"Water · μ direction at {space}°")
    for i,color in enumerate([blue,red]):
        bx.plot(angles,parts[:,i],color=color,label=["MO 1","MO 3"][i])
        bx.scatter(orbitals,contributions(orbitals)[i],color=color,zorder=4)
    bx.plot(angles,parts.sum(axis=1),"--",color=gold,label="Sum")
    bx.set(xlabel="Mixing angle / degrees",ylabel="Contribution / e bohr",
           title="Two occupied orbitals")
    bx.legend(frameon=False,fontsize=8,loc="upper right",bbox_to_anchor=(1.27,1))
    plt.show()

two_rotations(37,35)
```

![Rotating water in space and redistributing its orbital dipoles](figures/M04-matrices-and-operators-1.png)

```python
display(widgets.interactive(two_rotations,
    space=widgets.IntSlider(min=0,max=360,value=37,description="Space (°)",continuous_update=False),
    orbitals=widgets.IntSlider(min=0,max=180,value=35,description="Mix (°)",continuous_update=False)))
```

The gold arrow encodes direction only. Its graphical length uses a fixed arbitrary scale. In contrast the printed dipole magnitude is a physical prediction for the stated geometry, basis and method.

## 7 · Worked diagnostic

**Is every column rotation harmless if we transform occupations too?** Represent the same one-body density in new orbital coordinates with $`N'=U^\dagger N U`$. Substitution gives $`CU N' U^\dagger C^\dagger=CNC^\dagger`$. In general $N'$ has off-diagonal elements. Keeping only its diagonal would discard information.

```python
U = turn(1,5,35)
W = C@U
Nprime = U.T@np.diag(n)@U
print("transformed occupation block\n",Nprime[np.ix_([1,5],[1,5])])
np.testing.assert_allclose(W@Nprime@W.T,D,atol=1e-12)
print("error if off-diagonals discarded",np.linalg.norm((W*np.diag(Nprime))@W.T-D))
```

```text
transformed occupation block
 [[ 1.3420201 -0.9396926]
 [-0.9396926  0.6579799]]
error if off-diagonals discarded 2.4762776330952336
```

**Source exercise.** In [PySCF's Hartree–Fock module](https://pyscf.org/_modules/pyscf/scf/hf.html) compare `make_rdm1` and `dip_moment` with sections 3–4. Find the filter on occupied orbitals and the contraction of the three position matrices. Consult [Szabo and Ostlund](https://store.doverpublications.com/products/9780486691862) for one-electron operators and [Helgaker, Jørgensen and Olsen](https://onlinelibrary.wiley.com/doi/book/10.1002/9781119019572) for orbital transformations. Water's input lengths and angle follow [NIST CCCBDB](https://cccbdb.nist.gov/exp2x.asp?casno=7732185).

M05 asks which special columns retain their direction under the action of a Hamiltonian, and what remains meaningful when their energies coincide.

[← M03](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M05 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md)
