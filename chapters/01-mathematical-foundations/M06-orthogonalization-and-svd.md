# M06 · Gram–Schmidt, QR and SVD in the water basis

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M06-orthogonalization-and-svd.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M06-orthogonalization-and-svd.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M06-orthogonalization-and-svd.ipynb)

[← M05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M07 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md)

**Can a factorization reconstruct the input to fifteen digits and still give bad orbitals?** Start from seven atomic orbitals on water. Bring two basis functions progressively closer together and test three ways of finding perpendicular directions. Finish with an electron count that looks right even after a damaging truncation.

Use the projection from M03 and the eigenvectors from M05. You will write modified Gram–Schmidt, repeat the projection to recover precision, and implement a one-sided Jacobi singular value decomposition (SVD). NumPy's routines serve as independent comparisons.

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

## 1 · Translate an integral into an ordinary dot product

The water geometry uses the [NIST equilibrium parameters](https://cccbdb.nist.gov/exp2x.asp?casno=7732185) from M01. Take the minimal STO-3G basis to keep every column visible. In the function list $`\chi`$, the physical inner product of two orbitals with coefficient columns $c,d$ is $`c^\dagger S d`$. The AO overlap is a Gram matrix. Its unit diagonal says each function is normalized. Off-diagonal entries measure shared directions.

Factor the overlap of this original independent basis using its eigenvectors. If $`S=U\,\mathrm{diag}(s)U^\dagger`$, define $`L=\mathrm{diag}(\sqrt{s})U^\dagger`$. Then

```math
L^\dagger L=S,\qquad (Lc)^\dagger(Ld)=c^\dagger S d.
```

We can now represent each AO by a column of $L$ in an ordinary Euclidean space. These rows are abstract coordinates, not points on a spatial grid. A later linear combination $T$ gives columns $A=LT$ and overlap $`A^\dagger A=T^\dagger S T`$. We factor the well-conditioned original overlap once, **before** introducing a near dependency.

```python
t = np.deg2rad(104.478/2)
x,y = .9578*np.array([np.cos(t),np.sin(t)])
mol = gto.M(atom=[("O",(0,0,0)),("H",(x,y,0)),("H",(x,-y,0))],
            basis="sto-3g",unit="Angstrom",verbose=0)
S = mol.intor("int1e_ovlp")
s,U = np.linalg.eigh(S)
assert s[0] > 0
L = np.sqrt(s)[:,None]*U.T
m = len(S)
print(mol.ao_labels())
print("overlap eigenvalues",s)
print("two H functions\n",S[-2:,-2:])
np.testing.assert_allclose(L.T@L,S,atol=2e-15)
```

```text
['0 O 1s    ', '0 O 2s    ', '0 O 2px   ', '0 O 2py   ', '0 O 2pz   ', '1 H 1s    ', '2 H 1s    ']
overlap eigenvalues [0.3426026 0.416941  0.8857249 1.        1.0929881 1.33153   1.9302134]
two H functions
 [[1.       0.251529]
 [0.251529 1.      ]]
```

## 2 · Build a triangular factor one column at a time

For the first column set $`r_{11}=\|a_1\|`$ and $`q_1=a_1/r_{11}`$. For the second, remove the component along $`q_1`$. The remainder is perpendicular because $`q_1^\dagger q_1=1`$.

```math
r_{12}=q_1^\dagger a_2,\qquad v_2=a_2-q_1r_{12},\qquad
r_{22}=\|v_2\|,\qquad q_2=v_2/r_{22}.
```

At step $j$, keep subtracting projections onto columns already accepted. A future column never enters this calculation. This is why $R$ is upper triangular.

```math
a_j=\sum_{i=1}^{j-1}q_i r_{ij}+q_jr_{jj},\qquad A=QR,\quad Q^\dagger Q=I.
```

Classical Gram–Schmidt measures each overlap against the original column. Modified Gram–Schmidt measures it against the evolving residual. In exact arithmetic the previously removed terms are orthogonal to the next direction. In floating point the differences matter. A second pass subtracts leakage from the first. **Add** those corrections to $R$, or the reconstructed column will be wrong.

```python
def gram_schmidt(A, passes=1, tol=1e-13):
    """Thin modified Gram–Schmidt QR with an optional second pass."""
    A = np.asarray(A)
    m,n = A.shape
    if m < n or passes not in (1,2) or tol < 0:
        raise ValueError("Need a tall matrix, one or two passes and nonnegative tolerance")
    Q = np.zeros_like(A,dtype=np.result_type(A,float))
    R = np.zeros((n,n),dtype=Q.dtype)
    scale = np.linalg.norm(A,axis=0).max()
    for j in range(n):
        v = A[:,j].astype(Q.dtype,copy=True)
        for sweep in range(passes):
            for i in range(j):
                correction = np.vdot(Q[:,i],v)
                R[i,j] += correction
                v -= correction*Q[:,i]
        length = np.linalg.norm(v)
        if length <= tol*scale:
            raise ValueError(f"Dependent column {j} at this threshold")
        R[j,j] = length
        Q[:,j] = v/length
    return Q,R

Q,R = gram_schmidt(L)
print("last two triangular columns\n",R[:,-2:])
np.testing.assert_allclose(Q@R,L,atol=1e-14)
np.testing.assert_allclose(Q.T@Q,np.eye(m),atol=1e-14)
# Return to AO coefficients. Solve L X = Q for the new basis columns.
X = np.linalg.solve(L,Q)
np.testing.assert_allclose(X.T@S@X,np.eye(m),atol=1e-14)
print("first H residual length",R[-2,-2]," second",R[-1,-1])
```

```text
last two triangular columns
 [[ 0.0539008  0.0539008]
 [ 0.4751575  0.4751575]
 [ 0.24081    0.24081  ]
 [ 0.3108871 -0.3108871]
 [ 0.         0.       ]
 [ 0.7852896  0.0783283]
 [ 0.         0.7813735]]
first H residual length 0.7852896278330032  second 0.7813734597653577
```

A diagonal entry is the length left **after** all earlier functions are removed. The first H residual already has oxygen contributions subtracted. A small diagonal entry depends on order. It should prompt a closer look at the whole space.

## 3 · A controlled failure on water

Leave the molecular geometry and all integrals unchanged. Replace the final H function by the preceding H function plus a small multiple $`\delta`$ of the last one. This is a deliberately poor coordinate system for the same span whenever $`\delta\ne0`$. At zero the functions coincide.

```math
A(\delta)=[\,l_1,\ldots,l_{m-1},l_{m-1}+\delta l_m\,].
```

The final residual has length proportional to $`|\delta|`$. Subtracting nearly equal columns leaves absolute roundoff of order machine precision times the original length. Normalization then amplifies that contamination. Compare the relative reconstruction error with the orthogonality error, using the Frobenius norm $`\|M\|_F^2=\sum_{ij}|M_{ij}|^2`$.

```python
def crowded(delta):
    A = L.copy()
    A[:,-1] = L[:,-2]+delta*L[:,-1]
    return A

def errors(A,qr):
    q,r = qr
    return np.linalg.norm(A-q@r)/np.linalg.norm(A), np.linalg.norm(q.T@q-np.eye(m))

print("delta    relative reconstruction    orthogonality    second pass    NumPy QR")
for d in (1.,1e-4,1e-8,1e-11):
    A = crowded(d)
    recon,orth = errors(A,gram_schmidt(A))
    two = errors(A,gram_schmidt(A,2))[1]
    library = errors(A,np.linalg.qr(A))[1]
    print(f"{d:6.0e}   {recon:15.3e}   {orth:15.3e}  {two:12.3e}  {library:12.3e}")
    assert two < 1e-12
try:
    gram_schmidt(crowded(0))
except ValueError as exc:
    print("Exact duplication detected.",exc)
```

```text
delta    relative reconstruction    orthogonality    second pass    NumPy QR
 1e+00         4.504e-17         4.382e-16     3.185e-16     1.155e-15
 1e-04         4.692e-17         1.668e-12     3.070e-16     1.155e-15
 1e-08         4.921e-17         1.117e-08     3.162e-16     1.155e-15
 1e-11         5.245e-17         1.044e-05     3.104e-16     1.155e-15
Exact duplication detected. Dependent column 6 at this threshold
```

A useful regression test needs **both** errors. Even if one column retains an unwanted projection, $QR$ can reproduce the input by construction. A second pass cannot recover a direction already lost when forming the input array.

## 4 · Derive an SVD without using a library SVD

Find a unitary change of columns $V$ such that $B=AV$ has mutually orthogonal columns. Their norms are the singular values $`\sigma_i`$. Dividing by them yields $`U_B`$, so $`A=U_B\Sigma V^\dagger`$. The smallest singular value measures the least length a unit coefficient vector can produce.

Work with two real columns $x,y$. Their Gram block has entries $a=x^Tx$, $b=x^Ty$, $d=y^Ty$. Apply a plane rotation to the right.

```math
J=\frac{1}{\sqrt{1+t^2}}\begin{pmatrix}1&t\\-t&1\end{pmatrix},
\quad x'=\frac{x-ty}{\sqrt{1+t^2}},\quad
y'=\frac{tx+y}{\sqrt{1+t^2}}.
```

The rotated inner product $(x')^T y'$ is $[b+(a-d)t-bt^2]/(1+t^2)$. Setting it to zero and writing $`\tau=(d-a)/(2b)`$ gives $`t^2+2\tau t-1=0`$. Rationalizing the root of smaller magnitude avoids subtracting two large almost equal numbers.

```math
t=\frac{\mathrm{sign}_+(\tau)}{|\tau|+\sqrt{1+\tau^2}}.
```

Here either sign works at zero. Skip a pair when its absolute normalized overlap is already tiny. A later rotation can disturb an earlier pair, so repeat sweeps until a complete pass makes no changes. Apply every rotation to an identity accumulator as well. The implementation targets small real full-rank arrays.

```python
def jacobi_svd(A, tol=1e-13, sweeps=60):
    """One-sided Jacobi SVD for small real, full-column-rank matrices."""
    if np.iscomplexobj(A) or A.shape[0] < A.shape[1]:
        raise ValueError("Expected a real tall or square matrix")
    B = np.array(A,dtype=float,copy=True)
    n = B.shape[1]
    V = np.eye(n)
    for sweep in range(sweeps):
        changed = False
        for p in range(n-1):
            for q in range(p+1,n):
                x,y = B[:,p],B[:,q]
                a,b,d = x@x,x@y,y@y
                if abs(b) <= tol*np.sqrt(a*d):
                    continue
                tau = (d-a)/(2*b)
                t = np.copysign(1.,tau)/(abs(tau)+np.hypot(1.,tau))
                J = np.array([[1.,t],[-t,1.]])/np.hypot(1.,t)
                for M in (B,V):
                    M[:,[p,q]] = M[:,[p,q]] @ J
                changed = True
        if not changed:
            break
    else:
        raise ArithmeticError("Jacobi iteration did not converge")
    sigma = np.linalg.norm(B,axis=0)
    if np.any(sigma == 0):
        raise ValueError("A zero singular value needs a null-space convention")
    order = np.argsort(-sigma)
    return B[:,order]/sigma[order], sigma[order], V[:,order].T

A = crowded(1e-7)
left,sigma,Vt = jacobi_svd(A)
print("singular values",sigma)
print("least visible combination",Vt[-1])
print("length",np.linalg.norm(A@Vt[-1]))
np.testing.assert_allclose((left*sigma)@Vt,A,atol=1e-13)
np.testing.assert_allclose(left.T@left,np.eye(m),atol=1e-11)
np.testing.assert_allclose(sigma,np.linalg.svd(A,compute_uv=False),atol=2e-14)
```

```text
singular values [1.5878289 1.073674  1.        1.        0.9276268 0.6822991 0.0000001]
least visible combination [ 0.        -0.        -0.         0.         0.        -0.7071068
  0.7071068]
length 5.5251447000408716e-08
```

## 5 · Why the overlap squares the difficulty

Substitution gives $`A^\dagger A=V\Sigma^2V^\dagger`$. The ratio of largest to smallest singular value is the spectral condition number. Forming the Gram matrix squares that ratio. Near $10^{-8}$ relative column separation a squared singular value can approach double-precision roundoff relative to the largest. A slightly negative numerical eigenvalue here can reflect this loss of information.

Drag the exponent up and watch the smallest singular value pass the threshold. Changing the threshold changes the retained rank, independent of the QR calculation. The horizontal coordinate of the right panel measures how strongly we have mixed the two functions. It is unrelated to the O–H distance.

```python
levels = np.arange(1,12)
history = np.array([[errors(crowded(10.**-k),gram_schmidt(crowded(10.**-k),p))[1]
                     for p in (1,2)] for k in levels])

def basis_view(power, cutoff):
    A = crowded(10.**-power)
    _,z,_ = jacobi_svd(A)
    ratio = z/z[0]
    keep = ratio > 10.**-cutoff
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax.scatter(np.arange(1,m+1),ratio,c=np.where(keep,blue,red),s=52)
    ax.axhline(10.**-cutoff,color=gold,ls="--",label="Relative cutoff")
    ax.set(yscale="log",ylim=(1e-13,3),xlabel="Singular value index",
           ylabel="σ / largest σ",title=f"Retained directions  {keep.sum()} / {m}")
    ax.legend(frameon=False,loc="lower left")
    for j,color in enumerate([red,blue]):
        bx.semilogy(levels,history[:,j],"o-",color=color,label=["One pass","Two passes"][j])
    bx.axvline(power,color=gold,ls=":")
    bx.set(xlabel="p in δ = 10⁻ᵖ",ylabel="Orthogonality error",title="Modified Gram–Schmidt")
    bx.legend(frameon=False)
    plt.show()

basis_view(9,7)
```

![Water basis singular values and orthogonality errors as two columns coincide](figures/M06-orthogonalization-and-svd-1.png)

```python
display(widgets.interactive(basis_view,
    power=widgets.IntSlider(min=1,max=11,value=9,description="Mix p",continuous_update=False),
    cutoff=widgets.IntSlider(min=2,max=12,value=7,description="Cutoff p",continuous_update=False)))
```

## 6 · Test whether losing one direction costs occupied density

Obtain the five occupied restricted Hartree–Fock orbitals in the original basis and map them into the Euclidean representation $`W=LC_{\rm occ}`$. With six retained left singular vectors $`U_r`$, the best approximations are $P W$ where $`P=U_rU_r^\dagger`$. The integrated occupancy lost **before** renormalization is $`2\|(I-P)W\|_F^2`$. A subsequent QR restores the electron count. Its occupied projector can still differ from the original.

```python
mf = scf.RHF(mol).run(conv_tol=1e-11)
assert mf.converged
W = L@mf.mo_coeff[:,mf.mo_occ>0]
P = left[:,:-1]@left[:,:-1].T
projected = P@W
loss = 2*np.linalg.norm(W-projected)**2
Z,_ = gram_schmidt(projected,2)
print("lost occupancy",loss)
print("before and after QR",2*np.trace(projected.T@projected),2*np.trace(Z.T@Z))
print("occupied projector distance",np.linalg.norm(W@W.T-Z@Z.T))
np.testing.assert_allclose(2*np.trace(projected.T@projected)+loss,10,atol=1e-11)
np.testing.assert_allclose(2*np.trace(Z.T@Z),10)
assert loss > 1e-3
```

```text
lost occupancy 0.36711329545776883
before and after QR 9.632886704542248 10.0
occupied projector distance 0.6058987501701656
```

This is a projection of a fixed wavefunction. Reoptimizing in the smaller space would be a different experiment. A tiny singular value identifies an ill-resolved direction in this representation. It does not guarantee that the physical direction is unimportant.

## 7 · Worked extensions and reading

**Change the order.** Reverse the columns and compute another QR. Individual basis vectors and triangular factors change. For full rank the two projectors agree. Compare them before comparing individual columns.

**Translate a cutoff.** A relative threshold of $10^{-5}$ on singular values corresponds to $10^{-10}$ on the overlap eigenvalues in exact arithmetic. Keep this square in mind when setting the threshold in M07. A solver that first normalizes every column uses a different spectrum.

For an independent derivation see Strang's [Gram–Schmidt lecture](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-17-orthogonal-matrices-and-gram-schmidt/) and [SVD notes](https://ocw.mit.edu/courses/18-06sc-linear-algebra-fall-2011/pages/positive-definite-matrices-and-applications/singular-value-decomposition/). Compare [Lehtola's pivoted Cholesky approach](https://doi.org/10.1063/1.5139948) with [PySCF's SCF add-ons](https://pyscf.org/_modules/pyscf/scf/addons.html). Find the diagonal rescaling and the overlap cutoff in `canonical_orth_`. M07 takes the retained space into an actual orbital equation.

[← M05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M07 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md)
