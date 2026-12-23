# M09 · Gradients, Hessians and the bending of water

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M09-gradients-and-hessians.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M09-gradients-and-hessians.ipynb)

[← M08](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M08-multivariable-calculus.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M10 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M10-tensors-and-einsum.md)

**Why can a correct Cartesian Hessian give the wrong bending curvature?** Start from a distorted water molecule and calculate a two-dimensional energy surface. Reconstruct its derivatives using only molecular energies. Then transform PySCF's analytic gradient and Hessian and identify the term that a simple matrix rotation misses.

M08 differentiated a function in space while holding the electronic state fixed. Here each displacement moves nuclei and the electrons relax in a new restricted Hartree–Fock calculation. We use STO-3G to make repeated calculations inexpensive. The mathematics applies to any smooth energy surface with consistent derivatives.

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

## 1 · Choose a coordinate map

Let $`q=(r,\theta)`$ denote a common O–H length in bohr and the full H–O–H angle in radians. Fix oxygen at the origin and place the bisector along x. With $`c=\cos(\theta/2)`$ and $`s=\sin(\theta/2)`$ the two hydrogen vectors are

```math
R_\pm=(rc,\pm rs,0).
```

This two-coordinate surface permits a symmetric stretch and a bend. It excludes the asymmetric stretch. The angle split between the two bonds keeps the bisector fixed. The reference point, 1.10 Å and 115°, deliberately lies away from equilibrium. It makes the effect of a nonzero gradient observable. We store Cartesian components atom by atom in the order O, H₁, H₂.

```python
from functools import lru_cache
from pyscf.lib import param
q0 = np.array([1.10/param.BOHR,np.deg2rad(115.)])

def coordinates(q):
    r,t = q
    c,s = np.cos(t/2),np.sin(t/2)
    return r*np.array([[0.,0.,0.],[c,s,0.],[c,-s,0.]])

def solve(q):
    m = gto.M(atom=list(zip(["O","H","H"],coordinates(q))),
              unit="Bohr",basis="sto-3g",verbose=0)
    mf = scf.RHF(m).run(conv_tol=1e-13,conv_tol_grad=1e-9)
    if not mf.converged:
        raise ArithmeticError("SCF failed at "+str(q))
    return mf

@lru_cache(maxsize=512)
def sample(r,t):
    return solve((r,t)).e_tot

def energy(q):
    return sample(*map(float,q))

print("coordinates / bohr\n",coordinates(q0))
print("total energy / Eh",energy(q0))
```

```text
coordinates / bohr
 [[ 0.         0.         0.       ]
 [ 1.116884   1.7531567  0.       ]
 [ 1.116884  -1.7531567  0.       ]]
total energy / Eh -74.93158440856081
```

The cache holds scalar energies at exact coordinate tuples. Displacements are never rounded for cache keys. With an insufficiently precise cache two neighbours could become a single point and the derivative would falsely vanish.

## 2 · Build a quadratic model from first principles

Along a line $`q+\lambda d`$ the first derivative is $g^T d$ and the second is $d^T H d$. Taylor expansion around $`\lambda=0`$ gives

```math
E(q+d)=E(q)+g_r d_r+g_\theta d_\theta+
\frac12 H_{rr}d_r^2+H_{r\theta}d_r d_\theta+
\frac12 H_{\theta\theta}d_\theta^2+O(\|d\|^3).
```

Mixed partials agree for a smooth energy. The factor of one half disappears from the mixed term because both $`r\theta`$ and $`\theta r`$ occur in the matrix product. The negative Cartesian gradient is the force. The negative angular derivative is a generalized force, measured here in hartree per radian.

### Construct central differences

Let $`u=h_i e_i`$ and $`v=h_j e_j`$ with one step for each coordinate unit vector. Subtract opposite displacements to remove even powers. Add them to remove odd powers. The centre energy must be subtracted twice for the curvature.

```math
g_i\simeq\frac{E(q+u)-E(q-u)}{2h_i},\qquad
H_{ii}\simeq\frac{E(q+u)-2E(q)+E(q-u)}{h_i^2}.
```

For the mixed derivative use the four corners of a small rectangle. Weight each energy by the product of its two displacement signs. Constants, slopes and pure quadratic terms cancel. Each mixed term contributes $`+h_i h_j H_{ij}`$ after weighting.

```math
H_{ij}\simeq\frac{E(q+u+v)-E(q+u-v)-E(q-u+v)+E(q-u-v)}{4h_i h_j}.
```

For $n$ coordinates this costs $1+2n+4n(n-1)/2=1+2n^2$ energy evaluations. Check the stencil on a known quadratic with a nonzero mixed term before trusting a molecular result.

```python
def central_model(energy, q, steps):
    """Central gradient and symmetric Hessian of a real scalar function."""
    q = np.asarray(q,dtype=float)
    h = np.asarray(steps,dtype=float)
    if q.ndim != 1 or h.shape != q.shape or np.any(h <= 0):
        raise ValueError("Give one positive step per coordinate")
    delta = np.diag(h)
    g = np.zeros_like(q)
    H = np.zeros((len(q),len(q)))
    E = energy(q)
    for i,u in enumerate(delta):
        plus,minus = energy(q+u),energy(q-u)
        g[i] = (plus-minus)/(2*h[i])
        H[i,i] = (plus-2*E+minus)/h[i]**2
        for j in range(i):
            v = delta[j]
            mixed = energy(q+u+v)-energy(q+u-v)-energy(q-u+v)+energy(q-u-v)
            H[i,j] = H[j,i] = mixed/(4*h[i]*h[j])
    return E,g,H

K = np.array([[2.,-.7],[-.7,4.]])
test = lambda x: .5*x@K@x
_,gtest,Htest = central_model(test,q0,[.02,.03])
np.testing.assert_allclose(gtest,K@q0,atol=1e-11)
np.testing.assert_allclose(Htest,K,atol=1e-10)
steps = np.array([.0005,.0007])  # bohr, radians
E,gfd,Hfd = central_model(energy,q0,steps)
print("distinct molecular energies",sample.cache_info().currsize)
print("gradient in (r, θ)",gfd,"\nHessian\n",Hfd)
```

```text
distinct molecular energies 9
gradient in (r, θ) [0.2011428 0.0775255]
Hessian
 [[0.6171121 0.0219292]
 [0.0219292 0.2254715]]
```

## 3 · The second chain rule

Stack the nine Cartesian coordinates into $x(q)$. Use an index $a$ for a Cartesian component and $i,j$ for the two internal coordinates. Define the Jacobian $`J_{ai}=\partial x_a/\partial q_i`$ and the map curvature $`B_{aij}=\partial^2 x_a/\partial q_i\partial q_j`$. Lowercase $`g_x`$ and uppercase $`H_x`$ below are derivatives with respect to Cartesian coordinates.

```math
(g_q)_i=\sum_a (g_x)_a J_{ai}.
```

Differentiate this product. Differentiating the gradient gives the Cartesian Hessian contracted with another Jacobian. Differentiating the original Jacobian gives a term proportional to the Cartesian gradient.

```math
(H_q)_{ij}
=\sum_{ab}J_{ai}(H_x)_{ab}J_{bj}
+\sum_a(g_x)_a B_{aij}.
```

The second term vanishes for an affine coordinate map or a stationary Cartesian geometry. A bend follows a curved path. At our displaced geometry both ingredients are present. In particular a zero derivative along a constrained coordinate need not imply that all Cartesian forces vanish.

For each hydrogen write $`u_\pm=(c,\pm s,0)`$ and $`v_\pm=(-s,\pm c,0)`$. The factors of one half come from using the full angle as coordinate.

```math
\begin{aligned}
\partial_r R_\pm &=u_\pm,&
\partial_\theta R_\pm &= r v_\pm/2,\\[0pt]
\partial_{rr}R_\pm &=0,&
\partial_{r\theta}R_\pm &=v_\pm/2,&
\partial_{\theta\theta}R_\pm &=-r u_\pm/4.
\end{aligned}
```

```python
def geometry_derivatives(q):
    r,t = q
    c,s = np.cos(t/2),np.sin(t/2)
    u = np.array([[0.,0.,0.],[c,s,0.],[c,-s,0.]]).ravel()
    v = np.array([[0.,0.,0.],[-s,c,0.],[-s,-c,0.]]).ravel()
    J = np.column_stack([u,r*v/2])
    B = np.zeros((9,2,2))
    B[:,0,1] = B[:,1,0] = v/2
    B[:,1,1] = -r*u/4
    return J,B

J,B = geometry_derivatives(q0)
for i,delta in enumerate(np.eye(2)*1e-5):
    dxyz = (coordinates(q0+delta)-coordinates(q0-delta)).ravel()/2e-5
    np.testing.assert_allclose(dxyz,J[:,i],atol=1e-9)
print("J shape",J.shape,"B shape",B.shape)
```

```text
J shape (9, 2) B shape (9, 2, 2)
```

## 4 · Ask PySCF for Cartesian derivatives

The analytic RHF Hessian includes electronic response as well as nuclear repulsion. PySCF returns axes in the order atom A, atom B, Cartesian component of A, Cartesian component of B. To make a nine-by-nine matrix group each atom with its component **before** reshaping. All four axis lengths happen to be three for water. A mistaken reshape will pass a shape check.

Translation of the entire molecule must leave this isolated energy unchanged, so the three Cartesian gradients sum to zero. A uniform translation is also a null direction of the Cartesian Hessian.

```python
mf = solve(q0)
gx = mf.nuc_grad_method().kernel().ravel()
blocks = mf.Hessian().kernel()
Hx = blocks.transpose(0,2,1,3).reshape(9,9)
np.testing.assert_allclose(gx.reshape(3,3).sum(axis=0),0,atol=2e-7)
np.testing.assert_allclose(Hx@np.tile(np.eye(3),(3,1)),0,atol=3e-6)
g = J.T@gx
flat = J.T@Hx@J
correction = np.einsum("a,aij->ij",gx,B)
H = flat+correction
print("gradient",g,"\nprojected Hessian\n",flat)
print("map curvature contribution\n",correction,"\nfull Hessian\n",H)
print("errors in bending curvature, projected and full",
      abs(flat[1,1]-Hfd[1,1]),abs(H[1,1]-Hfd[1,1]))
np.testing.assert_allclose(g,gfd,atol=2e-6,rtol=0)
np.testing.assert_allclose(H,Hfd,atol=3e-6,rtol=0)
assert abs(correction[1,1]) > .001
```

```text
gradient [0.2011429 0.0775255]
projected Hessian
 [[ 0.617113  -0.0153661]
 [-0.0153661  0.3300005]]
map curvature contribution
 [[ 0.         0.0372952]
 [ 0.0372952 -0.1045289]]
full Hessian
 [[0.617113  0.0219291]
 [0.0219291 0.2254716]]
errors in bending curvature, projected and full 0.10452898842210034 1.3601271747765153e-07
```

The pure stretch correction vanishes because positions depend linearly on the bond length at fixed angle. The bend correction has a simple cross-check. Since $`B_{\theta\theta}=-(r/4)J_r`$, the missing angular curvature equals $`-r g_r/4`$. A radial force contributes to a bending second derivative even though the path holds the bond length fixed.

## 5 · Select the step using evidence

Decreasing the step reduces the leading $h^2$ bias but makes the numerator of each second difference smaller. An energy error of order $`\epsilon`$ can be amplified to order $`\epsilon/h^2`$. Repeat the bend alone and examine both regimes. The best step depends on the energy convergence and the coordinate scale.

```python
np.testing.assert_allclose(correction[1,1],-q0[0]*g[0]/4,atol=1e-13)
for h in 10.**np.arange(-1,-7,-1):
    d = np.array([0.,h])
    second = (energy(q0+d)-2*E+energy(q0-d))/h**2
    print(f"{h:.0e} rad    curvature {second: .9f}   absolute error {abs(second-H[1,1]):.3e}")
```

```text
1e-01 rad    curvature  0.225303016   absolute error 1.686e-04
1e-02 rad    curvature  0.225469972   absolute error 1.673e-06
1e-03 rad    curvature  0.225471510   absolute error 1.351e-07
1e-04 rad    curvature  0.225468000   absolute error 3.645e-06
```

```text
1e-05 rad    curvature  0.224247287   absolute error 1.224e-03
```

```text
1e-06 rad    curvature  0.142108547   absolute error 8.336e-02
```

## 6 · How far does the local prediction travel?

Collect relaxed electronic energies along a fixed-length bend once. The slider reads that table without launching new SCF calculations. The solid blue curve is the computed energy change. The right panel compares two Taylor models against it. The red model omits the map curvature. At a fixed displacement, the difference between the predictions is half the correction times the squared angular displacement.

```python
offsets = np.arange(-20,21,1)
angles = np.deg2rad(offsets)
scan = np.array([energy(q0+[0.,a])-E for a in angles])
def quadratic(curvature):
    return g[1]*angles+.5*curvature*angles**2

def bend_model(offset):
    j = int(offset+20)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.7),layout="constrained")
    ax.plot(offsets,1000*scan,color=blue,lw=2.6,label="RHF")
    for model,color,name in [(flat,red,"Projected"),(H,gold,"Full")]:
        prediction = quadratic(model[1,1])
        ax.plot(offsets,1000*prediction,"--",color=color,label=name)
        bx.plot(offsets,1000*(prediction-scan),color=color,label=name)
        bx.scatter(offset,1000*(prediction[j]-scan[j]),color=color,zorder=3)
    ax.scatter(offset,1000*scan[j],color=blue,zorder=3)
    ax.set(title=f"Water at {115+offset}°",ylabel="ΔE / mEh")
    ax.legend(frameon=False,fontsize=8)
    bx.axhline(0,color=".65",lw=.8)
    bx.set(title="Prediction minus RHF",ylabel="Error / mEh")
    for panel in [ax,bx]:
        panel.axvline(offset,color=".55",ls=":")
        panel.set_xlabel("Displacement from 115° / degrees")
    plt.show()

bend_model(-14)
```

![Water bending energy, local predictions and curvature corrections](figures/M09-gradients-and-hessians-1.png)

```python
display(widgets.interactive(bend_model,offset=widgets.IntSlider(
    min=-20,max=20,value=-14,description="Bend (°)",continuous_update=False)))
```

## 7 · Worked extensions

**Switch to degrees.** Let $`\theta=(\pi/180)\alpha`$. The angular gradient gains one factor of $`\pi/180`$, the angular curvature two, and the mixed length–angle derivative only one. The predicted energy for the same physical displacement is unchanged. Use both coordinates so the test also exercises the off-diagonal terms.

```python
scale = np.diag([1.,np.pi/180])
d_degrees = np.array([.01,-3.])
d_radians = scale@d_degrees
delta = lambda d,g,H: g@d+.5*d@H@d
pred = delta(d_radians,g,H)
np.testing.assert_allclose(pred,delta(d_degrees,scale.T@g,scale.T@H@scale))
print("mixed stretch and bend / Eh",pred," actual",energy(q0+d_radians)-E)
```

```text
mixed stretch and bend / Eh -0.0017193510191828788  actual -0.0017148093782282103
```

**Can these two curvature eigenvalues be reported as vibrational frequencies?** No. The coordinates have different units, the motion is constrained and the molecule is displaced. A harmonic frequency analysis requires a stationary structure, an appropriate mass metric and treatment of overall translations and rotations. A full water molecule has an additional asymmetric stretch omitted here.

**Source exercise.** Follow [PySCF's RHF gradient](https://pyscf.org/_modules/pyscf/grad/rhf.html) and [RHF Hessian](https://pyscf.org/_modules/pyscf/hessian/rhf.html). Find how `hess_elec` uses the orbital response and how the nuclear term enters. Read [Fornberg on finite-difference weights](https://doi.org/10.1090/S0025-5718-1988-0935077-0) for a generalization of the symmetric stencils. [Helgaker, Jørgensen and Olsen](https://onlinelibrary.wiley.com/doi/book/10.1002/9781119019572) provide the electronic structure background.

The contraction of a three-index array with a vector in section 4 is already tensor algebra. M10 applies the same discipline to four-index electron repulsion integrals.

[← M08](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M08-multivariable-calculus.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M10 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M10-tensors-and-einsum.md)
