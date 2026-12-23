# M01 · Vectors and inner products in a bending water molecule

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M01-vectors-and-inner-products.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M01-vectors-and-inner-products.ipynb)

[Start here](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M02 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M02-complex-numbers.md)

**Can you read three lines of coordinates and predict which part of the energy rises when water bends?** Measure two bonds, reconstruct a missing distance, then predict a force along a bend. Finally ask PySCF whether the electrons reinforce the nuclear contribution.

Start with arithmetic and elementary trigonometry. The last section introduces a derivative as a slope and checks it with differences. You can use the electronic solver as a measuring instrument until P04. The coordinates come from the rounded gas-phase equilibrium geometry in the [NIST water entry](https://cccbdb.nist.gov/exp2x.asp?casno=7732185). We hold both O–H distances fixed.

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

## 1 · Three numbers can describe a point or a displacement

A scalar such as a bond length has a magnitude and a unit. A vector also has a direction. Choose an origin, a plane and three perpendicular unit directions. A position gives the displacement from the origin. A bond gives the displacement from one nucleus to another. Their arrays look identical, so the distinction must come from our algebra.

Put O at the origin and H₁ along positive x. A right triangle with hypotenuse $r$ puts H₂ at $`x=r\cos\theta`$ and $`y=r\sin\theta`$. Rotation by a positive angle runs counterclockwise looking down the positive z axis. NumPy expects radians, with $`\pi`$ radians in a half turn.

```math
\mathbf R_O=(0,0,0),\quad \mathbf R_1=(r,0,0),\quad
\mathbf R_2=(r\cos\theta,r\sin\theta,0).
```

One row per atom makes the shape (3, 3). The first 3 counts nuclei and the second counts coordinates. The shape alone cannot tell you which axis to sum over.

```python
r0, theta0 = 0.9578, 104.478  # Å, degrees

def water(degrees, r=r0):
    t = np.deg2rad(degrees)
    return np.array([[0., 0., 0.], [r, 0., 0.],
                     [r*np.cos(t), r*np.sin(t), 0.]])

def bonds(xyz):
    return xyz[1] - xyz[0], xyz[2] - xyz[0]

xyz = water(theta0)
a, b = bonds(xyz)
print("O, H1, H2 in Å\n", xyz)
print("O to H1", a, " O to H2", b)
print("H1 to H2", b-a)
shift = np.array([3., -2., 1.])
np.testing.assert_allclose(bonds(xyz+shift), (a,b), atol=1e-14)
```

```text
O, H1, H2 in Å
 [[ 0.         0.         0.       ]
 [ 0.9578     0.         0.       ]
 [-0.2394579  0.9273838  0.       ]]
O to H1 [0.9578 0.     0.    ]  O to H2 [-0.2394579  0.9273838  0.       ]
H1 to H2 [-1.1972579  0.9273838  0.       ]
```

Translation adds the same three numbers to each atom. They cancel in $`\mathbf a=\mathbf R_1-\mathbf R_O`$. Reversing a bond multiplies its vector by $-1$. Those two operations have very different effects when measuring an angle. Both arrows at the central atom must point outward.

## 2 · Length, inner product and the law of cosines

Apply Pythagoras in the xy plane and then to the triangle with vertical leg $`a_z`$. This gives the Euclidean length. Multiplying matching components and adding defines the real dot product.

```math
\|\mathbf a\|=\sqrt{a_x^2+a_y^2+a_z^2},
\qquad \mathbf a\cdot\mathbf b=\sum_{k=1}^{3} a_k b_k.
```

Take the square of the third side and distribute the product. Each cross term contributes the same scalar.

```math
\|\mathbf b-\mathbf a\|^2
=\mathbf a\cdot\mathbf a+\mathbf b\cdot\mathbf b-2\mathbf a\cdot\mathbf b.
```

In axes aligned with the first bond, the first component of the second is $`\|\mathbf b\|\cos\theta`$. The dot product becomes $`\|\mathbf a\|\|\mathbf b\|\cos\theta`$. This establishes the law of cosines. The two length factors divide out, leaving a dimensionless number. An obtuse angle should give a negative dot product.

```python
def dot3(u, v):
    return sum(u[k]*v[k] for k in range(3))

ra, rb = np.sqrt(dot3(a,a)), np.sqrt(dot3(b,b))
cosine = dot3(a,b)/(ra*rb)
theta = np.arccos(np.clip(cosine, -1, 1))
d = np.sqrt(ra**2 + rb**2 - 2*dot3(a,b))
print("dot (Å²), cos, angle (degrees)", dot3(a,b), cosine, np.rad2deg(theta))
print("OH distances and HH distance (Å)", ra, rb, d)
np.testing.assert_allclose(d, np.linalg.norm(xyz[2]-xyz[1]))
assert abs(d - 1.5144) < 0.0002
```

```text
dot (Å²), cos, angle (degrees) -0.22935277251965508 -0.25000824359886903 104.478
OH distances and HH distance (Å) 0.9578 0.9578 1.5144197651375626
```

The last check uses NIST's independently tabulated rounded H–H separation. A tolerance of a few ten-thousandths of an ångström allows for rounding. Testing at machine precision against rounded data would confuse input uncertainty with an implementation error.

## 3 · Projection and the shortest residual

How much of the second bond points along the first? Approximate $`\mathbf b`$ by $`t\mathbf a`$. Complete the square in the squared error.

```math
\begin{aligned}
L(t)&=\|\mathbf b\|^2-2t(\mathbf a\cdot\mathbf b)+t^2\|\mathbf a\|^2\\[0pt]
&=\|\mathbf a\|^2(t-t_*)^2+\|\mathbf b\|^2-
\frac{(\mathbf a\cdot\mathbf b)^2}{\|\mathbf a\|^2},\\[0pt]
t_*&=\frac{\mathbf a\cdot\mathbf b}{\mathbf a\cdot\mathbf a}.
\end{aligned}
```

The squared term is nonnegative. The residual at the minimum has zero dot product with the first bond. Its nonnegative squared length also proves $`|\mathbf a\cdot\mathbf b|\leq\|\mathbf a\|\|\mathbf b\|`$. That inequality explains the domain of the inverse cosine. Clipping above protects against roundoff at the endpoints. A zero bond has no defined angle.

The cross product has length $`\|\mathbf a\|\|\mathbf b\|\sin\theta`$, the area of the parallelogram. Use the area and the dot product as the sine and cosine inputs to `atan2`. This retains sensitivity close to a straight line where cosine changes very little.

```python
def bond_angle(a, b):
    """Angle in radians between two nonzero real Cartesian displacements."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.shape != (3,) or b.shape != (3,):
        raise ValueError("Expected two Cartesian vectors")
    if min(np.linalg.norm(a), np.linalg.norm(b)) == 0:
        raise ValueError("A zero bond has no direction")
    return np.arctan2(np.linalg.norm(np.cross(a, b)), a @ b)

p = (a @ b)/(a @ a)*a
res = b-p
print("parallel, perpendicular (Å)", p, res)
np.testing.assert_allclose(a @ res, 0, atol=1e-14)
np.testing.assert_allclose(b @ b, p @ p + res @ res)
for deg in [0.000001, theta0, 179.999999]:
    u,v = bonds(water(deg))
    print(deg, "→", np.rad2deg(bond_angle(u,v)))
    np.testing.assert_allclose(np.rad2deg(bond_angle(u,v)), deg, atol=1e-10)
```

```text
parallel, perpendicular (Å) [-0.2394579 -0.        -0.       ] [0.        0.9273838 0.       ]
1e-06 → 9.999999999999997e-07
104.478 → 104.478
179.999999 → 179.999999
```

## 4 · Turn the geometry into a term of the Hamiltonian

In atomic units lengths are in bohr and the electrostatic energy of two point nuclei is $`Z_AZ_B/R_{AB}`$ in hartree. Pair indices count each unordered pair once. For water the charges are 8, 1, 1. Since $`1-\cos\theta=2\sin^2(\theta/2)`$, the H–H distance at equal bond lengths is $`2r\sin(\theta/2)`$.

```math
E_{\mathrm{NN}}=\sum_{A\lt B}\frac{Z_AZ_B}{R_{AB}}
=\frac{16}{r}+\frac{1}{2r\sin(\theta/2)}.
```

The oxygen terms are constant along this bend. Opening the angle separates the protons and lowers their repulsion. Compare the simplified expression with a loop over coordinates and a library calculation. Dividing ångström values by the number of ångströms in one bohr performs the conversion exactly once.

```python
from pyscf.lib import param
r_bohr = r0/param.BOHR

def enn(rad):
    return 16/r_bohr + 1/(2*r_bohr*np.sin(rad/2))

def water_mol(deg):
    return gto.M(atom=list(zip(["O","H","H"], water(deg))),
                 unit="Angstrom", basis="sto-3g", verbose=0)

mol = water_mol(theta0)
R, Z = mol.atom_coords(), mol.atom_charges()
pairs = [Z[i]*Z[j]/np.linalg.norm(R[i]-R[j])
         for i in range(3) for j in range(i)]
print("O–H1, O–H2, H1–H2 (Eh)", pairs)
print("pair sum, angle expression, PySCF", sum(pairs), enn(theta), mol.energy_nuc())
np.testing.assert_allclose([sum(pairs), enn(theta)], mol.energy_nuc(), atol=1e-12, rtol=0)
```

```text
O–H1, O–H2, H1–H2 (Eh) [np.float64(4.419939118145751), np.float64(4.419939118145751), np.float64(0.3494257161071403)]
pair sum, angle expression, PySCF 9.189303952398642 9.189303952398642 9.189303952398642
```

## 5 · Predict a slope, then try to disprove it

The slope is the change in energy per small change in angle. Differentiate the reciprocal sine, multiplying by one half from its argument. Evaluate with radians.

```math
\frac{dE_{\mathrm{NN}}}{d\theta}
=-\frac{\cos(\theta/2)}{4r\sin^2(\theta/2)},\qquad
D_h=\frac{E(\theta+h)-E(\theta-h)}{2h}.
```

The two evaluations lie on opposite sides. Even powers of $h$ in their Taylor expansions cancel, so the leading truncation error after division is proportional to $h^2$. If we keep shrinking the interval, subtracting nearly equal values loses significant digits. Watch for both regimes.

```python
slope = -np.cos(theta/2)/(4*r_bohr*np.sin(theta/2)**2)
print("analytic Eh/rad", slope, " Eh/degree", slope*np.pi/180)
for h in 10.**np.arange(-1,-10,-1):
    fd = (enn(theta+h)-enn(theta-h))/(2*h)
    print(f"{h:.0e} rad   {fd: .10f} Eh/rad   error {abs(fd-slope):.3e}")
np.testing.assert_allclose((enn(theta+1e-4)-enn(theta-1e-4))/2e-4, slope, atol=1e-8)
```

```text
analytic Eh/rad -0.13533080792701943  Eh/degree -0.002361968177710531
1e-01 rad   -0.1358172399 Eh/rad   error 4.864e-04
1e-02 rad   -0.1353356574 Eh/rad   error 4.849e-06
1e-03 rad   -0.1353308564 Eh/rad   error 4.849e-08
1e-04 rad   -0.1353308084 Eh/rad   error 4.903e-10
1e-05 rad   -0.1353308080 Eh/rad   error 5.510e-11
1e-06 rad   -0.1353308079 Eh/rad   error 3.372e-11
1e-07 rad   -0.1353308043 Eh/rad   error 3.586e-09
1e-08 rad   -0.1353307688 Eh/rad   error 3.911e-08
1e-09 rad   -0.1353308576 Eh/rad   error 4.970e-08
```

## 6 · Explore the bend

Drag the angle. The dashed segment is the perpendicular residual. The gold segment is the projection, which switches sides at 90°. The energy axis subtracts the reference value to expose the small angular contribution. A zero on this scale means equal energies.

```python
def bend(angle):
    u,v = bonds(water(angle))
    p = (u@v)/(u@u)*u
    fig,(ax,bx) = plt.subplots(1,2,figsize=(9,3.6),layout="constrained")
    for vec in [u,v]:
        ax.plot([0,vec[0]],[0,vec[1]],color=blue,lw=3,marker="o")
    ax.plot([0,p[0]],[0,p[1]],color=gold,lw=5)
    ax.plot([p[0],v[0]],[p[1],v[1]],"--",color=red)
    for s,q in zip(["O","H₁","H₂"],[np.zeros(3),u,v]):
        ax.annotate(s,q[:2],xytext=(0,8),textcoords="offset points")
    ax.set(xlim=(-1.1,1.2),ylim=(-.3,1.35),aspect="equal",xlabel="x / Å",ylabel="y / Å",
           title=f"Bond angle {angle:.2f}°")
    grid = np.linspace(55,175,181)
    delta = lambda x: 1000*(enn(np.deg2rad(x))-enn(theta))
    bx.plot(grid,delta(grid),color=blue)
    bx.axhline(0,color=".7",ls=":")
    bx.scatter(angle,delta(angle),s=65,color=red,zorder=3)
    bx.set(xlabel="Angle / degrees",ylabel="ΔE / mEh",title="Nuclear repulsion")
    plt.show()

bend(theta0)
```

![Water bond vectors and nuclear repulsion along a fixed-length bend](figures/M01-vectors-and-inner-products-1.png)

```python
display(widgets.interactive(bend, angle=widgets.FloatSlider(
    min=55,max=175,step=0.1,value=104.5,description="HOH (°)",continuous_update=False)))
```

## 7 · What holds water bent?

If nuclear repulsion were the only term, the minimum along this scan would be linear. Permit all ten electrons to respond at every angle using restricted Hartree–Fock (RHF) in a small STO-3G basis. The total energy includes the nuclear term. Subtraction isolates the electronic contribution. Each row below is a separate self-consistent calculation.

```python
def components(deg):
    m = water_mol(deg)
    mf = scf.RHF(m).run(conv_tol=1e-11)
    assert mf.converged
    return np.array([m.energy_nuc(), mf.e_tot-m.energy_nuc(), mf.e_tot])

ref = components(theta0)
print("angle     Δnuclear  Δelectronic   Δtotal   (mEh)")
for deg in [75,90,100,theta0,115,135,160]:
    row = 1000*(components(deg)-ref)
    print(f"{deg:7.3f}", *(f"{v:11.4f}" for v in row))
    np.testing.assert_allclose(row[0]+row[1],row[2],atol=2e-10)
```

```text
angle     Δnuclear  Δelectronic   Δtotal   (mEh)
 75.000    104.3583    -69.8028     34.5555
 90.000     41.2454    -36.0219      5.2235
100.000     11.1881    -11.6983     -0.5103
104.478      0.0000      0.0000      0.0000
115.000    -21.8836     29.5416      7.6580
135.000    -50.4190     91.5153     41.0963
160.000    -68.9180    162.3467     93.4287
```

Read the last two rows together. The electronic cost of opening the angle can exceed the nuclear saving. The competing slopes explain how a bent minimum is possible. This fixed-length, finite-basis scan cannot establish the experimental equilibrium angle. A genuine geometry optimization would also relax both lengths and test the curvature.

## 8 · Worked checks and a route into the source

**Reverse one arrow.** Replacing $`\mathbf a`$ by $`-\mathbf a`$ changes the cosine's sign while preserving the sine. The returned angle becomes $`180^\circ-104.478^\circ=75.522^\circ`$. This is a common error when reading consecutive point differences.

**Break the symmetry.** Take the second bond to 1.10 Å and predict which term fails in the half-angle shortcut. With lengths $`r_1,r_2`$ the distance becomes $`\sqrt{(r_1-r_2)^2+4r_1r_2\sin^2(\theta/2)}`$. The oxygen contribution becomes $`8/r_1+8/r_2`$. Check both changes against the pair loop before attempting the slope.

**Follow the calculation.** In [PySCF Mole](https://pyscf.org/_modules/pyscf/gto/mole.html) search for `atom_coords` and `energy_nuc`. Track the coordinate unit and the counting of pairs. The electronic calculation will reappear in P04. For the geometry see [NIST CCCBDB, H₂O](https://cccbdb.nist.gov/exp2x.asp?casno=7732185). For projections see [Strang, MIT 18.06, lecture 16](https://ocw.mit.edu/courses/18-06-linear-algebra-spring-2010/resources/lecture-16-projection-matrices-and-least-squares/).

The dot product worked because these components were real and the axes were perpendicular unit vectors. M02 changes the number system. M03 changes the basis.

[Start here](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M02 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M02-complex-numbers.md)
