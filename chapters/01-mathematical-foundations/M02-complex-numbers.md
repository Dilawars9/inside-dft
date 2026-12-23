# M02 · Complex numbers, orbital phases and interference in H₂⁺

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M02-complex-numbers.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M02-complex-numbers.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M02-complex-numbers.ipynb)

[← M01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M03 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md)

**Can an orbital change at every point in space while its density stays exactly the same?** Start with the square root of minus one. End with three independent checks on a one-electron molecule, including a three-dimensional numerical integral. You need M01's dot product and the distinction between a position and a length.

Our system is H₂⁺. The protons sit 2 bohr apart, a convenient fixed distance near the equilibrium region. There is one electron, so the electronic Hamiltonian has no electron–electron repulsion. We can isolate the effect of changing one phase without a self-consistent response.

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

## 1 · Give a number two coordinates

Write $z=x+iy$, with $i^2=-1$. Real and imaginary parts are ordinary real numbers. Multiplication distributes over addition. The last term of $(x+iy)(u+iv)$ contributes $-yv$ to the real part. Reflecting across the real axis gives the conjugate $`z^*=x-iy`$.

```math
zz^*=(x+iy)(x-iy)=x^2+y^2=|z|^2.
```

Let $`x=r\cos\phi`$ and $`y=r\sin\phi`$. Euler's formula $`e^{i\phi}=\cos\phi+i\sin\phi`$ packages a rotation into one number. The addition formulas for sine and cosine show that multiplication adds angles and multiplies lengths. Two angles differing by $`2\pi`$ describe the same phase. At zero length there is no unique angle.

```python
z = 3 + 4j  # Python uses j for the imaginary unit
radius, phase = abs(z), np.angle(z)
print("z²", z*z, " |z|²", z.conjugate()*z)
print("radius, radians", radius, phase)
np.testing.assert_allclose(radius*np.exp(1j*phase), z)
for deg in [0, 90, 180, 270]:
    print(deg, np.round(z*np.exp(1j*np.deg2rad(deg)), 8))
```

```text
z² (-7+24j)  |z|² (25+0j)
radius, radians 5.0 0.9272952180016122
0 (3+4j)
90 (-4+3j)
180 (-3-4j)
270 (4-3j)
```

## 2 · Repair the inner product

For $v=(1,i)^T$ the ordinary sum of squares vanishes even though the vector is nonzero. Conjugating the first slot turns the result into a sum of nonnegative numbers.

```math
\langle u|v\rangle=\sum_k u_k^*v_k,\quad
\langle u|v\rangle=\langle v|u\rangle^*,\quad
\langle au|bv\rangle=a^*b\langle u|v\rangle.
```

A dagger means transpose and conjugate. A one-dimensional NumPy array has no row or column orientation, so `v.T` alone changes nothing. `np.vdot` conjugates its first argument and flattens both inputs. Reserve it here for single vectors.

```python
v = np.array([1,1j])
u = np.array([1-2j,2])
print("bilinear", v @ v, " Hermitian", np.vdot(v,v))
print("u|v and v|u", np.vdot(u,v), np.vdot(v,u))
assert np.vdot(u,v) == np.vdot(v,u).conjugate()
assert np.vdot(v,v).real == 2
```

```text
bilinear 0j  Hermitian (2+0j)
u|v and v|u (1+4j) (1-4j)
```

In real space a wavefunction assigns a complex amplitude to each position. For one electron the probability of a small volume is approximately $`|\psi(\mathbf r)|^2\,d^3r`$. Integrating this quantity over all space must give one. In atomic units the amplitude has dimensions of bohr to the power $-3/2$ and the density has dimensions of inverse volume.

## 3 · Build a two-centre orbital with a controllable phase

Use one normalized real atomic orbital (AO) on each proton. Each STO-3G 1s function is a contracted sum of Gaussians. PySCF supplies their values and integrals. Define $`s=\int\chi_A\chi_B\,d^3r`$. The tails overlap, so $s$ is positive at this separation. Before normalization set

```math
f_\phi=\chi_A+e^{i\phi}\chi_B.
```

Multiply by its conjugate. The mixed products contain opposite phases, whose imaginary parts cancel.

```math
\begin{aligned}
f_\phi^* f_\phi
&=\chi_A^2+\chi_B^2+(e^{i\phi}+e^{-i\phi})\chi_A\chi_B\\[0pt]
&=\chi_A^2+\chi_B^2+2\cos\phi\,\chi_A\chi_B,\\[0pt]
N_\phi&=\int f_\phi^* f_\phi\,d^3r=2+2s\cos\phi,\\[0pt]
\psi_\phi&=f_\phi/\sqrt{N_\phi}.
\end{aligned}
```

The denominator changes with phase. The common shortcut $`1/\sqrt{2}`$ applies when the cross term integrates to zero. For distinct normalized functions $`|s|\lt1`$ guarantees a positive denominator. At coincident centres the antisymmetric combination would be the zero function.

```python
mol = gto.M(atom="H 0 0 -1; H 0 0 1", unit="Bohr",
            charge=1, spin=1, basis="sto-3g", verbose=0)
S = mol.intor("int1e_ovlp")
s = S[0,1]
print("AO labels", mol.ao_labels(), "\nS =\n", S)

def phase_pair(phi, overlap):
    """Normalized coefficients for two unit functions with real overlap."""
    if abs(overlap) >= 1:
        raise ValueError("The two functions must be independent")
    return np.array([1, np.exp(1j*phi)]) / np.sqrt(2 + 2*overlap*np.cos(phi))

for phi in (0, np.pi/2, np.pi):
    c = phase_pair(phi,s)
    print("φ, naive count, corrected count", phi, 1+s*np.cos(phi), np.vdot(c,S@c))
    np.testing.assert_allclose(np.vdot(c,S@c), 1, atol=1e-13)
```

```text
AO labels ['0 H 1s    ', '1 H 1s    ']
S =
 [[1.        0.4627777]
 [0.4627777 1.       ]]
φ, naive count, corrected count 0 1.4627776954301663 (1.0000000000000004+0j)
φ, naive count, corrected count 1.5707963267948966 1.0 (1.0000000000000002-2.7755575615628914e-17j)
φ, naive count, corrected count 3.141592653589793 0.5372223045698337 (1.0000000000000007+0j)
```

The matrix $S$ stores every pair integral. In `S @ c` each row contracts with the coefficients of the ket. The final `vdot` inserts the conjugated bra. Expanding these two operations gives the integral of the squared orbital. M03 will use the same rule for a projection.

## 4 · Separate an arbitrary phase from a physical change

Multiplying the whole orbital by $`e^{i\gamma}`$ leaves the density unchanged because the two factors cancel pointwise. Changing only the B coefficient changes the interference term. At the midpoint the two AO values equal $q$, so

```math
\rho_\phi(0)=q^2\frac{1+\cos\phi}{1+s\cos\phi}.
```

For $`\phi=\pi`$ the midpoint is a node. At $`\pi/2`$ there is no mixed term. The phases $`\phi`$ and $`-\phi`$ produce identical densities for these real basis functions, even though their amplitudes are complex conjugates. A density alone does not specify each coefficient.

```python
def on_axis(z):
    points = np.zeros((len(z),3))
    points[:,2] = z
    return mol.eval_gto("GTOval_sph", points)

axis = np.linspace(-5,5,501)
A = on_axis(axis)  # grid points × basis functions
c = phase_pair(np.pi/3,s)
psi = A @ c
rho = abs(psi)**2
print("centres at ±1 bohr, midpoint AO values", A[250])
print("max error after global rotation", np.max(abs(abs(psi*np.exp(1.17j))**2-rho)))
np.testing.assert_allclose(abs(A @ c.conj())**2, rho, atol=1e-14)
np.testing.assert_allclose(abs(A @ phase_pair(np.pi,s))[250], 0, atol=1e-14)
```

```text
centres at ±1 bohr, midpoint AO values [0.2230358 0.2230358]
max error after global rotation 1.1102230246251565e-16
```

### A second route through the density matrix

Distribute the products in the orbital density. Define $`D_{\mu\nu}=c_\mu c_\nu^*`$, with occupation one. The density contraction below uses real AO values. The conjugation on the coefficient is essential even in this real basis.

```math
\rho_g=\sum_{\mu\nu}A_{g\mu}D_{\mu\nu}A_{g\nu},
\qquad
\int \rho\,d^3r=\sum_{\mu\nu}D_{\mu\nu}S_{\nu\mu}.
```

The imaginary off-diagonal contributions cancel in pairs. A line through the bond can't establish the electron count. Generate a full three-dimensional atom-centred quadrature and compare its weighted sum against the analytical AO overlap.

```python
from pyscf import dft
D = np.outer(c,c.conj())
print("D\n",D)
np.testing.assert_allclose(D,D.conj().T)
np.testing.assert_allclose(np.einsum("gi,ij,gj->g", A,D,A),rho,atol=1e-14)
grid = dft.gen_grid.Grids(mol)
grid.level = 3
grid.build()
G = mol.eval_gto("GTOval_sph",grid.coords)
number = grid.weights @ abs(G @ c)**2
print("3D grid points, integral, trace", len(G), number, np.trace(D@S))
assert abs(number-1) < 1e-5
```

```text
D
 [[0.4060456+0.j        0.2030228-0.3516458j]
 [0.2030228+0.3516458j 0.4060456+0.j       ]]
3D grid points, integral, trace 19616 0.9999999978439236 (1.0000000000000002+0j)
```

## 5 · Does the energy respond?

In atomic units the one-electron operator is kinetic energy plus attraction to both protons. The matrix $h$ stores the integral of each AO against the operator acting on another AO. Symmetry gives $`h_{AA}=h_{BB}=a`$ and $`h_{AB}=h_{BA}=b`$. Expand the same four products, this time with $h$ between the coefficients.

```math
E(\phi)=c^\dagger h c+\frac1R
=\frac{a+b\cos\phi}{1+s\cos\phi}+\frac1R.
```

Set $`x=\cos\phi`$. Differentiating the quotient gives $(b-as)/(1+sx)^2$. The sign of $b-as$ decides which endpoint is lower. The two endpoints solve the symmetric two-centre problem in this basis. An arbitrary intermediate phase gives a trial state and generally fails the stationary equation $`hc=\epsilon Sc`$.

```python
h = mol.intor("int1e_kin")+mol.intor("int1e_nuc")
a,b = h[0]
print("a, b, b-as (Eh)", a,b,b-a*s)

def energy(phi):
    x = np.cos(phi)
    return (a+b*x)/(1+s*x)+mol.energy_nuc()

for angle in [0,60,90,120,180]:
    phi = np.deg2rad(angle)
    c0 = phase_pair(phi,s)
    el = np.vdot(c0,h@c0)
    np.testing.assert_allclose(el+mol.energy_nuc(),energy(phi))
    print(f"{angle:3d}°  {energy(phi): .8f} Eh   residual {np.linalg.norm(h@c0-el*S@c0):.3e}")
ref = scf.RHF(mol).run()
np.testing.assert_allclose(energy(0), ref.e_tot, atol=1e-10, rtol=0)
```

```text
a, b, b-as (Eh) -0.9543670382327297 -0.6293755971832692 -0.18771581863541303
  0°  -0.58269537 Eh   residual 8.671e-16
 60°  -0.53058822 Eh   residual 1.190e-01
 90°  -0.45436704 Eh   residual 1.877e-01
120°  -0.33225339 Eh   residual 2.413e-01
180°  -0.10494778 Eh   residual 3.381e-16
```

## 6 · Run a phase experiment

Move the global control with relative phase fixed at 0°. The real and imaginary amplitudes exchange weight. Watch the density and energy remain fixed. Now change the relative phase to 180°. The dashed curve marks the zero-phase density. The vertical axis in the middle panel is a volume density sampled on a line.

```python
def interference(relative, overall):
    phi, gamma = np.deg2rad([relative, overall])
    f = A @ (phase_pair(phi,s)*np.exp(1j*gamma))
    fig,axs = plt.subplots(1,3,figsize=(11,3.3),layout="constrained")
    ax,bx,cx = axs
    ax.plot(axis,f.real,color=blue,label="Real")
    ax.plot(axis,f.imag,color=red,label="Imaginary")
    ax.axhline(0,color=".7",lw=.8)
    ax.set(title="Amplitude",xlabel="z / bohr",ylim=(-.65,.65))
    ax.legend(frameon=False)
    bx.plot(axis,abs(A @ phase_pair(0,s))**2,"--",color=".55")
    bx.plot(axis,abs(f)**2,color=blue)
    bx.set(title="Density / bohr⁻³",xlabel="z / bohr",ylim=(0,.34))
    deg = np.linspace(0,360,361)
    cx.plot(deg,energy(np.deg2rad(deg)),color=blue)
    cx.scatter(relative,energy(phi),s=60,color=red,zorder=3)
    cx.set(title="Trial energy / Eh",xlabel="Relative phase / degrees")
    plt.show()

interference(120,30)
```

![Relative phase, interference density and one-electron energy in hydrogen](figures/M02-complex-numbers-1.png)

```python
def degrees(label, start):
    return widgets.IntSlider(min=0,max=360,step=5,value=start,description=label,
                             continuous_update=False)

display(widgets.interactive(interference,relative=degrees("Relative",120),
                            overall=degrees("Global",30)))
```

## 7 · Worked challenges

**Change the sign convention of one AO.** Replace $`\chi_B`$ by $`-\chi_B`$. What must change in the coefficient? Its sign must flip too. This is a coordinate change, so the orbital must survive pointwise. The off-diagonal entries of both integral matrices also change sign.

```python
sign = np.array([1.,-1.])
S2 = sign[:,None]*S*sign[None,:]
h2 = sign[:,None]*h*sign[None,:]
c2 = sign*c
np.testing.assert_allclose((A*sign) @ c2, A @ c)
np.testing.assert_allclose(np.vdot(c2,S2@c2),1)
np.testing.assert_allclose(np.vdot(c2,h2@c2),np.vdot(c,h@c))
print("Original and transformed overlap", s,S2[0,1])
```

```text
Original and transformed overlap 0.4627776954301664 -0.4627776954301664
```

**Move the protons far apart.** Before repeating the calculation, predict the limit. As $s$ and $b$ tend to zero, all phase choices approach the same energy. The AO products die away, suppressing interference. The remaining atomic energy still carries STO-3G basis error.

**Trace the implementation.** Read [Szabo and Ostlund, Modern Quantum Chemistry](https://store.doverpublications.com/products/9780486691862) for bra–ket algebra. In the [PySCF AO interface](https://pyscf.org/pyscf_api_docs/pyscf.gto.html) follow `eval_gto` and `intor`. Compare the overlap calculation with [PySCF numerical integration](https://pyscf.org/_modules/pyscf/dft/numint.html), where AO values and density matrices meet in `eval_rho`. Our explicit complex contraction makes the conjugation visible.

M03 asks how well one set of basis functions can represent an orbital obtained in another.

[← M01](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/linalg/__init__.py) · [M03 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md)
