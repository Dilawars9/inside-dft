# Q01 · Wavefunctions, probability and the moving electron in H₂⁺

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q01-wavefunctions-and-probability.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q01-wavefunctions-and-probability.ipynb)

[← M10](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q02 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md)

**A molecule has one electron. Can its energy distribution stay fixed while the probability of finding it on the right changes with time?** We will predict that probability analytically in a two-state model and integrate a three-dimensional molecular wavefunction to check it.

Start with M02's complex numbers and M08's volume element. We use atomic units, so $`\hbar=m_e=e=1`$. The hydrogen atom is an exact normalization check. The molecular calculation uses fixed nuclei, a finite Gaussian basis and an explicitly prepared superposition. All lengths are in bohr.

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

## 1 · From an amplitude to a probability

Imagine preparing the same one-electron state many times and recording where a position detector clicks. The wavefunction $`\psi(\mathbf r,t)`$ is a complex amplitude. The Born rule assigns a probability to a **region** $`\Omega`$.

```math
P(\Omega,t)=\int_\Omega \psi^*(\mathbf r,t)\psi(\mathbf r,t)\,d^3r,
\qquad \int_{\mathbb R^3}|\psi|^2\,d^3r=1.
```

We suppress a fixed normalized spin factor. For this one electron the probability density also equals the electron number density. In an $N$-electron problem the normalized many-electron probability lives on configuration space. The ordinary electron density integrates to $N$. This distinction matters when a later chapter uses a doubly occupied spatial orbital.

Probability is dimensionless, so $`\psi`$ has units of length to the power $-3/2$. The density at a point can exceed one in a sufficiently small unit of volume. A finite position probability requires an integral. Given a trial amplitude $f$ of finite nonzero norm, write $`\psi=A f`$. Substituting above gives $`|A|^2\int|f|^2=1`$. The magnitude is fixed and its common phase is arbitrary.

## 2 · Predict a detector count for atomic hydrogen

Take $f=e^{-r}$ and integrate angles first. Two integrations by parts give the normalization integral and the mass inside a ball of radius $b$.

```math
\begin{aligned}
1&=4\pi |A|^2\int_0^\infty r^2e^{-2r}\,dr=\pi|A|^2,\\[0pt]
P(r\le b)&=4\int_0^b r^2e^{-2r}\,dr
=1-e^{-2b}(1+2b+2b^2).
\end{aligned}
```

Choose $`A=1/\sqrt\pi`$. Check the antiderivative by differentiating the final expression. It returns the shell distribution $4b^2e^{-2b}$. The peak of that distribution is at one bohr. It need not split the probability into equal halves.

```python
from scipy.integrate import quad

def enclosed(b):
    return 1-np.exp(-2*b)*(1+2*b+2*b*b)

for b in [.5,1.,2.,4.]:
    integral = quad(lambda r: 4*r*r*np.exp(-2*r),0,b)[0]
    print(f"b = {b:3.1f}   probability {integral:.8f}   expected in 1000 shots {1000*integral:.1f}")
    np.testing.assert_allclose(integral,enclosed(b),atol=1e-13)

lo,hi = 0.,10.
for _ in range(50):
    mid = (lo+hi)/2
    if enclosed(mid) < .5:
        lo = mid
    else:
        hi = mid
print("median radius / bohr",(lo+hi)/2)
```

```text
b = 0.5   probability 0.08030140   expected in 1000 shots 80.3
b = 1.0   probability 0.32332358   expected in 1000 shots 323.3
b = 2.0   probability 0.76189669   expected in 1000 shots 761.9
b = 4.0   probability 0.98624603   expected in 1000 shots 986.2
median radius / bohr 1.3370301568617782
```

In independent repetitions the indicator for a click inside the sphere has mean $p$ and variance $p(1-p)$ because its square equals itself. The variance of a sample fraction from $n$ preparations is $p(1-p)/n$. This is statistical uncertainty. Changing a quadrature grid produces a different kind of error.

```python
p = enclosed(1.)
rng = np.random.default_rng(41)
for count in [100,10000]:
    fractions = rng.binomial(count,p,size=4000)/count
    print("shots, empirical spread, predicted spread",count,fractions.std(),np.sqrt(p*(1-p)/count))
```

```text
shots, empirical spread, predicted spread 100 0.047135081879105714 0.04677450630040994
shots, empirical spread, predicted spread 10000 0.004603717104077422 0.004677450630040994
```

## 3 · Prepare two states of H₂⁺

Put protons at $z=-1$ and $+1$. Charge +1 leaves one electron. The stationary equation in an atomic orbital basis is $`hC=SC\epsilon`$, derived in M07. The nuclear repulsion adds the same $1/R$ to both energies and cancels from their difference. Solve in cc-pVDZ. Verify even and odd parity numerically before using symmetry.

An eigenvector may come back with either sign. Choose the two functions positive at the right proton so a positive sum will enhance density on that side. This fixes a reproducible convention for the relative phase.

```python
from scipy.linalg import eigh
mol = gto.M(atom="H 0 0 -1; H 0 0 1",unit="Bohr",basis="cc-pvdz",
            charge=1,spin=1,verbose=0)
S = mol.intor("int1e_ovlp")
h = mol.intor("int1e_kin")+mol.intor("int1e_nuc")
eps,C = eigh(h,S)
B = C[:,:2].copy()

def modes(points):
    return mol.eval_gto("GTOval_sph",np.asarray(points,float))@B

B *= np.where(modes([[0,0,1]])[0]<0,-1,1)
probe = np.array([[.3,.4,.7],[.1,-.2,1.1],[0.,0.,.2]])
np.testing.assert_allclose(modes(-probe),modes(probe)*[1,-1],atol=1e-11)
np.testing.assert_allclose(B.T@S@B,np.eye(2),atol=1e-12)
gap = eps[1]-eps[0]
period = 2*np.pi/gap
print("electronic energies / Eh",eps[:2])
print("gap / Eh",gap,"period / atomic time units",period)
```

```text
electronic energies / Eh [-1.1002647 -0.6645921]
gap / Eh 0.43567259439585904 period / atomic time units 14.421805245501819
```

## 4 · Solve the time dependence

Insert $`\psi(\mathbf r,t)=g(\mathbf r)a(t)+u(\mathbf r)b(t)`$ into $`i\partial_t\psi=\hat h\psi`$. Multiply by $`g^*`$ and integrate. Orthogonality removes the $u$ term and gives $`i\dot a=\epsilon_g a`$. The second equation has the same form with $`\epsilon_u`$. Each solution has a constant magnitude and a rotating phase.

Factor out $`e^{-i\epsilon_g t}`$. It cancels from every position probability. Parameterize the remaining normalized pair by a mixing angle $`\theta`$ and an initial phase $`\phi_0`$.

```math
\psi\sim\cos(\theta/2)g+
e^{i(\phi_0-\Delta E t)}\sin(\theta/2)u,\qquad
\Delta E=\epsilon_u-\epsilon_g.
```

For real $g,u$, multiplying by the complex conjugate gives a term $`\sin\theta\cos(\phi_0-\Delta E t)gu`$. It integrates to zero over all space because $g u$ is odd. It survives on either side of the midpoint plane. The two separate squared terms each put half their mass on the right. Thus

```math
P_R(t)=\frac12+I_R\sin\theta\cos(\phi_0-\Delta E t),
\quad I_R=\int_{z>0}g(\mathbf r)u(\mathbf r)\,d^3r.
```

Cauchy–Schwarz on that half-space gives $`|I_R|\le1/2`$. This guarantees a probability between zero and one. The energy expectation $`\epsilon_g\cos^2(\theta/2)+\epsilon_u\sin^2(\theta/2)`$ is independent of time.

```python
def two_state(theta, phase):
    """Normalized amplitudes in an orthonormal pair. Angles in radians."""
    theta, phase = np.broadcast_arrays(theta, phase)
    return np.stack([np.cos(theta/2), np.exp(1j*phase)*np.sin(theta/2)], axis=-1)

times = period*np.array([0.,.25,.5,.75,1.])
amp = two_state(np.pi/2,-gap*times)
print("time / period and energy probabilities\n",np.column_stack([times/period,abs(amp)**2]))
np.testing.assert_allclose(abs(amp)**2@eps[:2],eps[:2].mean())
```

```text
time / period and energy probabilities
 [[0.   0.5  0.5 ]
 [0.25 0.5  0.5 ]
 [0.5  0.5  0.5 ]
 [0.75 0.5  0.5 ]
 [1.   0.5  0.5 ]]
```

## 5 · Build a half-space detector by quadrature

The two selected states have axial symmetry. Verify that assumption away from the bond before replacing the azimuthal integral by $`2\pi`$. Let $`s=\sqrt{x^2+y^2}`$. A cylindrical volume element is $`s\,ds\,d\varphi\,dz`$. On a finite cylinder use a product of two Gauss–Legendre rules. Map a node $x$ from $[-1,1]$ to $L(x+1)/2$ and multiply its weight by $L/2$.

For columns of sampled states $`F_{gi}`$ and weights $`w_g`$, form $`M_R=F^\dagger\mathrm{diag}(w)F`$. Its diagonal entries are half-space probabilities of the separate states. Its off-diagonal entry is $`I_R`$. Increase both the integration range and the number of points to check the omitted tails.

```python
np.testing.assert_allclose(modes([[.5,0,.7]]),modes([[0,.5,.7]]),atol=1e-11)

def half_space(L,n,side):
    nodes,weights = np.polynomial.legendre.leggauss(n)
    x,w = L*(nodes+1)/2,L*weights/2
    s,z = np.meshgrid(x,x,indexing="ij")
    W = (2*np.pi*s*w[:,None]*w[None,:]).ravel()
    xyz = np.column_stack([s.ravel(),np.zeros(n*n),side*z.ravel()])
    F = modes(xyz)
    return F.T@(W[:,None]*F)

for L,n in [(5,40),(9,64),(12,96)]:
    right = half_space(L,n,1)
    left = half_space(L,n,-1)
    print("range, order, overlap on right, total error",L,n,right[0,1],
          np.linalg.norm(right+left-np.eye(2)))
print("right detector\n",right)
np.testing.assert_allclose(right+left,np.eye(2),atol=1e-9)
I = right[0,1]
pr = np.einsum("ti,ij,tj->t",amp.conj(),right,amp).real
print("right probability",pr)
np.testing.assert_allclose(pr,.5+I*np.cos(gap*times),atol=1e-9)
assert abs(I) <= .5
```

```text
range, order, overlap on right, total error 5 40 0.42169614706481756 0.0025400228070100728
range, order, overlap on right, total error 9 64 0.42201768086159036 1.0846202297471972e-08
range, order, overlap on right, total error 12 96 0.4220176819274151 2.342228545156594e-14
right detector
 [[0.5       0.4220177]
 [0.4220177 0.5      ]]
right probability [0.9220177 0.5       0.0779823 0.5       0.9220177]
```

A half-space measurement has two physical outcomes, left and right. The two-by-two matrix is the detector restricted to our chosen states. It need not square to itself because cutting a wavefunction sharply at $z=0$ can create components outside that span. Q02 will distinguish this operation from projecting onto a chosen orbital.

## 6 · Watch probability move

Start at equal mixing, advance by half a period, then turn the mixing down to zero. The dashed line is the incoherent mixture with the same energy populations. Its density lacks the cross term. The left panel is a line sample in inverse cubic bohr. The right panel uses the three-dimensional integral.

```python
z = np.linspace(-5,5,501)
line = modes(np.column_stack([0*z,0*z,z]))

def wave_view(mixing,cycle):
    theta = np.deg2rad(mixing)
    a = two_state(theta,-2*np.pi*cycle)
    u = np.linspace(0,1,401)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax.plot(z,abs(line@a)**2,color=blue,label="Coherent")
    ax.plot(z,abs(line)**2@abs(a)**2,"--",color=gold,label="Mixture")
    ax.axvspan(0,5,color=blue,alpha=.06)
    ax.set(title="H₂⁺ along the bond",xlabel="z / bohr",ylabel="Density / bohr⁻³",xlim=(-5,5))
    ax.legend(frameon=False,fontsize=8)
    p = np.vdot(a,right@a).real
    bx.plot(u,.5+I*np.sin(theta)*np.cos(2*np.pi*u),color=blue)
    bx.axhline(.5,color=".6",ls=":")
    bx.scatter(cycle,p,color=red,zorder=3)
    bx.set(xlabel="Time / period",ylabel="Right probability",ylim=(-.03,1.03),
           title=f"Right {p:.3f}   ·   Left {1-p:.3f}")
    plt.show()

wave_view(90,.1)
```

![H₂⁺ wavefunction density along the bond and probability of finding the electron on the right](figures/Q01-wavefunctions-and-probability-1.png)

```python
display(widgets.interactive(wave_view,
    mixing=widgets.IntSlider(min=0,max=180,value=90,description="Mix (°)",continuous_update=False),
    cycle=widgets.FloatSlider(min=0,max=1,step=.01,value=.1,description="Period",continuous_update=False)))
```

## 7 · Worked checks and reading

**What happens after a quarter period?** The interference term vanishes. Position probabilities then match the mixture everywhere, but the coherent state subsequently moves to the opposite side. The mixture of stationary states remains unchanged.

**Reverse the odd orbital's sign.** To preserve the prepared state, change its coefficient's sign too. Both the off-diagonal detector element and the product of amplitudes change sign. Their contribution to $`P_R`$ survives. Flipping only the orbital while keeping equal positive coefficients prepares the opposite packet.

**Scope.** A stationary ground state does not start oscillating on its own. The initial preparation contains two energies. Nuclear motion, preparation by an actual pulse and coupling to other states are outside this calculation.

Read [MIT 8.04, lecture 5](https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/a512b3a45fd80afefa7640c366839191_MIT8_04S16_LecNotes5.pdf) and [lecture 6](https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2016/d87c768c4e1181fde8d4366112169719_MIT8_04S16_LecNotes6.pdf) alongside the time-dependent derivation. Inspect [PySCF's AO evaluation interface](https://pyscf.org/pyscf_api_docs/pyscf.gto.html) to trace the shape of `GTOval_sph`. Compare M07's static H₂⁺ spectrum with the period measured here.

[← M10](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q02 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md)
