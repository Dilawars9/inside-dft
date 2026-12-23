# Q03 · Operators, measurements and uncertainty in H₂⁺

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q03-operators-and-observables.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q03-operators-and-observables.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q03-operators-and-observables.ipynb)

[← Q02](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q04 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q04-schrodinger-equation.md)

**Can a calculation reproduce the mean position exactly while missing much of its uncertainty?** Use the electron in H₂⁺ to separate an operator, its finite matrix and a measurement. Reconstruct kinetic and potential energies, form energy and position distributions, and use a weak external perturbation to check the transition matrix elements.

Bring Q01's amplitudes, Q02's projectors and M04's operator integrals. All quantities use atomic units. The protons stay at $`z=\pm1`$ bohr. We work in a finite one-electron space and identify where its predictions differ from exact operator identities.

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

## 1 · Outcomes, amplitudes and expectations

An observable is represented by a self-adjoint operator on its domain. In finite dimensions its matrix in an orthonormal basis is Hermitian and has an orthonormal eigenbasis. Suppose the eigenstates are $`|a_k\rangle`$ and $`|\psi\rangle=\sum_k b_k|a_k\rangle`$. A measurement returns the value $`a_k`$ with probability $`|b_k|^2`$ for a nondegenerate level. For repeated eigenvalues, sum the probabilities within the eigenspace.

```math
\langle A\rangle=\sum_k |b_k|^2a_k,
\qquad
(\Delta A)^2=\sum_k |b_k|^2(a_k-\langle A\rangle)^2
=\langle A^2\rangle-\langle A\rangle^2.
```

Expand the square and use $`\sum |b_k|^2=1`$ to obtain the last expression. The centred form is more accurate when two large moments nearly cancel. The standard deviation describes variation between ideal measurements on equally prepared systems. A mean can lie between two outcomes and never appear in a single measurement.

```python
def spectral_moments(values, amplitudes):
    """Mean and standard deviation of a normalized discrete measurement."""
    x = np.asarray(values, float)
    p = np.abs(np.asarray(amplitudes))**2
    if x.ndim != 1 or x.shape != p.shape or not np.isclose(p.sum(),1,rtol=0,atol=1e-10):
        raise ValueError("Give one normalized amplitude per outcome")
    mean = p @ x
    return mean, np.sqrt(p @ (x-mean)**2)

from scipy.linalg import eigh
def system(basis):
    mol = gto.M(atom="H 0 0 -1; H 0 0 1",unit="Bohr",basis=basis,
                charge=1,spin=1,verbose=0)
    S = mol.intor("int1e_ovlp")
    T = mol.intor("int1e_kin")
    V = mol.intor("int1e_nuc")
    e,C = eigh(T+V,S)
    Z = mol.intor("int1e_r",comp=3)[2]
    Z2 = mol.intor("int1e_rr",comp=9).reshape(3,3,len(S),len(S))[2,2]
    if C[:,0]@Z@C[:,1] < 0:
        C[:,1] *= -1
    return mol,S,T,V,e,C,Z,Z2

mol,S,T,V,e,C,Z,Z2 = system("cc-pvdz")
H = T+V
E = e+mol.energy_nuc()
print("lowest two total energies / Eh",E[:2])
print("energy mean and spread",spectral_moments(E[:2],np.array([1.,1j])/np.sqrt(2)))
```

```text
lowest two total energies / Eh [-0.6002647 -0.1645921]
energy mean and spread (np.float64(-0.3824283694896959), np.float64(0.2178362971979295))
```

## 2 · Evaluate the Hamiltonian term by term

In Cartesian coordinates the kinetic operator is $`-\nabla^2/2`$. Electron–nucleus attraction multiplies a spatial function by $`-1/r_A-1/r_B`$. The proton repulsion is the constant $1/R$. A constant operator contributes $S/R$ to the AO integral matrix because its matrix element is a constant times an overlap.

For a normalized coefficient vector $c$, the total energy is $`c^\dagger T c+c^\dagger V c+1/R`$. The weights $`|b_k|^2`$ can be recovered by the contraction $`C^\dagger S c`$. The extra $S$ in the latter expression performs the inner product. The operator matrices already contain their integrals.

```python
def mean(c,A):
    return np.vdot(c,A@c).real

a = np.array([np.sqrt(.7),1j*np.sqrt(.3)])
c = C[:,:2]@a
np.testing.assert_allclose(C[:,:2].T@S@c,a,atol=1e-13)
kin,pot = mean(c,T),mean(c,V)
muE,sdE = spectral_moments(E[:2],a)
print("kinetic, attraction, repulsion / Eh",kin,pot,mol.energy_nuc())
print("total mean and standard deviation / Eh",muE,sdE)
np.testing.assert_allclose(kin+pot+mol.energy_nuc(),muE,atol=1e-12)
np.testing.assert_allclose(mean(c,H+S*mol.energy_nuc()),muE,atol=1e-12)
```

```text
kinetic, attraction, repulsion / Eh 0.6664403749175789 -1.636003263286446 0.5
total mean and standard deviation / Eh -0.4695628883688678 0.19965026420368173
```

### A second kinetic energy calculation

For orbitals vanishing at infinity integrate by parts in x, y and z. The surface term vanishes. This gives a positive expression using only first derivatives.

```math
-\frac12\int\psi^*\nabla^2\psi\,d^3r
=\frac12\sum_{k=x,y,z}\int |\partial_k\psi|^2\,d^3r.
```

On the same grid directly integrate the attractive potential against the density. The integrand has singular factors at the nuclei. Use the atom-centred quadrature points and check their distances before division. Compare with the analytic Gaussian integrals rather than assuming exact agreement.

```python
from pyscf import dft
grid = dft.gen_grid.Grids(mol)
grid.level = 4
grid.build()
ao = dft.numint.eval_ao(mol,grid.coords,deriv=1)
psi = ao[0]@c
derivatives = ao[1:4]@c
dist = np.linalg.norm(grid.coords[:,None,:]-mol.atom_coords()[None,:,:],axis=2)
assert dist.min() > 0
attraction = -(1/dist)@mol.atom_charges()
kin_grid = .5*grid.weights@(abs(derivatives)**2).sum(axis=0)
pot_grid = grid.weights@(attraction*abs(psi)**2)
print("grid minus integral matrix / Eh",kin_grid-kin,pot_grid-pot)
np.testing.assert_allclose([kin_grid,pot_grid],[kin,pot],rtol=0,atol=2e-5)
```

```text
grid minus integral matrix / Eh -3.937163928213749e-09 -1.098451107850451e-09
```

## 3 · What does multiplying two operator matrices compute?

In an orthonormal complete basis, inserting the identity between two operators gives a matrix product. In a finite nonorthogonal basis the available resolution is $`P=X S^{-1}X^\dagger`$ from Q02. The product of the two finite position operators, written as an AO integral matrix, is $Z S^{-1}Z$. It represents $`\hat z P\hat z`$. Direct integration of the square gives $`Z^{(2)}_{\mu\nu}=\langle\chi_\mu|\hat z^2|\chi_\nu\rangle`$. The difference is measurable.

```math
\begin{aligned}
c^\dagger(Z^{(2)}-ZS^{-1}Z)c
&=\langle\psi|\hat z(1-P)\hat z|\psi\rangle\\[0pt]
&=\|(1-P)\hat z|\psi\rangle\|^2\ge0.
\end{aligned}
```

The last equality uses $(1-P)^2=1-P$ and Hermiticity. Applying position can push a function outside the AO span. Squaring a finite matrix discards that component. The first moment is unchanged because the bra and ket already lie in the span. Therefore the difference above is also the missing **variance**.

```python
def position_check(basis):
    m,s,t,v,eps,coeff,z,z2 = system(basis)
    ground = coeff[:,0]
    projected = z@np.linalg.solve(s,z)
    first = mean(ground,z)
    physical = mean(ground,z2)-first**2
    truncated = mean(ground,projected)-first**2
    # Diagonalize projected position and reconstruct its discrete statistics.
    positions,U = eigh(z,s)
    probs_amp = U.T@s@ground
    avg,std = spectral_moments(positions,probs_amp)
    np.testing.assert_allclose([avg,std**2],[first,truncated],atol=1e-10)
    assert np.linalg.eigvalsh(z2-projected).min() > -1e-9
    return first,physical,truncated,physical-truncated

print("basis          <z>       variance     projected     missing / bohr²")
for label in ["sto-3g","cc-pvdz","cc-pvtz","aug-cc-pvdz"]:
    print(f"{label:12s}",*(f"{x:12.7f}" for x in position_check(label)))
```

```text
basis          <z>       variance     projected     missing / bohr²
sto-3g          0.0000000    1.4471176    1.2725288    0.1745888
cc-pvdz         0.0000000    1.1879894    1.1846335    0.0033559
cc-pvtz        -0.0000000    1.1208947    1.1206721    0.0002226
aug-cc-pvdz     0.0000000    1.1161484    1.1126490    0.0034993
```

The mean vanishes by inversion symmetry in every basis. The ground orbital itself changes between basis families, so the missing variance is a diagnostic at each basis. It need not decrease monotonically for arbitrary basis changes. The discrete position eigenvalues belong to the compressed operator. An actual position detector has continuous outcomes.

## 4 · Check uncertainty with a complex state

For Hermitian operators define $`u=(A-\langle A\rangle)|\psi\rangle`$ and $`v=(B-\langle B\rangle)|\psi\rangle`$. Cauchy–Schwarz bounds the magnitude of the inner product by the product of the lengths. Its imaginary part is $`\langle[A,B]\rangle/(2i)`$, giving

```math
\Delta A\,\Delta B\ \ge\ \frac12|\langle AB-BA\rangle|.
```

Use the full orthonormal MO frame of our finite calculation. The energy operator is diagonal and the compressed position operator is $`C^\dagger ZC`$. Their commutator has element $`(E_i-E_j)Z^{\rm MO}_{ij}`$. Choose an imaginary relative phase to make its expectation nonzero. Both variances in this test refer to the **same finite model**.

```python
Zmo = C.T@Z@C
state = C.T@S@c
comm = (E[:,None]-E[None,:])*Zmo
mean_z = mean(state,Zmo)
sd_z = np.linalg.norm(Zmo@state-mean_z*state)
bound = .5*abs(np.vdot(state,comm@state))
print("ΔE Δz, lower bound / Eh bohr",sdE*sd_z,bound)
assert sdE*sd_z+1e-12 >= bound > 1e-3
np.testing.assert_allclose(comm.conj().T,-comm,atol=1e-12)
```

```text
ΔE Δz, lower bound / Eh bohr 0.25024551975376663 0.21666147066269115
```

If the coefficients were all real here, a real antisymmetric commutator would have zero expectation. That weak bound would say little about either individual spread. A commutator expectation of zero in one state does not imply the two operators commute.

## 5 · A response experiment with no response library

Perturb the electronic Hamiltonian by $`+\lambda\hat z`$. At the midpoint origin the two proton contributions to a uniform field cancel. Differentiate the normalized eigenvalue equation at zero field. Multiplication by the ground-state bra gives $`E_0'=\langle0|\hat z|0\rangle`$. Projection onto an excited eigenvector yields $`\langle k|0'\rangle=Z_{k0}/(E_0-E_k)`$ for $`k\ne0`$. Differentiating the first derivative once more gives

```math
E_0''(0)=2\sum_{k>0}\frac{|Z_{k0}|^2}{E_0-E_k}.
```

The negative curvature gives the static axial polarizability in this finite one-electron model. All virtual directions of the chosen basis enter the sum. Compare it with differences of three freshly diagonalized energies. The constant nuclear term cancels.

```python
def lowest(field):
    return eigh(H+field*Z,S,eigvals_only=True)[0]

pieces = 2*abs(Zmo[1:,0])**2/(e[1:]-e[0])
print("first root and total axial response / atomic units",pieces[0],pieces.sum())
for step in [1e-2,1e-3,1e-4]:
    alpha = -(lowest(step)-2*lowest(0)+lowest(-step))/step**2
    print(step,alpha,"error",abs(alpha-pieces.sum()))
np.testing.assert_allclose(alpha,pieces.sum(),atol=5e-6,rtol=1e-6)
```

```text
first root and total axial response / atomic units 5.406215443026894 5.411607062680881
0.01 5.409683582229263 error 0.0019234804516177206
0.001 5.411587810311147 error 1.9252369733990804e-05
0.0001 5.411606873728658 error 1.8895222275716606e-07
```

## 6 · Keep the energy histogram fixed and move the wavefunction

The population slider sets the probability of measuring the upper of the two prepared energies. The phase slider leaves both bars fixed. The right panel draws the bond-axis density. The shaded interval uses the mean and the standard deviation from the full $z^2$ integral in this state. It represents one standard deviation along z, without assuming any particular enclosed probability.

```python
zline = np.linspace(-5,5,501)
Fline = mol.eval_gto("GTOval_sph",np.column_stack([0*zline,0*zline,zline]))@C[:,:2]

def observable_view(upper,phase):
    a = np.array([np.sqrt(1-upper),np.exp(1j*np.deg2rad(phase))*np.sqrt(upper)])
    orbital = C[:,:2]@a
    avg,std = spectral_moments(E[:2],a)
    center = mean(orbital,Z)
    width = np.sqrt(mean(orbital,Z2)-center**2)
    fig,(ax,bx) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    ax.bar(E[:2],abs(a)**2,width=.065,color=[blue,red])
    ax.axvline(avg,color=gold,ls="--",label="Mean")
    ax.set(xlabel="Total energy / Eh",ylabel="Probability",ylim=(0,1.08),title=f"Energy spread {std:.3f} Eh")
    ax.legend(frameon=False,loc="upper center")
    bx.axvspan(center-width,center+width,color=blue,alpha=.12)
    bx.axvline(center,color=gold,ls="--")
    bx.plot(zline,abs(Fline@a)**2,color=blue)
    bx.set(xlabel="z / bohr",ylabel="Density / bohr⁻³",title=f"Mean z {center:.2f}   ·   spread {width:.2f} bohr")
    plt.show()

observable_view(.3,45)
```

![Energy outcomes and the spread of the H₂⁺ position distribution](figures/Q03-operators-and-observables-1.png)

```python
display(widgets.interactive(observable_view,
    upper=widgets.FloatSlider(min=0,max=1,step=.05,value=.3,description="Upper",continuous_update=False),
    phase=widgets.IntSlider(min=0,max=360,step=5,value=45,description="Phase (°)",continuous_update=False)))
```

## 7 · Worked check and source tour

**Reconstruct the missing variance directly.** Solve for the best in-basis approximation to $`z\psi`$, subtract the two functions at each grid point, and integrate the squared residual. Use the original coherent superposition from section 2.

```python
projection = np.linalg.solve(S,Z@c)
residual = grid.coords[:,2]*psi-ao[0]@projection
missing = grid.weights@abs(residual)**2
prediction = mean(c,Z2)-mean(projection,S)
print("quadrature and matrix prediction / bohr²",missing,prediction)
np.testing.assert_allclose(missing,prediction,atol=2e-6)
```

```text
quadrature and matrix prediction / bohr² 0.256026675927855 0.2560266759138452
```

**What happens at an endpoint of the population slider?** A stationary state has zero energy spread within this model. Its position spread remains finite. The energy–position bound then vanishes.

Consult [MIT 8.04 lecture notes](https://ocw.mit.edu/courses/8-04-quantum-physics-i-spring-2013/pages/lecture-notes/) for observables and uncertainty. Search the [PySCF integral interface](https://pyscf.org/_modules/pyscf/gto/moleintor.html) for `int1e_kin`, `int1e_r` and `int1e_rr`. Compare the electronic Hamiltonian with [PySCF's SCF driver](https://pyscf.org/contributor/scf_developer.html). Chapter 07 extends the response question to a density-dependent potential.

[← Q02](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/quantum/__init__.py) · [Q04 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-quantum-mechanics/Q04-schrodinger-equation.md)
