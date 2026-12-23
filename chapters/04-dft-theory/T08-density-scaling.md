# T08 · Uniform coordinate scaling and exact constraints in water

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T08-density-scaling.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T08-density-scaling.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T08-density-scaling.ipynb)

[← T07](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T07-adiabatic-connection.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T09 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T09-derivative-discontinuity.md)

**Can you compress ten electrons without changing their number?** Scale the coordinates of an RHF water state. Rebuild the Gaussian basis and its integrals at three scales, then compare the predictions for kinetic energy, Coulomb repulsion, exact exchange, PBE exchange and PBE correlation.

This is a controlled transformation of a wavefunction. We never reoptimize the orbitals during scaling. An ordinary calculation at a shorter O–H distance would solve a different problem. Use M08 for gradients, T02 for the PBE exchange derivative and T07 for the coupling parameter.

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

## 1 · Derive the dilation and its Jacobian

For $`\gamma\gt0`$ scale all spatial coordinates about the origin while leaving spin unchanged,

```math
\Psi_\gamma(\mathbf r_1,\ldots,\mathbf r_N)=
\gamma^{3N/2}\Psi(\gamma\mathbf r_1,\ldots,\gamma\mathbf r_N).
```

The squared amplitude gains $`\gamma^{3N}`$ while the volume element loses that factor on changing variables to $`\mathbf u_i=\gamma\mathbf r_i`$. Integrating out $N-1$ positions leaves three powers in the one-body density.

```math
n_\gamma(\mathbf r)=\gamma^3 n(\gamma\mathbf r),\qquad
\nabla n_\gamma(\mathbf r)=\gamma^4\nabla n(\gamma\mathbf r),\qquad
\sigma_\gamma(\mathbf r)=\gamma^8\sigma(\gamma\mathbf r).
```

A point originally at $`\mathbf u`$ moves to $`\mathbf u/\gamma`$. Its new weight is $`w/\gamma^3`$. Compression by two gives eight times the density at the corresponding point. A second spatial moment such as $`\int r^2 n`$ decreases by four.

The reduced gradient $`s=|\nabla n|/[2(3\pi^2)^{1/3}n^{4/3}]`$ is invariant at corresponding points. The local radius $`r_s=(3/4\pi n)^{1/3}`$ shrinks by $`1/\gamma`$. This difference will matter for correlation.

## 2 · Build the reference water state and differentiate it

Use the same 6-31G frame as T05, with O at the origin. The restricted one-particle matrix is $`D=2C_o C_o^T`$. For AO row $`\chi`$ and its derivative $`\chi_k`$, symmetry gives $`n=\chi D\chi^T`$ and $`n_k=2\chi_k D\chi^T`$. The first factor of two is occupancy. The second comes from differentiating the two AO factors.

```python
from pyscf import dft
m = gto.M(atom="O 0 0 0; H .586527095487 .757209882569 0; H .586527095487 -.757209882569 0",
          unit="Angstrom",basis="6-31g",verbose=0)
mf = scf.RHF(m).run(conv_tol=1e-12)
assert mf.converged
occ = mf.mo_coeff[:,:5]
D = 2*occ@occ.T
grid = dft.gen_grid.Grids(m)
grid.level = 2
grid.build()
r,w = grid.coords,grid.weights

def evaluate(mol,coords):
    ao = dft.numint.eval_ao(mol,coords,deriv=1)
    values = np.einsum("gi,kgi->kg",ao[0]@D,ao)
    values[1:] *= 2.
    return values

rho = evaluate(m,r)
np.testing.assert_allclose(rho,dft.numint.eval_rho(m,dft.numint.eval_ao(m,r,deriv=1),
                                                   D,xctype="GGA"),atol=1e-10)
print("grid dimensions",rho.shape,"N",w@rho[0])
```

```text
grid dimensions (4, 21952) N 9.999998855241188
```

## 3 · Implement the transformation and disprove a shortcut

The function returns points, weights and four fields in the same row order. Pairing original and transformed points avoids spatial interpolation. Check the first two moments before computing an energy.

```python
def uniform_scale(points, weights, fields, gamma):
    """Scale a grid and its density and Cartesian derivatives in co-moving order."""
    xyz,w,r = map(np.asarray,(points,weights,fields))
    if gamma <= 0 or not np.isfinite(gamma):
        raise ValueError("Use a positive finite scale")
    if xyz.shape != (w.size,3) or w.ndim != 1 or r.shape != (4,w.size):
        raise ValueError("Use N×3 points, N weights and a 4×N density array")
    return xyz/gamma,w/gamma**3,r*np.array([gamma**3]+[gamma**4]*3)[:,None]

def moment(x,w,n):
    return (w*n)@np.sum(x*x,axis=1)

for gamma in (.5,1.,2.):
    rg,wg,ng = uniform_scale(r,w,rho,gamma)
    ratio = moment(rg,wg,ng[0])/moment(r,w,rho[0])
    print(gamma,"N",wg@ng[0],"second moment ratio",ratio,"old weights give",w@ng[0])
    np.testing.assert_allclose(wg@ng[0],w@rho[0],atol=1e-12)
    np.testing.assert_allclose(ratio,gamma**-2,atol=1e-12)
```

```text
0.5 N 9.999998855241188 second moment ratio 4.0 old weights give 1.2499998569051485
1.0 N 9.999998855241188 second moment ratio 1.0 old weights give 9.999998855241188
2.0 N 9.999998855241188 second moment ratio 0.25 old weights give 79.9999908419295
```

At $`\gamma=2`$ the wrong quadrature gives about 80 electrons. Rescaling that array back to ten on the old grid would just restore the original sampled field. The coordinate labels belong to the data.

## 4 · Construct the scaled molecule directly

For a primitive with angular degree $`\ell`$ the normalized radial prefactor scales as $`\alpha^{(2\ell+3)/4}`$. Replace $`\alpha`$ by $`\gamma^2\alpha`$ and its centre $`\mathbf A`$ by $`\mathbf A/\gamma`$. The polynomial at the new point loses $`\gamma^\ell`$ and the exponential is unchanged. The net factor is $`\gamma^{3/2}`$ for every AO. Overlaps are unchanged, so the same MO coefficient array now represents the transformed state. All primitives in a contraction must be scaled together.

This code assumes the ordinary nonrelativistic shells returned by PySCF for 6-31G. It preserves the contraction coefficients and shell order.

```python
def molecule_at(gamma):
    basis = {}
    for symbol in ("H","O"):
        basis[symbol] = [[l,*[[gamma**2*a,*coeff] for a,*coeff in primitives]]
                         for l,*primitives in gto.basis.load("6-31g",symbol)]
    atoms = [(m.atom_symbol(i),xyz/gamma) for i,xyz in enumerate(m.atom_coords())]
    return gto.M(atom=atoms,unit="Bohr",basis=basis,verbose=0)

S = mf.get_ovlp()
for gamma in (.5,1.,2.):
    mg = molecule_at(gamma)
    rg,wg,ng = uniform_scale(r,w,rho,gamma)
    direct = evaluate(mg,rg)
    print("γ",gamma,"largest field difference",abs(direct-ng).max())
    np.testing.assert_allclose(mg.intor("int1e_ovlp"),S,atol=2e-13)
    np.testing.assert_allclose(direct,ng,atol=2e-9,rtol=2e-10)
```

```text
γ 0.5 largest field difference 1.9895196601282805e-13
γ 1.0 largest field difference 0.0
γ 2.0 largest field difference 5.093170329928398e-11
```

## 5 · Verify the scaling powers in the integral engine

A Laplacian acting on a scaled orbital brings two factors of $`\gamma`$. A Coulomb denominator contains a single distance and contributes one factor. Thus $`T[\Psi_\gamma]=\gamma^2 T[\Psi]`$ and $`\langle W\rangle_{\Psi_\gamma}=\gamma\langle W\rangle_\Psi`$. For the one-determinant state, direct and exchange terms separately scale linearly. With the spin-summed matrix,

```math
E_H=\tfrac12\sum D_{\mu\nu}D_{\lambda\sigma}(\mu\nu|\lambda\sigma),\qquad
E_x=-\tfrac14\sum D_{\mu\lambda}D_{\nu\sigma}(\mu\nu|\lambda\sigma).
```

The quarter accounts for the two equal spin channels and the pair half. Electron–nucleus attraction and nuclear repulsion also scale linearly **when the nuclei move with the dilation**. No such simple law holds for attraction to a fixed multicentre geometry.

```python
def components(mol):
    g = mol.intor("int2e",aosym="s1")
    T = np.trace(D@mol.intor("int1e_kin"))
    V = np.trace(D@mol.intor("int1e_nuc"))
    J = .5*np.einsum("ij,kl,ijkl",D,D,g)
    Ex = -.25*np.einsum("ik,jl,ijkl",D,D,g)
    return np.array([T,V,J,Ex,mol.energy_nuc()])

ref = components(m)
print("T, attraction, Hartree, exchange and nuclei / Eh",ref)
np.testing.assert_allclose(ref.sum(),mf.e_tot,atol=2e-9,rtol=0)
for gamma in (.5,1.5,2.):
    ratios = components(molecule_at(gamma))/ref
    print(gamma,ratios)
    np.testing.assert_allclose(ratios,[gamma**2]+[gamma]*4,rtol=2e-12)
```

```text
T, attraction, Hartree, exchange and nuclei / Eh [  75.9942314 -198.9638796   46.7487107   -8.9523399    9.189304 ]
0.5 [0.25 0.5  0.5  0.5  0.5 ]
1.5 [2.25 1.5  1.5  1.5  1.5 ]
2.0 [4. 2. 2. 2. 2.]
```

## 6 · Establish the correlation constraint

A density-constrained search admits a one-to-one scaling of trial states. Factoring out the kinetic power and using T07 gives

```math
F_\lambda[n_\gamma]=\gamma^2 F_{\lambda/\gamma}[n],\qquad
E_c[n_\gamma]=\gamma^2 E_c^{1/\gamma}[n].
```

Here $`E_c^\lambda=F_\lambda-T_s-\lambda(E_H+E_x)`$. The identity follows because $`T_s`$ scales quadratically and $`E_H+E_x`$ scales linearly. The superscript is a coupling strength. At $`\gamma\ge1`$ concavity of $`E_c^\lambda`$ and $`E_c^0=0`$ imply $`E_c[n_\gamma]\ge\gamma E_c[n]`$. For $`0\lt\gamma\le1`$ the inequality reverses, assuming the search exists beyond unit coupling.

Differentiating at one gives $`dE_c[n_\gamma]/d\gamma|_1=2E_c-U_c=E_c+T_c`$. An approximate functional's slope gives a corresponding estimate. We have no exact interacting water state here against which to identify its kinetic correlation.

For PBE exchange the volume energy is $`-C_x n^{4/3}F(s^2)`$. The enhancement stays fixed. Four powers from density minus three from the volume give linear scaling. Correlation depends separately on the density scale. Test the inequalities numerically for this family, keeping a common set of physically significant points.

```python
def pbe_x_partials(rho, sigma):
    """Spin-unpolarized PBE exchange per volume and partials at positive density."""
    r,s = np.broadcast_arrays(np.asarray(rho,float),np.asarray(sigma,float))
    if not np.all((r > 0) & (s >= 0) & np.isfinite(r) & np.isfinite(s)):
        raise ValueError("Require positive density and nonnegative gradient square")
    cx = .75*(3/np.pi)**(1/3)
    mu,k = .2195149727645171,.804
    b = 1/(4*(3*np.pi**2)**(2/3))
    u = b*s/r**(8/3)
    t = 1+mu*u/k
    F = 1+k-k/t
    dF = mu/t**2
    f = -cx*r**(4/3)*F
    fr = -cx*r**(1/3)*(4*F-8*u*dF)/3
    fs = -cx*b*r**(-4/3)*dF
    return f,fr,fs

mask = rho[0] > 1e-9
def semilocal(gamma):
    _,wg,ng = uniform_scale(r,w,rho,gamma)
    fields = ng[:,mask]
    n = fields[0]
    f = pbe_x_partials(n,(fields[1:]**2).sum(axis=0))[0]
    ex = dft.libxc.eval_xc("GGA_X_PBE",fields,deriv=0)[0]
    ec = dft.libxc.eval_xc("GGA_C_PBE",fields,deriv=0)[0]
    np.testing.assert_allclose(f,n*ex,atol=2e-12,rtol=2e-10)
    return np.array([wg[mask]@f,(wg[mask]*n)@ec])

scales = np.round(np.linspace(.5,2.,31),2)
ex,ec = np.array([semilocal(g) for g in scales]).T
x0,c0 = semilocal(1.)
np.testing.assert_allclose(ex,scales*x0,atol=1e-9,rtol=0)
print("scale    exchange     correlation     Ec(γ)−γ Ec(1)")
for g,x,c in zip(scales[::10],ex[::10],ec[::10]):
    print(f"{g:.2f}    {x:.7f}   {c:.7f}    {c-g*c0:+.7f}")
assert np.min((scales-1)*(ec-scales*c0)) > -1e-9
for d in (.01,.001,.0001):
    slope = (semilocal(1+d)[1]-semilocal(1-d)[1])/(2*d)
    print("step",d,"PBE estimate of Tc",slope-c0)
```

```text
scale    exchange     correlation     Ec(γ)−γ Ec(1)
0.50    -4.4673174   -0.2848842    -0.1204484
1.00    -8.9346348   -0.3288717    +0.0000000
1.50    -13.4019522   -0.3491834    +0.1441241
2.00    -17.8692696   -0.3610446    +0.2966987
step 0.01 PBE estimate of Tc 0.27358853437577835
step 0.001 PBE estimate of Tc 0.27359153802592917
step 0.0001 PBE estimate of Tc 0.27359156806068163
```

### Read the signed scaling test

At $`\gamma=2`$, linear scaling predicts exchange of about $-17.86927$ hartree. Correlation would reach $-0.65774$ hartree if it obeyed the same linear rule. The computed PBE value is only $-0.36104$ hartree. Its difference from the linear prediction is positive, as the compression inequality requires. Expansion to $`\gamma=0.5`$ changes the sign of that difference.

The decreasing steps in the derivative calculation give an effective correlation kinetic contribution near 0.27359 hartree. The exchange analogue would vanish because the derivative of $`\gamma E_x[n]`$ at one equals $`E_x[n]`$. This provides a useful calibration before differentiating a more complicated functional.

## 7 · Compress and expand the same density

For the left panel, evaluate a line through O and the first H. Every sample moves to its own scaled coordinate. The right panel divides each energy by its own unscaled value. Since both reference energies are negative, an upward shift of an energy produces a **smaller** ratio. Read the signed differences printed above to avoid reversing the inequality.

```python
d = np.linspace(-1.,5.,451)
axis = m.atom_coords()[1]
line = evaluate(m,d[:,None]*axis/np.linalg.norm(axis))[0]
def scaling_view(gamma):
    j = np.argmin(abs(scales-gamma))
    fig,(l,rp) = plt.subplots(1,2,figsize=(10,3.6),layout="constrained")
    l.semilogy(d,line,"--",color=gold,label="Original")
    l.semilogy(d/gamma,gamma**3*line,color=blue,label="Scaled")
    l.set(title=f"Water · γ = {gamma:.2f}",xlabel="Distance along O–H / bohr",ylabel="Density / bohr⁻³")
    rp.plot(scales,ex/x0,color=blue,label="PBE exchange")
    rp.plot(scales,ec/c0,color=red,label="PBE correlation")
    rp.scatter([gamma]*2,[ex[j]/x0,ec[j]/c0],color=[blue,red],zorder=3)
    rp.set(title="Relative energies",xlabel="Scale γ",ylabel="E(γ) / E(1)")
    for a in (l,rp): a.legend(fontsize=8)
    plt.show()

scaling_view(1.5)
```

![Coordinate-scaled water density and exchange and correlation energies under compression](figures/T08-density-scaling-1.png)

```python
display(widgets.interactive(scaling_view,gamma=widgets.SelectionSlider(
    options=list(scales),value=1.5,description="Scale γ",continuous_update=False)))
```

## 8 · Worked checks

**Scale by two and back by one half.** Every transformed quantity returns to the original value. If the electrons return but the gradients do not, inspect the fourth power from the spatial chain rule. A calculation of local exchange alone will miss this bug.

**Can we infer a molecular virial theorem by setting the derivative to zero?** Our family moves the nuclei and changes the Gaussian basis. RHF stationarity in a fixed orbital space does not guarantee stationarity along this path. Even with complete orbitals the nuclear force terms must be accounted for.

**Reading and source tour.** See [Levy and Perdew on scaling and virial identities](https://doi.org/10.1103/PhysRevA.32.2010) and [Perdew, Burke and Ernzerhof](https://doi.org/10.1103/PhysRevLett.77.3865). Inspect the [basis and integral routines](https://pyscf.org/_modules/pyscf/gto/mole.html), [AO derivative evaluation](https://pyscf.org/_modules/pyscf/dft/numint.html) and [Libxc interface](https://pyscf.org/_modules/pyscf/dft/libxc.html#eval_xc).

[← T07](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T07-adiabatic-connection.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T09 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T09-derivative-discontinuity.md)
