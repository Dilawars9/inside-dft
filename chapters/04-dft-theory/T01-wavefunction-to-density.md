# T01 · From a correlated wavefunction to the density and dipole of LiH

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T01-wavefunction-to-density.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T01-wavefunction-to-density.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T01-wavefunction-to-density.ipynb)

[← P05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P05-foundations-of-dft.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T02 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T02-functional-derivatives.md)

**Can a wavefunction with 225 coefficients predict a measured quantity through a single three-dimensional field?** Start from the full configuration interaction (FCI) state of neutral LiH. Remove one electron in every possible way, form a density on a molecular grid and predict the signed dipole twice. Stretch the bond to see where the restricted Hartree–Fock (RHF) and correlated densities disagree.

Q10 introduced both reduced matrices. Here we construct only the first one by a different algorithm. We use real spatial orbitals, atomic units and the molecular axis pointing from Li to H. The coordinates in the input use ångström.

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

## 1 · Why a density can replace a many-electron integral

Let $`x=(\mathbf r,\sigma)`$, with integration over $x$ including a spin sum. For a normalized antisymmetric state define the local number operator and its expectation,

```math
\hat n(\mathbf r)=\sum_{i=1}^N\delta(\mathbf r-\mathbf r_i),\qquad
n(\mathbf r)=N\sum_\sigma\int|\Psi(\mathbf r\sigma,x_2,\ldots,x_N)|^2 dx_2\cdots dx_N.
```

Every electron gives the same integral because a permutation changes only the sign of the amplitude. Integrating over space restores the original normalization multiplied by $N$. Thus a random electron has probability density $n/N$. A small volume with integral 0.3 contains 0.3 electrons **on average**.

Insert the delta function into any multiplicative one-body potential. Interchanging the sum and integral gives

```math
\left\langle\sum_i v(\mathbf r_i)\right\rangle
=\int v(\mathbf r)n(\mathbf r)\,d^3r.
```

This covers electrostatic attraction and the electronic dipole. For kinetic energy the Laplacian acts on the wavefunction before the coordinates are identified. A diagonal in position space alone supplies no such operator contraction. T04 will change the question by minimizing over compatible states.

## 2 · Choose the orbital frame before reading the CI array

Use RHF to obtain orthonormal molecular orbitals (MOs) in a nonorthogonal atomic orbital (AO) basis. Write $`\phi_p=\sum_\mu\chi_\mu C_{\mu p}`$ and $`C^\dagger S C=I`$. The occupied RHF orbitals have occupation two. FCI allows every occupation pattern with two electrons of each spin. Six spatial orbitals give $`\binom62^2=225`$ determinants. The minimal basis makes the full calculation inspectable. It limits the flexibility of both treatments.

At large separation the starting guess matters. Try three initial densities with a second-order RHF solver and keep the lowest converged energy. This comparison can expose a high-energy ionic solution. It cannot certify global optimality. FCI in the complete six-orbital space is invariant under a rotation of the starting orbitals.

PySCF supplies the one- and two-electron integrals and solves the eigenproblem. We exclude the nuclear constant from that eigenproblem. No library density routine enters the following reduction.

```python
from pyscf import ao2mo, fci, dft
from scipy.special import erf

def state(R):
    mol = gto.M(atom=f"Li 0 0 0; H 0 0 {R}",unit="Angstrom",basis="sto-3g",verbose=0)
    trials = [scf.RHF(mol).newton().run(init_guess=guess,conv_tol=1e-12)
              for guess in ("minao","atom","1e")]
    mf = min((t for t in trials if t.converged),key=lambda t:t.e_tot)
    if R == 5.2:
        print("converged RHF energies", [t.e_tot for t in trials if t.converged])
    assert mf.converged
    C = mf.mo_coeff
    h = C.T@mf.get_hcore()@C
    eri = ao2mo.kernel(mol,C)
    e,ci = fci.direct_spin1.kernel(h,eri,len(C),mol.nelec,tol=1e-12,pspace_size=400)
    np.testing.assert_allclose(fci.spin_op.spin_square(ci,len(C),mol.nelec)[0],0,atol=1e-7)
    return mol,mf,C,ci,e+mol.energy_nuc()

mol,mf,C,ci,E = state(1.6)
print("AO, MO and CI shapes", C.shape,ci.shape)
print("RHF and FCI / Eh",mf.e_tot,E)
print("largest CI weights",np.sort(abs(ci.ravel())**2)[-5:][::-1])
```

```text
AO, MO and CI shapes (6, 6) (15, 15)
RHF and FCI / Eh -7.86186476980865 -7.8823243788834985
largest CI weights [0.9741622 0.0129871 0.0035484 0.0035484 0.0014933]
```

## 3 · Remove an electron and keep the sign

Define $`B_{Jp\sigma}=\langle J|a_{p\sigma}|\Psi\rangle`$, where $J$ enumerates residual $(N-1)$-electron states. Inserting a complete set gives

```math
D_{pq}=\sum_\sigma\langle a^\dagger_{q\sigma}a_{p\sigma}\rangle
=\sum_{\sigma J} B_{Jp\sigma} B_{Jq\sigma}^*.
```

The two possible residual spin populations are disjoint, so one dictionary of remaining strings can hold both. Each row is indexed by a bit pattern. In PySCF each spin list is ordered by increasing integer mask. Place all alpha bits below all beta bits. To remove spin orbital $k$, count occupied bits below $k$. These are the creators the annihilator must pass.

**Worked sign.** In a three-orbital alpha space the string `101` occupies 0 and 2. Removing 2 gives $`-|0\rangle`$ while removing 0 gives $`+|2\rangle`$. Two distinct parent determinants can leave the same hole state. Add their amplitudes with signs before contracting. Squaring the CI entries first destroys interference.

```python
def ci_one_body(ci, n, electrons):
    """Spin sum D[p,q] = <a†_q a_p> from alpha-by-beta CI coefficients."""
    from itertools import combinations
    def strings(k):
        return sorted(sum(1 << i for i in occ) for occ in combinations(range(n),k))
    na,nb = electrons
    if not (0 <= na <= n and 0 <= nb <= n):
        raise ValueError("Spin populations must fit the orbital space")
    alpha,beta = strings(na),strings(nb)
    C = np.asarray(ci)
    if C.shape != (len(alpha),len(beta)) or not np.isclose(np.vdot(C,C),1,rtol=0,atol=1e-9):
        raise ValueError("Use a normalized CI matrix in alpha-by-beta order")
    holes = {}
    for i,a in enumerate(alpha):
        for j,b in enumerate(beta):
            ket = a | (b << n)
            for k in range(2*n):
                bit = 1 << k
                if ket & bit:
                    sign = (-1)**(ket & (bit-1)).bit_count()
                    row = holes.setdefault(ket ^ bit,np.zeros(n,dtype=C.dtype))
                    row[k % n] += sign*C[i,j]
    if not holes:
        return np.zeros((n,n))
    B = np.stack(list(holes.values()))
    return B.T @ B.conj()

D = ci_one_body(ci,len(C),mol.nelec)
natural = np.linalg.eigvalsh(D)[::-1]
print("natural occupations",natural)
print("trace and closed-shell projector defect",np.trace(D),np.linalg.norm(D@D-2*D))
np.testing.assert_allclose(np.trace(D),4)
np.testing.assert_allclose(D,fci.direct_spin1.make_rdm1(ci,len(C),mol.nelec),atol=1e-12)
assert natural.min() >= -1e-10 and natural.max() <= 2+1e-10
```

```text
natural occupations [1.9999109 1.9543036 0.0426893 0.0015182 0.0015182 0.0000599]
trace and closed-shell projector defect 3.9999999999999996 0.1223740784115141
```

## 4 · Transform once, contract at every point

Expand the field operator $`\hat\psi_\sigma(\mathbf r)=\sum_p\phi_p(\mathbf r)a_{p\sigma}`$. Form its number expectation and substitute the AO expansion. With grid index $g$ and $`X_{g\mu}=\chi_\mu(\mathbf r_g)`$,

```math
n_g=\sum_{pq}\phi_p(\mathbf r_g)D_{pq}\phi_q^*(\mathbf r_g)
=\sum_{\mu\nu}X_{g\mu}P_{\mu\nu}X^*_{g\nu},\qquad P=CDC^\dagger.
```

There is no factor two left to insert. Spin has already been summed. The density has units of inverse bohr cubed. Because $`\int\chi_\nu^*\chi_\mu=S_{\nu\mu}`$, the charge is $`\mathrm{Tr}(PS)=\mathrm{Tr}(D)`$. The ordinary trace of $P$ usually gives a different answer.

For RHF the same formula reduces to $`2\sum_{i\in\mathrm{occ}}|\phi_i|^2`$. We will compute both forms and compare with a third route through natural orbitals.

```python
def density(X,P):
    return np.einsum("gi,gi->g",X@P,X.conj()).real

def quadrature(m,level=2):
    grid = dft.gen_grid.Grids(m)
    grid.level = level
    grid.build()
    return grid.coords,grid.weights,m.eval_gto("GTOval_sph",grid.coords)

S = mf.get_ovlp()
P = C@D@C.T
P0 = 2*C[:,:2]@C[:,:2].T
r,w,X = quadrature(mol)
n = density(X,P)
occ,U = np.linalg.eigh(D)
print("grid shape",X.shape,"Tr(P)",np.trace(P),"Tr(PS)",np.trace(P@S),"grid N",w@n)
np.testing.assert_allclose(n,abs(X@C@U)**2@occ,atol=2e-13)
np.testing.assert_allclose(density(X,P0),2*np.sum((X@C[:,:2])**2,axis=1),atol=2e-13)
np.testing.assert_allclose(n,dft.numint.eval_rho(mol,X,P),atol=2e-13)
np.testing.assert_allclose(w@n,4,atol=2e-5,rtol=0)
```

```text
grid shape (16224, 6) Tr(P) 3.38029243989754 Tr(PS) 4.000000000000002 grid N 4.000004019448774
```

## 5 · Predict the dipole without fitting atomic charges

The signed component along the bond is

```math
\mu_z=\sum_A Z_A R_{Az}-\int z\, n(\mathbf r)\,d^3r
=\sum_A Z_A R_{Az}-\mathrm{Tr}(P Z),\qquad Z_{\mu\nu}=\langle\chi_\mu|z|\chi_\nu\rangle .
```

The electron has negative charge. A negative result means the negative end points towards H in our frame. A shift of the origin by $b$ subtracts $`b(\sum_A Z_A-N)`$ from the dipole, so a neutral molecule provides an exact origin check. Shifting the AO operator requires $Z-bS$.

```python
def dipole(m,P,b=0.):
    z = m.intor("int1e_r",comp=3)[2]-b*m.intor("int1e_ovlp")
    return m.atom_charges()@(m.atom_coords()[:,2]-b)-np.trace(P@z)

mu = dipole(mol,P)
print("RHF and FCI dipoles / e bohr",dipole(mol,P0),mu)
for level in (0,1,2):
    xyz,wt,ao = quadrature(mol,level)
    rho = density(ao,P)
    estimate = mol.atom_charges()@mol.atom_coords()[:,2]-wt@(rho*xyz[:,2])
    print(level,"charge error",wt@rho-4,"dipole error",estimate-mu)
np.testing.assert_allclose(estimate,mu,atol=4e-5,rtol=0)
np.testing.assert_allclose(dipole(mol,P,7.),mu,atol=1e-12)
```

```text
RHF and FCI dipoles / e bohr -1.9115796482297238 -1.8174179502008156
0 charge error -0.0036019839090615235 dipole error 0.005936942839913861
1 charge error -2.6692389147431328e-05 dipole error 7.368797807938421e-05
2 charge error 4.019448773817658e-06 dipole error -1.0663827061385689e-05
```

## 6 · Where did the electrons move?

A bond line samples a set of zero volume. To measure net redistribution, integrate $`\Delta n=n_{\rm FCI}-n_{\rm RHF}`$ against a smooth left-half-space window $`W_b(z)=[1+\mathrm{erf}((b-z)/a)]/2`$ with $a=0.35$ bohr. The result is in electrons. It approaches zero at both ends by charge conservation. Smoothing reduces sensitivity to a surface crossing a discrete grid point. The partition depends on $a$ and $b$.

Predict the sign near the middle if correlation removes excess RHF density from H. Increase the bond length and compare the dipoles. Both calculations use the same orbital space at each geometry.

```python
def profile(R):
    m,hf,c,v,_ = state(R)
    p = c@ci_one_body(v,len(c),m.nelec)@c.T
    p0 = 2*c[:,:2]@c[:,:2].T
    zH = m.atom_coords()[1,2]
    z = np.linspace(-2,zH+2,241)
    ao = m.eval_gto("GTOval_sph",np.column_stack((0*z,0*z,z)))
    xyz,wt,A = quadrature(m)
    dq = wt*density(A,p-p0)
    assert abs(dq.sum()) < 2e-5
    transfer = np.array([dq@(.5+.5*erf((b-xyz[:,2])/.35)) for b in z])
    print(R,"Å, μ RHF / FCI",dipole(m,p0),dipole(m,p),"ΔN left",transfer[len(z)//2])
    return z,zH,density(ao,p0),density(ao,p),transfer

data = {R:profile(R) for R in [1.6,2.4,3.2,4.,5.2]}
```

```text
1.6 Å, μ RHF / FCI -1.9115796482297238 -1.8174179502008156 ΔN left 0.027383914885728902
2.4 Å, μ RHF / FCI -2.0313840199430597 -1.5357510421205358 ΔN left 0.09568455493651659
```

```text
3.2 Å, μ RHF / FCI -1.9600872424647733 -0.5419516445546568 ΔN left 0.1714935154841693
```

```text
4.0 Å, μ RHF / FCI -1.6228490720724977 -0.0993679852297209 ΔN left 0.13645766715500068
converged RHF energies [np.float64(-7.579552899936235), np.float64(-7.5795528999362425), np.float64(-7.395070911228505)]
5.2 Å, μ RHF / FCI -1.2790013120681731 -0.005452475194053008 ΔN left 0.09913423272301411
```

```python
def density_view(distance):
    z,H,rhf,full,q = data[distance]
    fig,ax = plt.subplots(1,3,figsize=(11,3.5),layout="constrained")
    ax[0].semilogy(z,rhf,color=gold,label="RHF",lw=2.5)
    ax[0].semilogy(z,full,color=blue,ls="--",label="FCI")
    ax[0].legend()
    ax[1].plot(z,full-rhf,color=red)
    ax[2].plot(z,q,color=blue)
    for a,title,unit in zip(ax,["LiH · %.1f Å"%distance,"FCI minus RHF","Change left of plane"],
                            ["n / bohr⁻³","Δn / bohr⁻³","ΔN / electrons"]):
        for b in (0,H): a.axvline(b,ls=":",color=".5")
        a.set(title=title,xlabel="Axial position / bohr",ylabel=unit)
    for a in ax[1:]: a.axhline(0,color=".5",lw=.7)
    plt.show()

density_view(3.2)
```

![LiH density, its change from RHF and accumulated electron transfer at a selected bond length](figures/T01-wavefunction-to-density-1.png)

```python
display(widgets.interactive(density_view,distance=widgets.SelectionSlider(
    options=list(data),value=3.2,description="LiH / Å",continuous_update=False)))
```

### Read the molecular result

At 1.6 Å the signed dipoles are about $-1.912$ and $-1.817$ in atomic units for RHF and FCI. At 3.2 Å they are about $-1.960$ and $-0.542$. The positive midpoint integral of roughly 0.171 electrons at 3.2 Å means the correlated state puts more weight on the Li side. The dipole change is about $+1.418$ in atomic units. Simply moving 0.171 electrons between two points separated by 3.2 Å would change the dipole by only about $0.171(3.2/0.5292)=1.03$. The remaining difference is a reminder that the first moment also resolves redistribution within each region.

At 5.2 Å inspect the starting-guess energies. In the saved run a high-energy RHF solution near $-7.395$ hartree coexists with a lower one near $-7.580$. Counting electrons cannot diagnose this problem. Both determinants have the right trace. The full CI dipole is already close to zero, consistent with neutral fragments in this basis.

## 7 · Audit the interpretation

**Would the same grid determine the FCI energy?** The nuclear attraction is a density integral. The electron repulsion needs pair information for a general state. Q10 constructs that information explicitly. T03 and T04 explain the extra ground-state conditions behind density functional theory.

**Double the occupations by mistake.** The nuclear dipole is unchanged but the electronic term doubles. The computed molecule would have charge $-4$ and the translated dipole would change by $4b$. A reasonable-looking density shape would survive this error.

**Reading and source tour.** Compare [Löwdin's density matrices](https://doi.org/10.1103/PhysRev.97.1474) with [PySCF's FCI density convention](https://pyscf.org/_modules/pyscf/fci/direct_spin1.html#make_rdm1). Follow [`make_rdm1` and `dip_moment` in Hartree–Fock](https://pyscf.org/_modules/pyscf/scf/hf.html), then [`eval_rho` in numerical integration](https://pyscf.org/_modules/pyscf/dft/numint.html). [Becke's molecular quadrature](https://doi.org/10.1063/1.454033) explains the partition of overlapping atom-centred grids.

[← P05](https://github.com/Dilawars9/inside-dft/blob/main/chapters/P05-foundations-of-dft.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [T02 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T02-functional-derivatives.md)
