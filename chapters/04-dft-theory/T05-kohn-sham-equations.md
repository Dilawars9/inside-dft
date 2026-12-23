# T05 · From Kohn–Sham stationarity to a working molecular solver

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T05-kohn-sham-equations.ipynb) · [Full Markdown](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T05-kohn-sham-equations.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T05-kohn-sham-equations.ipynb)

[← T04](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T04-levy-lieb-search.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md)

**Can we start with a density functional and end with a converged molecular energy without calling a Kohn–Sham driver?** Derive the restricted equations and implement a solver for water. Write local exchange and Perdew–Wang correlation, their density derivatives, the Hartree contraction, matrix diagonalization and the iteration. PySCF supplies Gaussian integrals, AO values and quadrature. We call its RKS driver only after our calculation as a check.

Use P04 for SCF, T02 for first variations and T04 for the interacting search. We use a closed-shell singlet, real orbitals, a fixed molecular geometry, atomic units and a local density approximation (LDA). The method uses the **modified PW92 constants** selected by `LDA_C_PW_MOD`.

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

## 1 · Separate an unknown kinetic contribution

For the densities under consideration assume a noninteracting description by doubly occupied orthonormal orbitals. Let $`T_s`$ minimize the kinetic energy of the auxiliary system at fixed density. With $`n=2\sum_i|\phi_i|^2`$ and $`t=-\nabla^2/2`$ the minimizing determinant gives $`T_s=2\sum_i\langle\phi_i|t|\phi_i\rangle`$. Define

```math
\begin{aligned}
E_H[n]&=\frac12\iint\frac{n(\mathbf r)n(\mathbf r')}{|\mathbf r-\mathbf r'|}\,d^3r\,d^3r',\\[0pt]
E_{xc}[n]&=F[n]-T_s[n]-E_H[n],\\[0pt]
E&=T_s+\int v_{\rm ext}n+E_H+E_{xc}+E_{NN}.
\end{aligned}
```

The residual includes the difference between interacting and auxiliary kinetic energies. Only the density must be shared with the interacting ground state in the exact construction. Neither the full wavefunction nor its off-diagonal one-particle matrix has to agree. Degenerate auxiliary systems can require an ensemble treatment beyond our occupied-orbital implementation.

Varying the first and second density factors in $`E_H`$ gives equal integrals after relabelling the coordinates. The two contributions cancel the factor of one half, yielding $`v_H(\mathbf r)=\int n(\mathbf r')/|\mathbf r-\mathbf r'|\,d^3r'`$.

## 2 · Enforce orthonormality and obtain canonical orbitals

Introduce a Hermitian multiplier matrix and write

```math
\mathcal L=E-2\sum_{ij}\Lambda_{ji}(\langle\phi_i|\phi_j\rangle-\delta_{ij}).
```

Vary the conjugate orbital independently. Its density variation is $`2\delta\phi_i^*\phi_i`$. Integration by parts moves the kinetic derivative onto $`\phi_i`$ for vanishing surface terms. Collecting the coefficient of each $`\delta\phi_i^*`$ and dividing by two gives

```math
\left[t+v_{\rm ext}+v_H+v_{xc}\right]\phi_i
=\sum_j \phi_j\Lambda_{ji},\qquad v_{xc}=\delta E_{xc}/\delta n.
```

Unitary rotation among equally occupied orbitals preserves the density and the trace of the kinetic matrix. Diagonalizing $`\Lambda`$ therefore gives canonical equations. Insert $`\phi_i=\sum_\nu\chi_\nu C_{\nu i}`$ and project on $`\chi_\mu`$. The equations become

```math
FC=SC\varepsilon,\quad C^\dagger SC=I,\quad
P=2C_o C_o^\dagger,\quad F=h+J[P]+V_{xc}[P].
```

Here $`C_o`$ contains occupied columns and $h$ includes electron–nucleus attraction. $F$ depends on its own occupied space, which makes the eigenproblem nonlinear.

## 3 · Derive every local ingredient

Write $`E_{xc}=\int n(\epsilon_x+\epsilon_c)`$. For any local energy per particle the derivative is $`\epsilon+n\,d\epsilon/dn`$. Exchange has $`\epsilon_x=-3(3n/\pi)^{1/3}/4`$, hence $`v_x=4\epsilon_x/3`$.

For unpolarized PW92 introduce the radius containing one electron in a uniform gas, $`4\pi r_s^3 n/3=1`$, and $`x=\sqrt{r_s}`$. Then $`n\,dx/dn=-x/6`$. The correlation parameterization uses

```math
P(x)=b x+c x^2+d x^3+e x^4,\quad
L(x)=\ln\left(1+\frac1{2aP(x)}\right),\quad
\epsilon_c=-2a(1+\alpha x^2)L.
```

In this section $P(x)$ is a polynomial. The AO density matrix outside this section has no scalar argument. Differentiate the logarithm as $`\ln(1+2aP)-\ln(2aP)`$. The two terms share the same derivative of the polynomial.

```math
L'=-\frac{P'}{P(1+2aP)},\quad
\epsilon_c'=-2a[2\alpha x L+(1+\alpha x^2)L'],\quad
v_c=\epsilon_c-\frac{x}{6}\epsilon_c'.
```

Evaluate the logarithm with `log1p` for a small argument. Before building any matrices check the derivative of the **volume** energy with relative density steps.

```python
def lda_pw92(rho):
    """Unpolarized LDA_X + LDA_C_PW_MOD per electron and local potential."""
    n = np.asarray(rho,float)
    if not np.all((n > 0) & np.isfinite(n)):
        raise ValueError("Evaluate at positive finite densities")
    ex = -.75*(3*n/np.pi)**(1/3)
    a,alpha = .0310907,.21370
    b,c,d,e = 7.5957,3.5876,1.6382,.49294
    x = (3/(4*np.pi*n))**(1/6)
    P = x*(b+x*(c+x*(d+x*e)))
    dP = b+x*(2*c+x*(3*d+4*e*x))
    L = np.log1p(1/(2*a*P))
    dL = -dP/(P*(1+2*a*P))
    ec = -2*a*(1+alpha*x*x)*L
    dec = -2*a*(2*alpha*x*L+(1+alpha*x*x)*dL)
    return ex+ec,4*ex/3+ec-x*dec/6

samples = np.logspace(-8,2,41)
eps,pot = lda_pw92(samples)
def volume(n):
    return n*lda_pw92(n)[0]
step = 1e-5*samples
fd = (volume(samples+step)-volume(samples-step))/(2*step)
print("maximum local derivative discrepancy",abs(fd-pot).max())
np.testing.assert_allclose(pot,fd,rtol=2e-9)
```

```text
maximum local derivative discrepancy 8.258016492845854e-11
```

## 4 · Build the molecular arrays

Reuse T02's water frame and 6-31G basis. The fixed level-1 grid is a cost choice for exploring multiple iterations. Independently check the molecular charge on the grid and in the AO metric. The four-index integral tensor is stored explicitly for teaching. At $m$ AOs it needs $8m^4$ bytes in double precision. Production calculations usually avoid keeping this full array.

```python
from pyscf import dft
m = gto.M(atom="O 0 0 0; H .586527095487 .757209882569 0; H .586527095487 -.757209882569 0",
          basis="6-31g",unit="Angstrom",verbose=0)
S = m.intor("int1e_ovlp")
h = m.intor("int1e_kin")+m.intor("int1e_nuc")
eri = m.intor("int2e",aosym="s1")
nocc = m.nelectron//2
enn = m.energy_nuc()
grid = dft.gen_grid.Grids(m)
grid.level = 1
grid.build()
ao = m.eval_gto("GTOval_sph",grid.coords)
w = grid.weights
s,U = np.linalg.eigh(S)
assert s.min() > 1e-9*s.max()
X = (U/np.sqrt(s))@U.T
print("AO, ERI, grid shapes",S.shape,eri.shape,ao.shape)

def occupy(F):
    e,Y = np.linalg.eigh(X.T@F@X)
    C = X@Y
    return e,C,2*C[:,:nocc]@C[:,:nocc].T

_,_,core = occupy(h)
np.testing.assert_allclose(np.trace(core@S),10.)
np.testing.assert_allclose(core@S@core,2*core,atol=1e-11)
```

```text
AO, ERI, grid shapes (13, 13) (13, 13, 13, 13) (10128, 13)
```

Use chemists' integrals. For a real symmetric $P$, differentiation of $`E_H=\frac12\sum_{\mu\nu\lambda\sigma}P_{\mu\nu}P_{\lambda\sigma}(\mu\nu|\lambda\sigma)`$ gives the Coulomb matrix. The local potential follows by testing with an AO product as in T02.

```math
\begin{aligned}
J_{\mu\nu}&=\sum_{\lambda\sigma}(\mu\nu|\lambda\sigma)P_{\lambda\sigma},\\[0pt]
n_g&=\sum_{\mu\nu}X_{g\mu}^{\rm AO} P_{\mu\nu}X_{g\nu}^{\rm AO},\\[0pt]
V_{\mu\nu}^{xc}&=\sum_g w_g X_{g\mu}^{\rm AO}v_{xc}(n_g)X_{g\nu}^{\rm AO}.
\end{aligned}
```

The variable `ao` holds $`X^{\rm AO}`$. The code reserves `X` for $S^{-1/2}$. Set negligible tail contributions to zero before evaluating negative density powers. Reject a substantial negative density. All reported energy terms use the same input matrix.

```python
def build(P):
    J = np.einsum("mnls,ls->mn",eri,P)
    n = np.sum((ao@P)*ao,axis=1)
    assert n.min() > -1e-12
    keep = n > 1e-14
    exc,vxc = np.zeros_like(n),np.zeros_like(n)
    exc[keep],vxc[keep] = lda_pw92(n[keep])
    V = ao.T@((w*vxc)[:,None]*ao)
    terms = np.array([np.trace(P@h),.5*np.trace(P@J),w@(n*exc),enn])
    return h+J+V,terms,J,V,n

F0,terms0,J0,V0,n0 = build(core)
print("core guess charge and terms",w@n0,terms0)
np.testing.assert_allclose(F0,F0.T,atol=1e-12)
```

```text
core guess charge and terms 9.999903609074176 [-135.0639396   67.9939076  -11.4679414    9.189304 ]
```

## 5 · Solve a fixed point with two stopping checks

At self-consistency $FPS=SPF$ follows by multiplying the canonical equation by the occupied coefficients and using Hermiticity. In the orthonormal basis the commutator is $R=X^T(FPS-SPF)X$. A small residual also occurs for a commuting density with wrong occupations. Therefore compare the input with the newly filled lowest orbitals as well.

Mix the two density matrices with fraction $`\alpha`$,

```math
P_{k+1}=(1-\alpha)P_k+\alpha P_{\rm out}(P_k).
```

This preserves the electron count but intermediate matrices usually lose idempotency. The plotted intermediate energy uses $`\mathrm{Tr}(Ph)`$ and the same density functionals. It need not decrease at every step. For a mode with fixed-point Jacobian eigenvalue $`\lambda`$, linearization gives error factor $`1-\alpha+\alpha\lambda`$. A strongly negative mode can oscillate at full mixing. Damping can suppress it at the cost of slowing other modes.

```python
def iterate(alpha,limit=140,tol=1e-11):
    if not 0 < alpha <= 1:
        raise ValueError("Use a mixing fraction in (0,1]")
    P = core.copy()
    history = []
    for k in range(limit):
        F,terms,J,V,n = build(P)
        e,C,out = occupy(F)
        residual = np.linalg.norm(X.T@(F@P@S-S@P@F)@X)
        change = np.linalg.norm(X.T@S@(out-P)@S@X)
        history.append((terms.sum(),residual,change))
        if max(residual,change) < tol:
            return P,np.array(history),True
        if k+1 < limit:
            P += alpha*(out-P)
    return P,np.array(history),False

runs = {a:iterate(a) for a in [.2,.4,.6,.8,1.]}
for a,(p,trace,ok) in runs.items():
    print(f"{a:.1f}  builds {len(trace):3d}  converged {ok!s:5}  E {trace[-1,0]:.10f}  "
          f"residual {trace[-1,1]:.2e}  change {trace[-1,2]:.2e}")
P,trace,ok = runs[.4]
assert ok
F,terms,J,V,n = build(P)
e,C,Pout = occupy(F)
print("one-electron, Hartree, XC, nuclei / Eh",terms)
print("total / Eh",terms.sum(),"charge in metric and grid",np.trace(P@S),w@n)
np.testing.assert_allclose(w@n,10.,atol=3e-4,rtol=0)
np.testing.assert_allclose(P@S@P,2*P,atol=1e-8)
```

```text
0.2  builds 121  converged True   E -75.8150974789  residual 8.13e-12  change 9.54e-12
0.4  builds  54  converged True   E -75.8150974789  residual 9.05e-12  change 9.72e-12
0.6  builds  66  converged True   E -75.8150974789  residual 6.88e-12  change 7.76e-12
0.8  builds 140  converged False  E -74.5788647504  residual 2.62e+00  change 2.77e+00
1.0  builds 140  converged False  E -70.1823538720  residual 5.39e+00  change 4.73e+00
one-electron, Hartree, XC, nuclei / Eh [-122.9929881   46.7647857   -8.776199     9.189304 ]
total / Eh -75.81509747889561 charge in metric and grid 9.999999999999977 9.999956732399363
```

## 6 · Why the eigenvalue sum overcounts

Multiply each occupied eigenvalue equation by its bra and add with occupation two. The sum is $`\mathrm{Tr}(PF)`$ at the fixed point. It contains twice the Hartree energy and the integral of $`nv_{xc}`$. The variational energy needs one Hartree contribution and the integral of $`n\epsilon_{xc}`$. Hence

```math
E=2\sum_{i\in{\rm occ}}\epsilon_i-E_H-\mathrm{Tr}(PV_{xc})+E_{xc}+E_{NN}.
```

This identity tests occupation factors, the Hartree half and whether the potential was mistakenly used as an energy per particle. The remaining difference at finite tolerance is $`\mathrm{Tr}[(P_{\rm out}-P)F]`$.

```python
band = 2*e[:nocc].sum()
corrected = band-terms[1]-np.trace(P@V)+terms[2]+enn
print("occupied sum, corrected energy, discrepancy",band,corrected,corrected-terms.sum())
np.testing.assert_allclose(corrected,terms.sum(),atol=1e-8,rtol=0)
np.testing.assert_allclose(corrected-terms.sum(),np.trace((Pout-P)@F),atol=1e-11)
```

```text
occupied sum, corrected energy, discrepancy -41.02298855998812 -75.81509747890453 -8.924416761146858e-12
```

## 7 · Compare ingredients before comparing converged numbers

First check Libxc pointwise. Next call PySCF's numerical integrator at exactly our density and grid. Only then let PySCF optimize from an independent initial guess using its usual accelerator. This separates a coefficient error, a matrix contraction error and a convergence error.

```python
xc = "LDA_X,LDA_C_PW_MOD"
le,lv,_,_ = dft.libxc.eval_xc(xc,samples,deriv=1)
np.testing.assert_allclose(le,eps,rtol=1e-10)
np.testing.assert_allclose(lv[0],pot,rtol=1e-10)
count,energy_xc,Vref = dft.numint.NumInt().nr_rks(m,grid,xc,P)
Jref = scf.hf.get_jk(m,P,with_k=False)[0]
print("max J and Vxc errors",abs(Jref-J).max(),abs(Vref-V).max())
np.testing.assert_allclose(J,Jref,atol=1e-10,rtol=0)
np.testing.assert_allclose(V,Vref,atol=2e-9,rtol=0)
np.testing.assert_allclose(energy_xc,terms[2],atol=2e-9,rtol=0)
ref = dft.RKS(m)
ref.xc,ref.grids,ref.small_rho_cutoff = xc,grid,0.
ref.conv_tol,ref.conv_tol_grad = 1e-12,1e-8
ref.kernel()
assert ref.converged
print("PySCF E, energy difference, max density error",ref.e_tot,terms.sum()-ref.e_tot,
      abs(P-ref.make_rdm1()).max())
np.testing.assert_allclose(terms.sum(),ref.e_tot,atol=1e-8,rtol=0)
np.testing.assert_allclose(P,ref.make_rdm1(),atol=2e-6,rtol=0)
```

```text
max J and Vxc errors 4.440892098500626e-15 3.3306690738754696e-16
PySCF E, energy difference, max density error -75.81509747890468 9.066525308298878e-12 5.051625784346925e-11
```

## 8 · Examine convergence instead of trusting the final line

Choose a mixing fraction. Every trace starts with the same core guess. The energy panel uses absolute error against the independent solution. The other panel compares two dimensionally different norms using their numerical values in atomic units. The floor of $10^{-14}$ is only for plotting. A run at the iteration cap can be useful evidence about the algorithm without furnishing a converged energy.

```python
def scf_view(fraction):
    _,rows,ok = runs[fraction]
    k = np.arange(1,len(rows)+1)
    fig,(a,b) = plt.subplots(1,2,figsize=(10,3.65),layout="constrained")
    a.semilogy(k,np.maximum(abs(rows[:,0]-ref.e_tot),1e-14),color=blue)
    a.set(title=f"Mix {fraction:.1f} · "+("converged" if ok else "iteration limit"),
          xlabel="Build number",ylabel="Absolute energy error / Eh")
    for j,color,name in [(1,red,"Commutator / Eh"),(2,blue,"Density change")]:
        b.semilogy(k,np.maximum(rows[:,j],1e-14),color=color,label=name)
    b.axhline(1e-11,color=".4",ls=":")
    b.set(title="Two stopping tests",xlabel="Build number",ylabel="Frobenius norm")
    b.legend(fontsize=8)
    plt.show()

scf_view(.4)
```

![Energy and orbital residual histories for different mixing fractions in the water Kohn–Sham solver](figures/T05-kohn-sham-equations-1.png)

```python
display(widgets.interactive(scf_view,fraction=widgets.SelectionSlider(
    options=list(runs),value=.4,description="Mix",continuous_update=False)))
```

### Audit a converged and a stalled iteration

With 40 percent new density the saved run takes 54 matrix builds. The occupied eigenvalues sum to roughly $-41.023$ hartree. Including the Hartree and exchange-correlation corrections and nuclear repulsion gives $-75.81509748$ hartree. The matrix charge is ten to roundoff while the grid count differs by about $`4.3\times10^{-5}`$. Agreement between two solvers on this grid cannot measure the grid error. To test that error, increase the integration level, rebuild the AO values and weights and repeat both calculations.

With full replacement the saved run still has a commutator norm above 5 hartree at the limit. A nearly flat error curve can accompany oscillation between densities. Check successive density changes and the convergence flag before quoting an energy. The fastest tested fraction here depends on the starting density, basis, functional and geometry.

## 9 · Transfer the solver to a new approximation

**Change to local exchange alone.** Return `ex, 4*ex/3` from the local routine and use `"LDA_X,"` for the reference. Rerun from the beginning so the final density responds to the changed potential. Evaluating the new energy once on the old density answers a frozen-density question.

**Change to PBE.** Keep the generalized eigensolver and the Hartree contraction. Replace the scalar local build by T02's gradient-dependent weak form for both exchange and correlation. The [full PBE chapter](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md) implements that step. For a hybrid, additional nonlocal exchange terms enter the operator and energy.

**Reading and source tour.** Start with [Kohn and Sham](https://doi.org/10.1103/PhysRev.140.A1133) and [Perdew and Wang](https://doi.org/10.1103/PhysRevB.45.13244). Follow [PySCF RKS `get_veff` and `energy_elec`](https://pyscf.org/_modules/pyscf/dft/rks.html), [`nr_rks`](https://pyscf.org/_modules/pyscf/dft/numint.html#nr_rks) and [the Libxc wrapper](https://pyscf.org/_modules/pyscf/dft/libxc.html). Compare the generic [SCF loop](https://pyscf.org/_modules/pyscf/scf/hf.html#kernel) with our simple damping.

[← T04](https://github.com/Dilawars9/inside-dft/blob/main/chapters/04-dft-theory/T04-levy-lieb-search.md) · [Learning guide](https://github.com/Dilawars9/inside-dft/blob/main/LEARNING.md) · [Theory](https://github.com/Dilawars9/inside-dft/blob/main/THEORY.md) · [Python](https://github.com/Dilawars9/inside-dft/blob/main/src/insidedft/theory/__init__.py) · [01 →](https://github.com/Dilawars9/inside-dft/blob/main/chapters/01-density-to-pbe.md)
