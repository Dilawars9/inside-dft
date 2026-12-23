# B3LYP from the inside
**Learning Libxc with PySCF** &nbsp; / &nbsp; Part 2 of the density functional walkthrough

[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-b3lyp-and-libxc.ipynb) · [Course home](https://github.com/Dilawars9/inside-dft) · [Read chapter](https://github.com/Dilawars9/inside-dft/blob/main/chapters/02-b3lyp-and-libxc.md) · [Notebook](https://github.com/Dilawars9/inside-dft/blob/main/notebooks/02-b3lyp-and-libxc.ipynb)

What exactly happens when you type `mf.xc = 'B3LYP'`? We will evaluate a single grid point three ways, reconstruct the four semilocal ingredients and then add exact exchange to build the full matrix for water.

| Route | What to run |
|---|---|
| Learn the interface | Sections 1–3, including an optional direct call to the C library |
| Understand the formulas | Sections 4–6, including first and second derivatives |
| Build a working hybrid | Sections 7–10, including a custom callback and a variable mixing experiment |
| Explore spin, source code and a slope test | Sections 11–13 |

Run top to bottom. Requires PySCF, NumPy, Matplotlib and IPython. Section 3 alone uses a C compiler and Libxc headers. All quantities use atomic units unless labelled. We use real, closed-shell orbitals for the molecular calculation. You can run this notebook independently of the PBE notebook.

**In Colab**, connect a CPU runtime and choose **Runtime → Run all**. The first cell installs PySCF in Colab if necessary. For a local kernel, follow the [setup guide](https://github.com/Dilawars9/inside-dft#run-locally) first.

```python
import sys
from importlib.metadata import version, PackageNotFoundError

import os
os.environ.setdefault('OMP_NUM_THREADS', '1')
if 'google.colab' in sys.modules or 'COLAB_RELEASE_TAG' in os.environ:
    import subprocess
    try:
        installed = version('pyscf')
    except PackageNotFoundError:
        installed = None
    if installed != '2.15.0':
        subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'pyscf==2.15.0'])
```

## 1 · Ask the installed library what it supports

The [Libxc catalogue](https://libxc.gitlab.io/functionals/) assigns each functional a numerical ID. PySCF adds short names and a parser for weighted sums. First inspect this specific installation. `xc_type` tells us how to prepare the density. `hybrid_coeff` reports the global exact-exchange fraction for B3LYP.

```python
import numpy as np
import pyscf
from pyscf import gto, dft
from pyscf.dft import libxc as xc, numint
from pathlib import Path
from io import BytesIO
from IPython.display import display, Image
from matplotlib.figure import Figure

def check(x, y, atol=1e-10, rtol=0):
    np.testing.assert_allclose(x, y, atol=atol, rtol=rtol)

print('PySCF', pyscf.__version__, '  Libxc', xc.__version__)
catalog = xc.available_libxc_functionals()
print('Library entries', len(catalog))
print(' ID   Name                       Input   HF fraction   Max derivative')
for name in ['LDA_X','GGA_X_B88','LDA_C_VWN_RPA','LDA_C_VWN','GGA_C_LYP','HYB_GGA_XC_B3LYP']:
    i = int(catalog[name])
    print(f'{i:3d}   {name:26s} {xc.xc_type(i):5s}   {xc.hybrid_coeff(i):7.2f}         {xc.max_deriv_order(i)}')
print('B3LYP alias in this session', xc.parse_xc('B3LYP'))
print('Reference for 402', *xc.xc_reference(402))
```

```text
PySCF 2.15.0   Libxc 7.1.2
Library entries 702
 ID   Name                       Input   HF fraction   Max derivative
  1   LDA_X                      LDA        0.00         3
106   GGA_X_B88                  GGA        0.00         3
  8   LDA_C_VWN_RPA              LDA        0.00         3
  7   LDA_C_VWN                  LDA        0.00         3
131   GGA_C_LYP                  GGA        0.00         3
402   HYB_GGA_XC_B3LYP           GGA        0.20         3
B3LYP alias in this session ((0, 0, 0), ((402, 1),))
Reference for 402 P. J. Stephens, F. J. Devlin, C. F. Chabalowski, and M. J. Frisch,  J. Phys. Chem. 98, 11623 (1994)
```

**The three parameters.** Start with local exchange and local correlation. Replace a fraction $`a_0=0.20`$ of local exchange by exact exchange. Add $`a_x=0.72`$ of the Becke gradient correction and replace $`a_c=0.81`$ of local correlation by LYP.

```math
\begin{aligned}
E_{xc}={}&E_x^{\rm LDA}+a_0(E_x^{\rm HF}-E_x^{\rm LDA})
+a_x(E_x^{\rm B88}-E_x^{\rm LDA})\\[0pt]
&+E_c^{\rm VWN}+a_c(E_c^{\rm LYP}-E_c^{\rm VWN}) .
\end{aligned}
```

Libxc's `GGA_X_B88` already contains local exchange. Collect the terms and the coefficient of `LDA_X` becomes $1-0.20-0.72=0.08$.

```math
\boxed{E_{xc}^{402}=0.20 E_x^{\rm HF}+0.08E_x^{\rm LDA}+0.72 E_x^{\rm B88}
+0.19E_c^{\rm VWN\!-\!RPA}+0.81 E_c^{\rm LYP}}
```

[PySCF's aliases](https://pyscf.org/_modules/pyscf/dft/libxc.html) can depend on configuration. Use the explicit ID 402 as our reference throughout. Libxc ID 8 is VWN-RPA, ID 7 is VWN5. We will test the difference. Always check the ID when comparing programs.

```python
target = 'HYB_GGA_XC_B3LYP'
recipe = '0.20*HF + 0.08*LDA_X + 0.72*GGA_X_B88, 0.19*LDA_C_VWN_RPA + 0.81*GGA_C_LYP'
recipe5 = recipe.replace('VWN_RPA','VWN')
for name in [target, recipe, 'B3LYP5']:
    hybrid, parts = xc.parse_xc(name)
    print(name)
    print('  Components', [(int(i), weight) for i,weight in parts],
          '  HF fraction', xc.hybrid_coeff(name))
check(xc.hybrid_coeff(target), .2)
```

```text
HYB_GGA_XC_B3LYP
  Components [(402, 1)]   HF fraction 0.2
0.20*HF + 0.08*LDA_X + 0.72*GGA_X_B88, 0.19*LDA_C_VWN_RPA + 0.81*GGA_C_LYP
  Components [(1, 0.08), (106, 0.72), (8, 0.19), (131, 0.81)]   HF fraction 0.2
B3LYP5
  Components [(1, 0.08), (106, 0.72), (131, 0.81), (7, 0.19)]   HF fraction 0.2
```

The parser sees a single composite ID for `target`. Its explicit HF term in the parser output can be zero even when the composite has exact exchange. Use `hybrid_coeff` to query the global fraction. PySCF handles that fraction separately.

## 2 · One point with no molecule

Set $n=0.1$ and $`\nabla n=(0.1,0.1,0.1)`$. Then $`\sigma=|\nabla n|^2=0.03`$. The PySCF GGA wrapper accepts a $(4,N)$ array with one column per point. The C interface takes $n$ and $`\sigma`$ separately.

Write $`e(n,\sigma)=n\epsilon(n,\sigma)`$ for the semilocal energy **per volume**. The following arrays refer to the grid part of the hybrid.

| Python output | Meaning at a point |
|---|---|
| `exc` | $`\epsilon`$, energy per electron |
| `vxc` | $`(e_n,e_\sigma)`$, first partial derivatives of $e$ |
| `fxc` | $`(e_{nn},e_{n\sigma},e_{\sigma\sigma})`$, the independent elements of its Hessian |
| `kxc` | Third derivatives when requested and supported |

`fxc` gives ingredients for a response calculation. The assembled response also requires the chain rule, integration and the separate nonlocal exchange contribution for a hybrid.

```python
point = np.array([[.1], [.1], [.1], [.1]])
exc, vxc, fxc, kxc = xc.eval_xc(402, point, spin=0, deriv=2)
print('Input shape', point.shape)
print('sigma', np.sum(point[1:]**2, axis=0))
for name, val in zip(['exc','vrho','vsigma','v2rho2','v2rhosigma','v2sigma2'],
                     [exc, *vxc, *fxc]):
    print(f'{name:15s} {val[0]: .12f}')
print('Energy per volume', (point[0]*exc)[0])
print('Third derivatives requested?', kxc is not None)
```

```text
Input shape (4, 1)
sigma [0.03]
exc             -0.331804325017
vrho            -0.400481067819
vsigma          -0.043992580405
v2rho2          -1.401296598917
v2rhosigma       0.211088098248
v2sigma2         0.442341395050
Energy per volume -0.03318043250165011
Third derivatives requested? False
```

## 3 · Call Libxc directly in C

The [Libxc manual](https://libxc.gitlab.io/manual/) describes the lifetime of a functional. Initialize an object, evaluate one or more points, query its exact-exchange fraction, then release it. For this case the C argument `XC_UNPOLARIZED` corresponds to PySCF's `spin=0`.

The code is embedded below so the notebook is self-contained. The next cell looks for the headers and dynamic library bundled in a PySCF wheel. It compiles a temporary executable on macOS or Linux. If the development files are absent, the Python sections still work.

```python
c_source = r"""/* One unpolarized grid point in atomic units. See the notebook for compilation. */
#include <stdio.h>
#include <xc.h>
#include <xc_funcs.h>

int main(void) {
    xc_func_type func;
    double rho[1] = {0.1}, sigma[1] = {0.03};
    double exc[1], vrho[1], vsigma[1];
    if (xc_func_init(&func, XC_HYB_GGA_XC_B3LYP, XC_UNPOLARIZED) != 0) {
        fprintf(stderr, "Cannot initialize B3LYP\n");
        return 1;
    }
    xc_gga_exc_vxc(&func, 1, rho, sigma, exc, vrho, vsigma);
    printf("%.17g %.17g %.17g %.17g\n",
           exc[0], vrho[0], vsigma[0], xc_hyb_exx_coef(&func));
    xc_func_end(&func);
    return 0;
}
"""
```

```python
import tempfile, subprocess, shutil, sys
deps = Path(pyscf.__file__).resolve().parent / 'lib' / 'deps'
libraries = sorted(p for p in (deps/'lib').glob('libxc.*')
                   if p.name.endswith('.dylib') or '.so' in p.name)
cc = shutil.which('cc')
if sys.platform in ("darwin", "linux") and cc and libraries and all((deps/'include'/h).exists() for h in ('xc.h','xc_funcs.h')):
    try:
        with tempfile.TemporaryDirectory() as folder:
            src, exe = Path(folder)/'point.c', Path(folder)/'point'
            src.write_text(c_source)
            command = [cc, '-I'+str(deps/'include'), str(src), str(libraries[0]),
                            '-Wl,-rpath,'+str(deps/'lib'), '-o', str(exe)]
            subprocess.run(command, check=True)
            values = np.fromstring(subprocess.check_output([str(exe)], text=True), sep=' ')
    except (OSError, subprocess.CalledProcessError) as error:
        print("Optional C example could not run.", error.__class__.__name__)
    else:
        expected = [exc[0],vxc[0][0],vxc[1][0],xc.hybrid_coeff(target)]
        print('Library', libraries[0].name)
        print('                 exc          vrho        vsigma       HF fraction')
        print('Libxc C  ', values)
        print('PySCF    ', np.array(expected))
        check(values, expected)
else:
    print('Optional C example skipped. It needs cc and bundled Libxc headers and library.')
```

```text
Library libxc.15.dylib
                 exc          vrho        vsigma       HF fraction
Libxc C   [-0.33180433 -0.40048107 -0.04399258  0.2       ]
PySCF     [-0.33180433 -0.40048107 -0.04399258  0.2       ]
```

## 4 · Rebuild the four semilocal formulas in NumPy

The expressions below are for **unpolarized** density $`n\gt 0`$. They return energy per electron. For the general spin expressions see the [functional equations](https://www.molpro.com/manual/doku.php?id=density_functional_descriptions) and references returned by `xc.xc_reference`.

### Slater exchange and Becke 1988 exchange

For each spin, $`n_s=n/2`$ and $`|\nabla n_s|=\sqrt{\sigma}/2`$. Becke's reduced gradient is therefore $`x=2^{1/3}\sqrt{\sigma}/n^{4/3}`$. With $`\beta=0.0042`$,

```math
\epsilon_x^{\rm LDA}=-\frac34(3n/\pi)^{1/3},\qquad
\epsilon_x^{\rm B88}=\epsilon_x^{\rm LDA}
-\beta(n/2)^{1/3}\frac{x^2}{1+6\beta x\,\mathrm{asinh}(x)}.
```

When the gradient vanishes, the second term disappears. This is a quick way to see why using 0.80 LDA plus 0.72 of full B88 would count local exchange twice.

```python
def slater(n, sigma):
    return -0.75*(3*n/np.pi)**(1/3)

def b88(n, sigma):
    beta = 0.0042
    x = 2**(1/3)*np.sqrt(sigma)/n**(4/3)
    return slater(n,sigma)-beta*(n/2)**(1/3)*x**2/(1+6*beta*x*np.arcsinh(x))

check(b88(.1, 0), slater(.1, 0))
```

### Vosko–Wilk–Nusair correlation

Let $`r_s=(3/(4\pi n))^{1/3}`$, $`x=\sqrt{r_s}`$, $X(x)=x^2+bx+c$, $`Q=\sqrt{4c-b^2}`$ and $`T=\arctan[Q/(2x+b)]`$. For the unpolarized branch,

```math
\epsilon_c=A\left[\ln\frac{x^2}{X(x)}+\frac{2b}{Q}T
-\frac{b x_0}{X(x_0)}
\left(\ln\frac{(x-x_0)^2}{X(x)}+\frac{2(b+2x_0)}{Q}T\right)\right].
```

Changing the parameter set changes the baseline correlation even at zero gradient. The code keeps the two sets side by side.

```python
def vwn(n, sigma, variant=8):
    A = 0.0310907
    b,c,x0 = {8:(13.0720,42.7198,-0.409286), 7:(3.72744,12.9352,-0.10498)}[variant]
    x = (3/(4*np.pi*n))**(1/6)
    def X(t):
        return t*t+b*t+c
    Q = np.sqrt(4*c-b*b)
    T = np.arctan(Q/(2*x+b))
    return A*(np.log(x*x/X(x)) + 2*b*T/Q
              - b*x0/X(x0)*(np.log((x-x0)**2/X(x)) + 2*(b+2*x0)*T/Q))
```

### Lee–Yang–Parr correlation

Substitute $`n_\alpha=n_\beta=n/2`$ and $`\sigma_{\alpha\alpha}=\sigma_{\alpha\beta}=\sigma_{\beta\beta}=\sigma/4`$ into the gradient form of LYP. Define

```math
t=n^{-1/3},\quad Z=1+dt,\quad \omega=\frac{\exp(-ct)n^{-11/3}}{Z},\quad
\delta=t(c+d/Z),\quad C_F=\frac{3}{10}(3\pi^2)^{2/3}.
```

```math
\epsilon_c^{\rm LYP}=-\frac{a}{Z}-\frac{ab\omega}{n}
\left[C_F n^{14/3}-\frac{3+7\delta}{72}n^2\sigma\right].
```

At fixed $n$ the energy is linear in $`\sigma`$ in this unpolarized representation. Predict the value of $`e_{\sigma\sigma}`$ before running the cell.

```python
def lyp(n, sigma):
    a,b,c,d = .04918,.132,.2533,.349
    t = n**(-1/3)
    Z = 1+d*t
    omega = np.exp(-c*t)*n**(-11/3)/Z
    delta = t*(c+d/Z)
    CF = .3*(3*np.pi**2)**(2/3)
    return -a/Z-a*b*omega/n*(CF*n**(14/3)-(3+7*delta)*n**2*sigma/72)

print('LYP second derivative in sigma', xc.eval_xc(131, point, deriv=2)[2][2])
def manual(n, sigma):
    return .08*slater(n,sigma)+.72*b88(n,sigma)+.19*vwn(n,sigma)+.81*lyp(n,sigma)

def as_gga(n, sigma):
    # Align the gradient with x. A rotationally invariant GGA sees the same sigma.
    n, sigma = np.broadcast_arrays(np.atleast_1d(n),np.atleast_1d(sigma))
    return np.vstack((n,np.sqrt(sigma),np.zeros_like(n),np.zeros_like(n)))

ns = np.array([.003,.03,.1,.3,1.2,10.])
ss = np.array([0.,.002,.03,.06,1.0,50.])
for i, fun in [(1,slater),(106,b88),(8,vwn),(7,lambda n,s:vwn(n,s,7)),(131,lyp),(402,manual)]:
    data = ns if xc.xc_type(i)=='LDA' else as_gga(ns,ss)
    ref = xc.eval_xc(i,data,deriv=0)[0]
    print(f'ID {i:3d}   maximum |Δε| = {np.max(abs(ref-fun(ns,ss))):.3e}')
    check(ref, fun(ns,ss))
```

```text
LYP second derivative in sigma [0.]
ID   1   maximum |Δε| = 1.110e-16
ID 106   maximum |Δε| = 3.331e-16
ID   8   maximum |Δε| = 6.661e-16
ID   7   maximum |Δε| = 1.249e-16
ID 131   maximum |Δε| = 1.388e-17
ID 402   maximum |Δε| = 2.220e-16
```

## 5 · Test the derivatives independently

What happens if you differentiate `exc` alone? The product rule gives $`e_n=\epsilon+n\epsilon_n`$ and $`e_\sigma=n\epsilon_\sigma`$. We differentiate $`e=n\epsilon`$ from our own NumPy formulas and compare with `vxc` and `fxc`. With $`\mathbf u=(n,\sigma)`$ and unit vectors $`\mathbf e_i`$,

```math
e_i'\simeq\frac{e(\mathbf u+h\mathbf e_i)-e(\mathbf u-h\mathbf e_i)}{2h},\qquad
e_{ii}''\simeq\frac{e(\mathbf u+h\mathbf e_i)-2e(\mathbf u)+e(\mathbf u-h\mathbf e_i)}{h^2}.
```

The mixed derivative uses all four sign combinations. A finite step introduces both rounding and truncation errors. This test uses a point away from $n=0$ and $`\sigma=0`$.

```python
def e(n,s):
    return n*manual(n,s)
n0,s0 = 0.1,0.03
h = 1e-5
def shifted(i,j):
    return e(n0+i*h,s0+j*h)
grad_fd = np.array([(shifted(1,0)-shifted(-1,0))/(2*h),
                    (shifted(0,1)-shifted(0,-1))/(2*h)])
hess_fd = np.array([(shifted(1,0)-2*shifted(0,0)+shifted(-1,0))/h**2,
                    (shifted(1,1)-shifted(1,-1)-shifted(-1,1)+shifted(-1,-1))/(4*h**2),
                    (shifted(0,1)-2*shifted(0,0)+shifted(0,-1))/h**2])
for label, fd, ref, tol in [('First',grad_fd,vxc,1e-8),('Second',hess_fd,fxc,1e-6)]:
    ref = np.array(ref).ravel()
    print(label, 'derivatives\n NumPy   ', fd, '\n Libxc   ', ref)
    check(fd,ref,tol)
```

```text
First derivatives
 NumPy    [-0.40048107 -0.04399258]
 Libxc    [-0.40048107 -0.04399258]
Second derivatives
 NumPy    [-1.40129672  0.21108809  0.4423413 ]
 Libxc    [-1.4012966  0.2110881  0.4423414]
```

## 6 · Build a reusable mixer from the Libxc components

`eval_xc` returns fewer arrays for an LDA because it is independent of $`\sigma`$. Pad its gradient derivatives with zeros. For a weighted sum, energy and every derivative combine with the same weights. We return six rows in the order $`\epsilon,e_n,e_\sigma,e_{nn},e_{n\sigma},e_{\sigma\sigma}`$ when `deriv=2`.

This cell evaluates each component individually. Compare the result with a single call to 402. This is how you can test a new mixture before running any molecular calculation.

```python
weights402 = {1:.08, 106:.72, 8:.19, 131:.81}

def rows(i, rho, deriv=1):
    lda = xc.xc_type(i)=='LDA'
    eps,v,f,_ = xc.eval_xc(i, rho[0] if lda else rho, spin=0, deriv=deriv)
    out = [eps]
    zero = np.zeros_like(eps)
    if deriv >= 1:
        out.extend([v[0],zero] if lda else v)
    if deriv >= 2:
        out.extend([f[0],zero,zero] if lda else f)
    return np.vstack(out)

def mix(rho, deriv=1, weights=weights402):
    return sum(k*rows(i,rho,deriv) for i,k in weights.items())

sample = as_gga(ns,ss)
combined = mix(sample,2)
reference = rows(402,sample,2)
check(combined,reference,atol=1e-9,rtol=1e-11)
print('Pointwise comparison with 402 passed through second derivatives.')
print('Component      weight      epsilon at point      weighted epsilon')
for i,k in weights402.items():
    value = rows(i,point,0)[0,0]
    print(f'{i:6d}         {k:.2f}       {value: .10f}        {k*value: .10f}')
print('Grid sum',mix(point)[0,0])
```

```text
Pointwise comparison with 402 passed through second derivatives.
Component      weight      epsilon at point      weighted epsilon
     1         0.08       -0.3428086123        -0.0274246890
   106         0.72       -0.3698064275        -0.2662606278
     8         0.19       -0.0720593678        -0.0136912799
   131         0.81       -0.0301576893        -0.0244277283
Grid sum -0.33180432501650103
```

## 7 · From five occupied water orbitals to one density

Water has ten electrons. Five doubly occupied spatial orbitals contribute to the density. We first obtain a converged reference so that every comparison uses the same orbitals. Let $`A_{g\mu}=\chi_\mu(\mathbf r_g)`$.

```math
\psi_{gi}=\sum_\mu A_{g\mu}C_{\mu i},\quad
D_{\mu\nu}=\sum_i f_i C_{\mu i}C_{\nu i},\quad
n_g=\sum_i f_i\psi_{gi}^2,\quad
\nabla n_g=2\sum_i f_i\psi_{gi}\nabla\psi_{gi}.
```

Use one common grid with density pruning disabled. In the following examples the geometry is fixed. This is a small demonstration basis and grid.

```python
mol = gto.M(atom='O 0 0 0; H 0 -0.757 0.587; H 0 0.757 0.587',
            unit='Angstrom', basis='6-31g', spin=0, verbose=0)
def setup(name):
    m = dft.RKS(mol)
    m.xc = name
    m.grids.level = 2
    m.small_rho_cutoff = 0
    m.conv_tol = 1e-11
    m.conv_tol_grad = 1e-7
    m.chkfile = None
    return m

def solve(name):
    m = setup(name).run()
    assert m.converged
    return m

mf = solve(target)
grid = mf.grids
w = grid.weights
ao = numint.eval_ao(mol, grid.coords, deriv=1)
A, dA = ao[0], ao[1:]
occ = mf.mo_occ > 0
C, f = mf.mo_coeff[:,occ], mf.mo_occ[occ]
D = np.einsum('mi,i,ni->mn', C,f,C)  # (C*f) @ C.T
psi = np.einsum('gm,mi->gi', A,C)
dpsi = np.einsum('agm,mi->agi', dA,C)
n = np.sum(f*psi**2,axis=1)
grad = 2*np.einsum('gi,agi,i->ag', psi,dpsi,f)
rho = np.vstack((n,grad))
check(D,mf.make_rdm1())
check(rho,numint.eval_rho(mol,ao,D,xctype='GGA'),1e-9)
print('Points, AOs, occupied MOs',len(w),mol.nao,len(f))
print('Electrons by MO',np.einsum('g,gi,gi,i->i',w,psi,psi,f))
print('Total electron count on grid',np.sum(w*n))
print('B3LYP total energy',mf.e_tot,'Eh')
```

```text
Points, AOs, occupied MOs 21952 13 5
Electrons by MO [2.00000013 2.00000049 1.99999969 1.99999899 1.99999953]
Total electron count on grid 9.99999883558393
B3LYP total energy -76.3849452739159 Eh
```

## 8 · Assemble the hybrid by hand

First integrate each semilocal energy $`E_j=\sum_g w_g n_g\epsilon_{j,g}`$. For the spin-summed RKS density,

```math
K_{\mu\nu}=\sum_{\lambda\eta}D_{\lambda\eta}(\mu\lambda|\nu\eta),
\qquad E_x^{\rm HF}=-\frac14\mathrm{Tr}(DK).
```

The exact-exchange energy depends on orbital products at two positions. A local call to Libxc cannot determine it. We obtain $K$ from PySCF and add its weighted contribution once.

```python
J,K = mf.get_jk(mol,D)
def tr(a,b):
    return np.einsum('ij,ji',a,b)

hf_x = -0.25*tr(D,K)
pieces = {i: rows(i,rho) for i in weights402}
raw = {i:np.sum(w*n*v[0]) for i,v in pieces.items()}
eps_grid,vn,vs = sum(weights402[i]*v for i,v in pieces.items())
Egrid = np.sum(w*n*eps_grid)
Exc = Egrid + 0.20*hf_x
Etotal = tr(D,mf.get_hcore()) + .5*tr(D,J) + Exc + mol.energy_nuc()
print('Term             Whole term (Eh)    Weight    Contribution (Eh)')
for label,i in [('Slater',1),('B88',106),('VWN-RPA',8),('LYP',131),('HF exchange',None)]:
    val,k = (hf_x,.20) if i is None else (raw[i],weights402[i])
    print(f'{label:14s}   {val:14.9f}     {k:.2f}       {k*val:14.9f}')
print(f'Grid XC {Egrid:.12f}    Full XC {Exc:.12f}    Total {Etotal:.12f} Eh')
check(Etotal,mf.e_tot,1e-8)
```

```text
Term             Whole term (Eh)    Weight    Contribution (Eh)
Slater             -8.128444427     0.08         -0.650275554
B88                -9.001215781     0.72         -6.480875362
VWN-RPA            -0.860654746     0.19         -0.163524402
LYP                -0.339802481     0.81         -0.275240009
HF exchange        -8.957842338     0.20         -1.791568468
Grid XC -7.569915327315    Full XC -9.361483794925    Total -76.384945273916 Eh
```

### The matrix has a different exact-exchange factor

For a density variation, $`\delta\sigma=2\nabla n\cdot\nabla\delta n`$. Inserting $`\delta n=\chi_\mu\chi_\nu\,\delta D_{\mu\nu}`$ for each ordered pair gives

```math
V^g_{\mu\nu}=\sum_g w_g\left[e_n\chi_\mu\chi_\nu+
2e_\sigma\nabla n\cdot(\chi_\mu\nabla\chi_\nu+\chi_\nu\nabla\chi_\mu)\right]_g.
```

Because $K$ itself is linear in $D$, differentiating $`-\tfrac14\mathrm{Tr}(DK[D])`$ gives $`-\tfrac12 K`$. The RKS matrix is $F=h+J+V^g-0.10K$. Compare the grid terms with `nr_rks` and the complete result with `get_fock`.

```python
Vlocal = np.einsum('g,gm,gn->mn',w*vn,A,A)
T = np.einsum('ag,gm,agn->mn',2*w*vs*grad,A,dA)
Vgrid = Vlocal + T + T.T
F = mf.get_hcore()+J+Vgrid-.10*K
_,Eref,Vref = numint.NumInt().nr_rks(mol,grid,target,D)
check(Egrid,Eref,1e-8)
check(Vgrid,Vref,1e-8)
Fref = mf.get_fock(dm=D)
check(F,Fref,1e-8)
print(f'Maximum |ΔF| = {np.max(abs(F-Fref)):.3e} Eh')
print(f'Total energy difference = {Etotal-mf.e_tot:.3e} Eh')
```

```text
Maximum |ΔF| = 3.908e-14 Eh
Total energy difference = 0.000e+00 Eh
```

## 9 · Three ways to run the same SCF calculation

Compare the composite ID, an explicit string and a custom Python callback built only from the four separate Libxc ingredients. The callback returns the grid quantities. `hyb=.20` asks PySCF to include the exact-exchange operator.

Then change only the VWN ingredient. Separate the immediate change at fixed orbitals from the effect of reoptimizing them. At fixed density the expected shift is $`0.19(E_c^{7}-E_c^{8})`$.

```python
def b3_callback(xc_code,rho,spin=0,relativity=0,deriv=1,omega=None,verbose=None):
    if spin != 0 or deriv not in (0,1,2):
        raise NotImplementedError('Unpolarized input, derivatives 0 to 2')
    out = mix(rho,deriv)
    v = tuple(out[1:3]) if deriv >= 1 else None
    f2 = tuple(out[3:6]) if deriv == 2 else None
    return out[0],v,f2,None

custom = setup(target)
custom.define_xc_(b3_callback,'GGA',hyb=.20)
custom.kernel()
assert custom.converged
explicit = solve(recipe)
vwn5 = solve(recipe5)
for label,m in [('Libxc 402',mf),('Explicit recipe',explicit),('Python callback',custom),('VWN5 variant',vwn5)]:
    print(f'{label:18s} {m.e_tot: .12f} Eh')
for m in [custom,explicit]:
    check(m.e_tot,mf.e_tot,1e-8)
    check(m.make_rdm1(),D,2e-6)
fixed_shift = .19*(np.sum(w*n*rows(7,rho,0)[0])-raw[8])
check(vwn5.energy_tot(dm=D)-mf.e_tot,fixed_shift,1e-8)
print(f'VWN5 shift at fixed orbitals {fixed_shift:+.10f} Eh')
print(f'Additional orbital relaxation {vwn5.e_tot-mf.e_tot-fixed_shift:+.10f} Eh')
```

```text
Libxc 402          -76.384945273916 Eh
Explicit recipe    -76.384945273916 Eh
Python callback    -76.384945273916 Eh
VWN5 variant       -76.347809486379 Eh
VWN5 shift at fixed orbitals +0.0371359709 Eh
Additional orbital relaxation -0.0000001833 Eh
```

## 10 · Experiment with the amount of exact exchange

Hold the B88 **gradient correction** and correlation fixed. Change $`a_0`$ from 0 to 0.28, so that the Slater coefficient becomes $`0.28-a_0`$. The result is standard B3LYP only at $`a_0=0.20`$. At the original density $`D_*`$ the energy is a straight line,

```math
E(a;D_*)=E(0.20;D_*)+(a-0.20)(E_x^{\rm HF}[D_*]-E_x^{\rm LDA}[D_*]).
```

Run SCF independently for each mixture. The left panel shows the fixed-orbital prediction and reoptimized energies. The right panel magnifies the small energy change from orbital relaxation. A lower total energy across different functionals does not establish greater accuracy.

```python
def varied_recipe(a):
    return (f'{a:.8f}*HF + {0.28-a:.8f}*LDA_X + 0.72*GGA_X_B88, '
            '0.19*LDA_C_VWN_RPA + 0.81*GGA_C_LYP')

fractions = np.arange(8)*0.04
fixed = mf.e_tot + (fractions-.20)*(hf_x-raw[1])
relaxed = np.array([solve(varied_recipe(a)).e_tot for a in fractions])
check(relaxed[5], mf.e_tot, 1e-8)
print(' HF %    SCF energy / Eh      Relaxation / microhartree')
for a,energy,delta in zip(fractions, relaxed, relaxed-fixed):
    print(f'{100*a:5.1f}   {energy: .10f}     {1e6*delta: .4f}')
fig = Figure(figsize=(10,3.7), layout='constrained')
left,right = fig.subplots(1,2)
for ax in [left,right]:
    ax.set_xlabel('Exact exchange (%)')
    ax.set_xticks(fractions*100)
    ax.axvline(20,ls='--',lw=1,color='#849099')
    ax.spines[['top','right']].set_visible(False)
    ax.grid(axis='y',alpha=.15)
left.plot(100*fractions,1000*(fixed-mf.e_tot),color='#153655',lw=1.6,label='Fixed orbitals')
left.scatter(100*fractions,1000*(relaxed-mf.e_tot),color='#cb591b',s=26,label='Reoptimized',zorder=3)
left.set_ylabel('Energy relative to B3LYP (mEh)')
left.set_title('Changing the functional',loc='left')
left.legend(frameon=False)
right.plot(100*fractions,1e6*(relaxed-fixed),'o-',color='#007567')
right.set_title('Effect of orbital relaxation',loc='left')
right.set_ylabel('SCF minus fixed energy (µEh)')
right.annotate('B3LYP',xy=(20,0),xytext=(16,-24),textcoords='offset points')
buf = BytesIO()
fig.savefig(buf,format='png',dpi=125,bbox_inches='tight')
display(Image(data=buf.getvalue()))
```

```text
 HF %    SCF energy / Eh      Relaxation / microhartree
  0.0   -76.2192672957     -201.6040
  4.0   -76.2523700014     -128.3932
  8.0   -76.2854893953     -71.8707
 12.0   -76.3186252303     -31.7893
 16.0   -76.3517772671     -7.9096
 20.0   -76.3849452739      0.0000
 24.0   -76.4181290264     -7.8360
 28.0   -76.4513283069     -31.2001
```

![Water total energy and orbital relaxation as the exact exchange fraction changes](figures/02-b3lyp-and-libxc-1.png)

## 11 · Spin-polarized Libxc in ten lines

The PySCF flag `spin=1` in `xc.eval_xc` means two density channels. It is independent of the molecular `mol.spin`, which specifies $`N_\alpha-N_\beta`$ in a collinear calculation. For a spin GGA the input has shape $(2,4,N)$, ordered by spin, density/gradient row and point.

```math
\sigma_{\alpha\alpha}=\nabla n_\alpha\cdot\nabla n_\alpha,\qquad
\sigma_{\alpha\beta}=\nabla n_\alpha\cdot\nabla n_\beta,\qquad
\sigma_{\beta\beta}=\nabla n_\beta\cdot\nabla n_\beta.
```

Check that splitting an unpolarized density evenly into both spins gives the same energy per electron. Then redistribute the same total density and gradient 70/30. Compare the two spin potentials. This is a grid-point experiment, independent of the closed-shell SCF calculation.

```python
for p in [.5,.7]:
    channels = np.stack([p*point,(1-p)*point])
    eps_spin, (vr,vsig), _, _ = xc.eval_xc(402,channels,spin=1,deriv=1)
    print(f'Alpha fraction {p:.1f}   exc {eps_spin[0]:.10f}')
    print('  vrho  ',vr.shape,vr[0], '  [alpha, beta]')
    print('  vsigma',vsig.shape,vsig[0], '  [aa, ab, bb]')
    if p==.5:
        check(eps_spin,exc)
        check(vr[0],vxc[0][0])
        check(np.sum(vsig[0])/4,vxc[1][0])
```

```text
Alpha fraction 0.5   exc -0.3318043250
  vrho   (1, 2) [-0.40048107 -0.40048107]   [alpha, beta]
  vsigma (1, 3) [-0.09675758  0.01754484 -0.09675758]   [aa, ab, bb]
Alpha fraction 0.7   exc -0.3383975345
  vrho   (1, 2) [-0.42625957 -0.36881234]   [alpha, beta]
  vsigma (1, 3) [-0.07627337  0.03195879 -0.16140839]   [aa, ab, bb]
```

For the equal split, each spin gradient is half the total gradient. All three invariants therefore equal $`\sigma/4`$, so $`e_\sigma=(e_{\sigma_{\alpha\alpha}}+e_{\sigma_{\alpha\beta}}+e_{\sigma_{\beta\beta}})/4`$ along the unpolarized path. The custom RKS callback in section 9 deliberately rejects two-channel input.

## 12 · Where to read the code next

Follow one call in this order. Line numbers refer to PySCF 2.15.0 at `deb0662`.

| File | What to inspect |
|---|---|
| [`pyscf/dft/libxc.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L174) 174–210, 485 | B3LYP aliases, optional VWN5 override and parser |
| [`pyscf/dft/libxc.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L715) 715, 1068–1096 | `eval_xc` output layout and `_eval_xc` native call |
| [`pyscf/lib/dft/libxc_itrf.c`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/lib/dft/libxc_itrf.c#L144) 144–155, 443, 968 | Gradient invariants, `xc_gga`, dispatch from Python |
| [`pyscf/dft/numint.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L2763) 2763 and [`pyscf/dft/xc_deriv.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/xc_deriv.py#L539) 539 | Transform the derivatives into Cartesian components |
| [`pyscf/dft/numint.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/numint.py#L1131) 1131–1157 | Integration on grid blocks |
| [`pyscf/dft/rks.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/rks.py#L103) 103–134 | Hybrid coefficient, exact exchange matrix, energy correction |
| [`pyscf/dft/libxc.py`](https://github.com/Dilawars9/pyscf/blob/deb0662d4922243b18744aaf6d36564fe1ee5698/pyscf/dft/libxc.py#L1191) 1191–1235 | Callback registration and derivative packing |

For the external library, start with the [Libxc API manual](https://libxc.gitlab.io/manual/), the [functional catalogue](https://libxc.gitlab.io/functionals/) and [Libxc source](https://gitlab.com/libxc/libxc). In a matching source release, search for `HYB_GGA_XC_B3LYP` and then the individual IDs. The header `xc_funcs.h` maps symbolic names to numbers, while `xc.h` declares the functions. The [1994 B3LYP paper](https://doi.org/10.1021/j100096a001) describes the application behind ID 402.

**Try it yourself.** Predict which components change if you double the gradient while holding $n$ fixed. Try `as_gga(.1,.12)` in section 6. Then replace ID 8 by ID 7 in a copy of `weights402` and compare the result with `rows(475,sample)` if 475 appears in your installation. Keep the original coefficients for the reference checks.

**Scope.** The NumPy formulas are for unpolarized test points at ordinary positive densities. Production grid evaluation here uses Libxc, including its low-density treatment. The checks cover pointwise derivatives, a water ground state and a small spin example. The callback has not been validated for excited states or nuclear gradients.

## 13 · Challenge — recover the exchange slope from relaxed energies

At a stationary solution, the first-order energy change from a variation of the orbitals vanishes under the orthonormality constraints. Along a smooth branch of converged solutions, this leaves just the explicit parameter derivative. With $`a_x`$ and $`a_c`$ fixed,

```math
\frac{dE_\mathrm{SCF}}{da_0}\bigg|_{0.20}
= E_x^\mathrm{HF}[D_*]-E_x^\mathrm{LDA}[D_*].
```

Use two **new SCF solutions** at 19.9% and 20.1% exact exchange. Can a derivative taken across two different sets of orbitals agree with the slope computed at a single density? The step below is a fraction of one, so the slope is in hartree per unit fraction.

```python
da = 0.001
minus = solve(varied_recipe(0.20-da))
plus = solve(varied_recipe(0.20+da))
slope_fd = (plus.e_tot-minus.e_tot)/(2*da)
slope_expected = hf_x-raw[1]
print(f'Relaxed finite difference    {slope_fd: .9f} Eh')
print(f'Fixed-density derivative     {slope_expected: .9f} Eh')
print(f'Absolute error               {abs(slope_fd-slope_expected):.3e} Eh')
check(slope_fd, slope_expected, 2e-6)
```

```text
Relaxed finite difference    -0.829397911 Eh
Fixed-density derivative     -0.829397911 Eh
Absolute error               2.269e-10 Eh
```

This tests the response to the mixing parameter. The curvature still depends on orbital relaxation. If the slope disagrees, check the Slater coefficient, SCF convergence and whether the occupied state changed.

[Return to the course](../README.md) · [Practice problems](../STUDY.md)
