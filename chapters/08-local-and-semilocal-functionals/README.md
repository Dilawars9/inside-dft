# 08 · Local and semilocal functionals

[← Previous subject](../07-spin-flip-and-excited-states/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../09-hybrid-and-double-hybrid-functionals/README.md)

Derive local exchange and spin correlation, implement BLYP inside PySCF and reconstruct the PW91 matrix. Compare four PBE variants on a common set of water dimer orbitals. Use kinetic density in water and test rotational invariance in acetylene. Chapters 20–26 use the base environment and can be read independently of the spin-flip series.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [20 · LDA exchange](20-lda-exchange.md) | [01](../01-density-to-pbe.md) | Intersect two Fermi spheres, build the H₂ matrix and test one-electron self-interaction. | [View](../../notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/20-lda-exchange.ipynb) |
| [21 · VWN and PW92](21-vwn-and-pw92.md) | [20](20-lda-exchange.md) | Recover both spin potentials for triplet O₂ with VWN, PW92 and modified PW92. | [View](../../notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/21-vwn-and-pw92.ipynb) |
| [22 · BLYP](22-blyp.md) | [02](../02-b3lyp-and-libxc.md) [21](21-vwn-and-pw92.md) | Install B88 and LYP as a Python callback and stretch the C–O bond in formaldehyde. | [View](../../notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/22-blyp.ipynb) |
| [23 · PW91](23-pw91.md) | [21](21-vwn-and-pw92.md) | Build the PW91 matrix in CO and identify the contribution of the smaller correlation correction. | [View](../../notebooks/08-local-and-semilocal-functionals/23-pw91.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/23-pw91.ipynb) |
| [24 · revPBE, RPBE and PBEsol](24-revpbe-rpbe-and-pbesol.md) | [01](../01-density-to-pbe.md) [23](23-pw91.md) | Compare enhancement curves and counterpoise-corrected water dimer energies. | [View](../../notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.ipynb) |
| [25 · TPSS](25-tpss.md) | [04](../04-r2scan.md) | Build the kinetic contribution to the water XC matrix and test it by orbital rotation. | [View](../../notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/25-tpss.ipynb) |
| [26 · SCAN and rSCAN](26-scan-and-rscan.md) | [04](../04-r2scan.md) [25](25-tpss.md) | Rotate acetylene to separate angular scatter, radial bias and functional changes. | [View](../../notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/08-local-and-semilocal-functionals/26-scan-and-rscan.ipynb) |

[NumPy recipes](../../src/insidedft/semilocal/__init__.py) · [Numerical checkpoints](../../benchmarks/README.md) · [Interactive experiments](../../LEARNING.md#local-and-semilocal-experiments)

[Meta-GGA and hybrid experiments](../../LEARNING.md#meta-gga-and-hybrid-experiments) · [Reusable formulas](../../src/insidedft/metahybrid/__init__.py)
