# 09 · Hybrid and double-hybrid functionals

[← Previous subject](../08-local-and-semilocal-functionals/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../10-benchmarking/README.md)

Trace where the electronic structure engine must supply exchange, nonlocal correlation or perturbation theory. Solve PBE0 for LiF, integrate the HSE06 exchange hole in ethylene and reconstruct the M06-2X inversion profile of ammonia.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [27 · PBE0](../../chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | [01](../../chapters/01-density-to-pbe.md) [T07](../../chapters/04-dft-theory/T07-adiabatic-connection.md) | Solve the LiF hybrid equations and compare the relaxed energy with its tangent. | [View](27-pbe0.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/27-pbe0.ipynb) |
| [28 · HSE06](../../chapters/09-hybrid-and-double-hybrid-functionals/28-hse06.md) | [05](../../chapters/05-cam-b3lyp.md) [27](../../chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Integrate a screened exchange hole and contract short-range exchange for ethylene. | [View](28-hse06.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/28-hse06.ipynb) |
| [29 · M06-2X](../../chapters/09-hybrid-and-double-hybrid-functionals/29-m06-2x.md) | [25](../../chapters/08-local-and-semilocal-functionals/25-tpss.md) [27](../../chapters/09-hybrid-and-double-hybrid-functionals/27-pbe0.md) | Reconstruct both spin channels and the fitted exchange along ammonia inversion. | [View](29-m06-2x.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/29-m06-2x.ipynb) |

[Meta-GGA and hybrid experiments](../../LEARNING.md#meta-gga-and-hybrid-experiments) · [Reusable formulas](../../src/insidedft/metahybrid/__init__.py)

## Planned

- 30 · ωB97X and ωB97X-V
- 31 · B2PLYP
- 32 · DSD double hybrids
