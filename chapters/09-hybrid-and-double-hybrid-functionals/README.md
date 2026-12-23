# 09 · Hybrid and double-hybrid functionals

[← Previous subject](../08-local-and-semilocal-functionals/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../10-benchmarking/README.md)

Trace where the electronic structure engine must supply exchange, nonlocal correlation or perturbation theory. Solve PBE0 for LiF, integrate the HSE06 exchange hole in ethylene and reconstruct the M06-2X inversion profile of ammonia. Compare two long-range hybrids, derive the doubles correction and isolate spin and dispersion terms in a hydrogen bond.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [27 · PBE0](27-pbe0.md) | [01](../01-density-to-pbe.md) [T07](../04-dft-theory/T07-adiabatic-connection.md) | Solve the LiF hybrid equations and compare the relaxed energy with its tangent. | [View](../../notebooks/09-hybrid-and-double-hybrid-functionals/27-pbe0.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/27-pbe0.ipynb) |
| [28 · HSE06](28-hse06.md) | [05](../05-cam-b3lyp.md) [27](27-pbe0.md) | Integrate a screened exchange hole and contract short-range exchange for ethylene. | [View](../../notebooks/09-hybrid-and-double-hybrid-functionals/28-hse06.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/28-hse06.ipynb) |
| [29 · M06-2X](29-m06-2x.md) | [25](../08-local-and-semilocal-functionals/25-tpss.md) [27](27-pbe0.md) | Reconstruct both spin channels and the fitted exchange along ammonia inversion. | [View](../../notebooks/09-hybrid-and-double-hybrid-functionals/29-m06-2x.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/29-m06-2x.ipynb) |
| [30 · ωB97X and ωB97X-V](30-wb97x-and-wb97x-v.md) | [05](../05-cam-b3lyp.md) [06](../06-vv10.md) [28](28-hse06.md) | Separate the B97 refit from the VV10 interaction in the hydrogen fluoride dimer. | [View](../../notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/30-wb97x-and-wb97x-v.ipynb) |
| [31 · B2PLYP](31-b2plyp.md) | [M10](../01-mathematical-foundations/M10-tensors-and-einsum.md) [Q09](../02-quantum-mechanics/Q09-slater-condon-rules.md) [22](../08-local-and-semilocal-functionals/22-blyp.md) [27](27-pbe0.md) | Transform AO integrals, trace over spin and test doubles amplitudes along the N₂ stretch. | [View](../../notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/31-b2plyp.ipynb) |
| [32 · DSD double hybrids](32-dsd-double-hybrids.md) | [24](../08-local-and-semilocal-functionals/24-revpbe-rpbe-and-pbesol.md) [30](30-wb97x-and-wb97x-v.md) [31](31-b2plyp.md) | Reconstruct DSD-BLYP/2013 with D3(BJ) and diagnose basis sharing and spin scaling. | [View](../../notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/09-hybrid-and-double-hybrid-functionals/32-dsd-double-hybrids.ipynb) |

[Meta-GGA and hybrid experiments](../../LEARNING.md#meta-gga-and-hybrid-experiments) · [Reusable formulas](../../src/insidedft/metahybrid/__init__.py)

[Four experiments](../../LEARNING.md#final-four-experiments) · [Reusable functions](../../src/insidedft/postscf/__init__.py) · [Reaction energies](../../benchmarks/reactions-33.csv)
