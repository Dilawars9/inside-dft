# 02 · Quantum mechanics

[← Previous subject](../01-mathematical-foundations/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../03-electronic-structure/README.md)

Follow one electron from position probabilities to energy measurements. Build a radial solver, compare H₂ with D₂ and connect angular momentum to the two open shells of O₂. Start with Q01 or follow the background links for a mathematics refresher.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [Q01 · Wavefunctions and probability](../../chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) | [M02](../../chapters/01-mathematical-foundations/M02-complex-numbers.md) [M07](../../chapters/01-mathematical-foundations/M07-nonorthogonal-spaces.md) [M08](../../chapters/01-mathematical-foundations/M08-multivariable-calculus.md) | Derive hydrogen probabilities and follow a wave packet across H₂⁺. | [View](Q01-wavefunctions-and-probability.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q01-wavefunctions-and-probability.ipynb) |
| [Q02 · Hilbert spaces and bra–ket notation](../../chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) | [Q01](../../chapters/02-quantum-mechanics/Q01-wavefunctions-and-probability.md) [M03](../../chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) | Build a dual basis and compare orbital projections in HeH⁺. | [View](Q02-hilbert-spaces-and-brakets.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.ipynb) |
| [Q03 · Operators and observables](../../chapters/02-quantum-mechanics/Q03-operators-and-observables.md) | [Q02](../../chapters/02-quantum-mechanics/Q02-hilbert-spaces-and-brakets.md) [M04](../../chapters/01-mathematical-foundations/M04-matrices-and-operators.md) | Measure energy, position uncertainty and axial response in H₂⁺. | [View](Q03-operators-and-observables.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q03-operators-and-observables.ipynb) |
| [Q04 · Schrödinger equation](../../chapters/02-quantum-mechanics/Q04-schrodinger-equation.md) | [Q03](../../chapters/02-quantum-mechanics/Q03-operators-and-observables.md) [M09](../../chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) | Recover hydrogen levels and predict the H₂ and D₂ vibrational spacings. | [View](Q04-schrodinger-equation.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q04-schrodinger-equation.ipynb) |
| [Q05 · Angular momentum and spin](../../chapters/02-quantum-mechanics/Q05-angular-momentum-and-spin.md) | [Q03](../../chapters/02-quantum-mechanics/Q03-operators-and-observables.md) [M10](../../chapters/01-mathematical-foundations/M10-tensors-and-einsum.md) | Resolve the p manifold, couple two spins and test triplet oxygen. | [View](Q05-angular-momentum-and-spin.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-quantum-mechanics/Q05-angular-momentum-and-spin.ipynb) |

[Reusable quantum functions](../../src/insidedft/quantum/__init__.py) · [Reference values](../../benchmarks/README.md) · [Run the five experiments](../../LEARNING.md#quantum-mechanics-experiments)

## Planned

- Q06 · Variational principle
- Q07 · Molecular Hamiltonian
- Q08 · Antisymmetry and determinants
- Q09 · Slater–Condon rules
- Q10 · Reduced density matrices
