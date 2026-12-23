# 01 · Mathematical foundations

[All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../02-quantum-mechanics/README.md)

Build the algebra behind a molecular calculation. Start with arithmetic, angles and basic Python. Use the numerical results as checkpoints before moving to P01.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [M01 · Vectors, lengths and inner products](../../chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) | Begin here | Reconstruct water's angle and differentiate its nuclear repulsion. | [View](M01-vectors-and-inner-products.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M01-vectors-and-inner-products.ipynb) |
| [M02 · Complex numbers and phase](../../chapters/01-mathematical-foundations/M02-complex-numbers.md) | [M01](../../chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) | Separate a global phase from interference in H₂⁺. | [View](M02-complex-numbers.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M02-complex-numbers.ipynb) |
| [M03 · Vector spaces, bases and projection](../../chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) | [M01](../../chapters/01-mathematical-foundations/M01-vectors-and-inner-products.md) [M02](../../chapters/01-mathematical-foundations/M02-complex-numbers.md) | Quantify the lost norm of an H₂ orbital in a smaller basis. | [View](M03-vector-spaces-and-bases.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M03-vector-spaces-and-bases.ipynb) |
| [M04 · Matrices and operators](../../chapters/01-mathematical-foundations/M04-matrices-and-operators.md) | [M03](../../chapters/01-mathematical-foundations/M03-vector-spaces-and-bases.md) | Rotate water and its occupied orbitals independently. | [View](M04-matrices-and-operators.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M04-matrices-and-operators.ipynb) |
| [M05 · Eigenvalues and eigenvectors](../../chapters/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.md) | [M02](../../chapters/01-mathematical-foundations/M02-complex-numbers.md) [M04](../../chapters/01-mathematical-foundations/M04-matrices-and-operators.md) | Derive benzene's π spectrum and compare with PySCF. | [View](M05-eigenvalues-and-eigenvectors.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-mathematical-foundations/M05-eigenvalues-and-eigenvectors.ipynb) |

[Reusable NumPy functions](../../src/insidedft/linalg/__init__.py) · [Reference checks](../../benchmarks/README.md) · [Molecular geometries](../../molecules/README.md)

## Planned

- M06 · Orthogonalization, QR and SVD
- M07 · Nonorthogonal eigenproblems
- M08 · Differential and integral calculus
- M09 · Gradients, Hessians and chain rules
- M10 · Tensor notation and contractions
