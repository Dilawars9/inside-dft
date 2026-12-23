# 04 · DFT theory

[← Previous subject](../03-electronic-structure/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../05-functional-implementations/README.md)

Start with P05. Recover a molecular density from a correlated state and test the potential that differentiates an energy functional. Use H₂ to explore density–potential uniqueness and the constrained search. Then implement the Kohn–Sham equations for water.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [T01 · From wavefunction to density](../../chapters/04-dft-theory/T01-wavefunction-to-density.md) | [P02](../../chapters/P02-electrons-and-correlation.md) [Q10](../../chapters/02-quantum-mechanics/Q10-reduced-density-matrices.md) | Remove electrons from the LiH CI state and recover its density and dipole. | [View](T01-wavefunction-to-density.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T01-wavefunction-to-density.ipynb) |
| [T02 · Functional derivatives](../../chapters/04-dft-theory/T02-functional-derivatives.md) | [M09](../../chapters/01-mathematical-foundations/M09-gradients-and-hessians.md) [P05](../../chapters/P05-foundations-of-dft.md) | Rotate water orbitals to check PBE exchange against Libxc and finite differences. | [View](T02-functional-derivatives.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T02-functional-derivatives.ipynb) |
| [T03 · Hohenberg–Kohn theorems](../../chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) | [T01](../../chapters/04-dft-theory/T01-wavefunction-to-density.md) | Test variational inequalities in H₂ and construct an invisible perturbation in a finite basis. | [View](T03-hohenberg-kohn-theorems.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T03-hohenberg-kohn-theorems.ipynb) |
| [T04 · Levy–Lieb formulation](../../chapters/04-dft-theory/T04-levy-lieb-search.md) | [T03](../../chapters/04-dft-theory/T03-hohenberg-kohn-theorems.md) | Solve the singlet search for H₂ and recover a supporting potential. | [View](T04-levy-lieb-search.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T04-levy-lieb-search.ipynb) |
| [T05 · Kohn–Sham theory](../../chapters/04-dft-theory/T05-kohn-sham-equations.md) | [T02](../../chapters/04-dft-theory/T02-functional-derivatives.md) [T04](../../chapters/04-dft-theory/T04-levy-lieb-search.md) | Build an LDA solver for water and diagnose unstable density mixing. | [View](T05-kohn-sham-equations.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-dft-theory/T05-kohn-sham-equations.ipynb) |

[DFT implementations](../../src/insidedft/theory/__init__.py) · [Numerical checkpoints](../../benchmarks/README.md) · [Five experiments](../../LEARNING.md#dft-theory-experiments)

## Planned

- T06 · Exchange-correlation hole
- T07 · Adiabatic connection
- T08 · Constraints and scaling
- T09 · Derivative discontinuity
- T10 · Errors in DFT
