# 05 · Functional implementations

[← Previous subject](../04-dft-theory/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../06-response-and-functional-design/README.md)

Follow energy ingredients through derivatives, quadrature and matrix assembly. Start with 01 for semilocal exchange or 02 for the Libxc interface.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [01 · Density to PBE](../../chapters/01-density-to-pbe.md) | [P01](../../chapters/P01-molecular-linear-algebra.md) [P04](../../chapters/P04-hartree-fock-scf.md) [P05](../../chapters/P05-foundations-of-dft.md) | Build a grid potential and close the SCF loop. | [View](../01-density-to-pbe.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-density-to-pbe.ipynb) |
| [02 · B3LYP and Libxc](../../chapters/02-b3lyp-and-libxc.md) | [01](../../chapters/01-density-to-pbe.md) | Recover a hybrid's ingredients in Python and C. | [View](../02-b3lyp-and-libxc.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-b3lyp-and-libxc.ipynb) |
| [03 · Spin PBE](../../chapters/03-spin-pbe.md) | [01](../../chapters/01-density-to-pbe.md) | Resolve gradients for two spin channels. | [View](../03-spin-pbe.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/03-spin-pbe.ipynb) |
| [04 · r²SCAN](../../chapters/04-r2scan.md) | [01](../../chapters/01-density-to-pbe.md) | Track the kinetic energy density. | [View](../04-r2scan.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/04-r2scan.ipynb) |
| [05 · CAM-B3LYP](../../chapters/05-cam-b3lyp.md) | [02](../../chapters/02-b3lyp-and-libxc.md) | Split short- and long-range exchange. | [View](../05-cam-b3lyp.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/05-cam-b3lyp.ipynb) |
| [06 · VV10](../../chapters/06-vv10.md) | [01](../../chapters/01-density-to-pbe.md) | Examine a nonlocal pair energy. | [View](../06-vv10.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/06-vv10.ipynb) |
