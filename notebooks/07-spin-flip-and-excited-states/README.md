# 07 · Spin-flip and excited states

[← Previous subject](../06-response-and-functional-design/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../08-local-and-semilocal-functionals/README.md)

Use the spin environment in requirements-spin.txt. Follow the determinant labels before comparing roots. Treat the equation walk-through in 16 separately from a production implementation.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [10 · Spin algebra](../../chapters/10-spin-algebra.md) | [P02](../../chapters/P02-electrons-and-correlation.md) | Construct spin eigenfunctions. | [View](../10-spin-algebra.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-spin-algebra.ipynb) |
| [11 · Triplet references](../../chapters/11-triplet-reference.md) | [03](../../chapters/03-spin-pbe.md) [10](../../chapters/10-spin-algebra.md) | Track open shells under torsion. | [View](../11-triplet-reference.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/11-triplet-reference.ipynb) |
| [12 · Spin-flip TDA](../../chapters/12-spin-flip-tda.md) | [08](../../chapters/08-tddft.md) [11](../../chapters/11-triplet-reference.md) | Assemble a collinear response matrix. | [View](../12-spin-flip-tda.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/12-spin-flip-tda.ipynb) |
| [13 · Transverse response](../../chapters/13-transverse-kernel.md) | [07](../../chapters/07-xc-response.md) [12](../../chapters/12-spin-flip-tda.md) | Inspect backward amplitudes. | [View](../13-transverse-kernel.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/13-transverse-kernel.ipynb) |
| [14 · Mixed references](../../chapters/14-mixed-reference.md) | [10](../../chapters/10-spin-algebra.md) [12](../../chapters/12-spin-flip-tda.md) | Combine two triplet references. | [View](../14-mixed-reference.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/14-mixed-reference.ipynb) |
| [15 · OpenQP and MRSF](../../chapters/15-openqp-mrsf.md) | [14](../../chapters/14-mixed-reference.md) | Reconstruct the response matrix. | [View](../15-openqp-mrsf.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/15-openqp-mrsf.ipynb) |
| [16 · Noncollinear closed–virtual MRSF](../../chapters/16-nc-cv-mrsf.md) | [13](../../chapters/13-transverse-kernel.md) [15](../../chapters/15-openqp-mrsf.md) | Inspect response blocks and spin completion. | [View](../16-nc-cv-mrsf.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/16-nc-cv-mrsf.ipynb) |
| [17 · MRSF gradients](../../chapters/17-mrsf-gradients.md) | [15](../../chapters/15-openqp-mrsf.md) | Compare analytic and displaced results. | [View](../17-mrsf-gradients.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/17-mrsf-gradients.ipynb) |
| [18 · State tracking](../../chapters/18-state-tracking.md) | [17](../../chapters/17-mrsf-gradients.md) | Follow states near an intersection. | [View](../18-state-tracking.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/18-state-tracking.ipynb) |
| [19 · Spin–orbit coupling and XAS](../../chapters/19-soc-xas.md) | [15](../../chapters/15-openqp-mrsf.md) | Compare valence and core spectroscopy. | [View](../19-soc-xas.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/19-soc-xas.ipynb) |
