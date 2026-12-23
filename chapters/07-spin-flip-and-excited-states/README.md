# 07 · Spin-flip and excited states

[← Previous subject](../06-response-and-functional-design/README.md) · [All subjects](../README.md) · [Learning guide](../../LEARNING.md) · [Theory](../../THEORY.md) · [References](../../REFERENCES.md) · [Next subject →](../08-local-and-semilocal-functionals/README.md)

Use the spin environment in requirements-spin.txt. Follow the determinant labels before comparing roots. Treat the equation walk-through in 16 separately from a production implementation.

Open a chapter for the full derivation, View for saved outputs, or Colab to run it.

| Chapter | Background | Investigation | Notebook |
|---|---|---|---|
| [10 · Spin algebra](../10-spin-algebra.md) | [P02](../P02-electrons-and-correlation.md) | Construct spin eigenfunctions. | [View](../../notebooks/10-spin-algebra.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/10-spin-algebra.ipynb) |
| [11 · Triplet references](../11-triplet-reference.md) | [03](../03-spin-pbe.md) [10](../10-spin-algebra.md) | Track open shells under torsion. | [View](../../notebooks/11-triplet-reference.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/11-triplet-reference.ipynb) |
| [12 · Spin-flip TDA](../12-spin-flip-tda.md) | [08](../08-tddft.md) [11](../11-triplet-reference.md) | Assemble a collinear response matrix. | [View](../../notebooks/12-spin-flip-tda.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/12-spin-flip-tda.ipynb) |
| [13 · Transverse response](../13-transverse-kernel.md) | [07](../07-xc-response.md) [12](../12-spin-flip-tda.md) | Inspect backward amplitudes. | [View](../../notebooks/13-transverse-kernel.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/13-transverse-kernel.ipynb) |
| [14 · Mixed references](../14-mixed-reference.md) | [10](../10-spin-algebra.md) [12](../12-spin-flip-tda.md) | Combine two triplet references. | [View](../../notebooks/14-mixed-reference.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/14-mixed-reference.ipynb) |
| [15 · OpenQP and MRSF](../15-openqp-mrsf.md) | [14](../14-mixed-reference.md) | Reconstruct the response matrix. | [View](../../notebooks/15-openqp-mrsf.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/15-openqp-mrsf.ipynb) |
| [16 · Noncollinear closed–virtual MRSF](../16-nc-cv-mrsf.md) | [13](../13-transverse-kernel.md) [15](../15-openqp-mrsf.md) | Inspect response blocks and spin completion. | [View](../../notebooks/16-nc-cv-mrsf.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/16-nc-cv-mrsf.ipynb) |
| [17 · MRSF gradients](../17-mrsf-gradients.md) | [15](../15-openqp-mrsf.md) | Compare analytic and displaced results. | [View](../../notebooks/17-mrsf-gradients.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/17-mrsf-gradients.ipynb) |
| [18 · State tracking](../18-state-tracking.md) | [17](../17-mrsf-gradients.md) | Follow states near an intersection. | [View](../../notebooks/18-state-tracking.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/18-state-tracking.ipynb) |
| [19 · Spin–orbit coupling and XAS](../19-soc-xas.md) | [15](../15-openqp-mrsf.md) | Compare valence and core spectroscopy. | [View](../../notebooks/19-soc-xas.ipynb) · [Colab](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/19-soc-xas.ipynb) |
