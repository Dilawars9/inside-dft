# Density functional theory with PySCF and Libxc

**From molecular orbitals to working PBE and B3LYP implementations**

What happens between `mf.xc = "B3LYP"` and a converged energy? These two computational chemistry labs follow the calculation from individual Gaussian functions to a self-consistent Kohn–Sham matrix. Each derivation leads to executable Python and a numerical test.

| Lesson | Read on GitHub | Inspect the notebook | Run in a browser |
|---|---|---|---|
| **01** · H₂ · From density to PBE | [Full chapter](chapters/01-density-to-pbe.md) | [Executed notebook](notebooks/01-density-to-pbe.ipynb) | [![Open 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/dft-with-pyscf/blob/main/notebooks/01-density-to-pbe.ipynb) |
| **02** · H₂O · B3LYP and Libxc | [Full chapter](chapters/02-b3lyp-and-libxc.md) | [Executed notebook](notebooks/02-b3lyp-and-libxc.ipynb) | [![Open 02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/dft-with-pyscf/blob/main/notebooks/02-b3lyp-and-libxc.ipynb) |

Each **full chapter** includes the equations, code, saved outputs and plots. In **Colab**, connect a fresh CPU runtime and select **Runtime → Run all**. The setup cell installs PySCF if needed. Both notebooks are self-contained. Save a copy before experimenting.

[Study guide and worked problems](STUDY.md) · [Run locally](#run-locally) · [Python example](examples/pbe.py) · [Libxc C example](examples/libxc_b3lyp_point.c)

## 01 · How do four basis functions produce a density?

![Occupied and virtual molecular orbitals of H₂ beside the resulting density](chapters/figures/01-density-to-pbe-1.png)

At the bond midpoint, the four AO contributions add to an occupied orbital amplitude of 0.352403 in atomic units. Squaring the sum and multiplying by the occupation gives 0.248376 electrons per bohr³. The first empty orbital has a node at the midpoint. Why does the density remain finite?

In [lesson 1](chapters/01-density-to-pbe.md) you will

- Construct a contracted Gaussian and compute the density independently from orbitals and the AO density matrix.
- Derive the density gradient, kinetic energy density and LDA exchange potential.
- Implement PBE exchange and correlation with analytical derivatives, then integrate the GGA matrix.
- Build a small SCF loop from a core Hamiltonian guess, register a custom functional and extend it to PBE0.
- Test an off-diagonal matrix element with an independent finite difference.

## 02 · What does Libxc compute for a hybrid?

![Effect of changing exact exchange on water at fixed and relaxed orbitals](chapters/figures/02-b3lyp-and-libxc-1.png)

On the left, fixed and relaxed energies appear to coincide. The right panel resolves the energy difference in microhartree. The starting orbitals were optimized at 20% exact exchange. Why do the two energy curves have the same slope there?

In [lesson 2](chapters/02-b3lyp-and-libxc.md) you will

- Query the installed Libxc catalogue and compare its C interface with the PySCF wrapper.
- Implement Slater, B88, VWN and LYP formulas for unpolarized densities. Check the mixed derivative numerically.
- Reconstruct Libxc ID 402, add the nonlocal exchange matrix and compare three routes to the same SCF energy.
- Isolate the VWN parameterization, vary exact exchange, and inspect spin-resolved gradient invariants.
- Recover the derivative of the converged energy using two additional SCF calculations.

## Run locally

A working knowledge of matrix multiplication, partial derivatives and molecular orbitals is helpful. Use a Python environment with PySCF wheels available. The commands below use a Unix shell.

```bash
git clone https://github.com/Dilawars9/dft-with-pyscf.git
cd dft-with-pyscf
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `notebooks/01-density-to-pbe.ipynb` and run the cells in order. For just the PBE calculation, run `python examples/pbe.py`. The optional C exercise in lesson 2 looks for a C compiler and Libxc headers and libraries inside the PySCF installation. The Python exercises work independently of that build.

## Reference calculations

| System | Method | Total energy / Eh |
|---|---|---:|
| H₂ at 0.74 Å | PBE | −1.161904374064 |
| H₂ at 0.74 Å | PBE0 | −1.163878465468 |
| H₂O at the geometry in lesson 2 | B3LYP, Libxc 402 | −76.384945273916 |
| Same H₂O | B3LYP with VWN5 | −76.347809486379 |

The examples use 6-31G, grid level 2 and real closed-shell RKS. The saved CPU runs used PySCF 2.15.0, Libxc 7.1.2, NumPy 2.0.2 and SciPy 1.13.1. Compare intermediate quantities with the tolerances in the notebooks. Last digits, orbital signs and iteration counts may vary. These small calculations test implementations. They do not establish a preferred functional or basis for a research problem.

## Keep the chapters reproducible

Edit the notebooks first. The [chapter builder](tools/chapters.py) extracts the text, Python cells, output streams and PNG figures. Run commands from the repository root.

```bash
python tools/chapters.py --check  # verify that saved notebooks and chapters agree
python tools/chapters.py          # render the existing saved outputs
python tools/chapters.py --run    # execute both notebooks and rewrite outputs and chapters
```

The last command runs notebook code, including the optional C example. Review output before committing it. The [study guide](STUDY.md) includes the primary papers, software references and extensions for further study.
