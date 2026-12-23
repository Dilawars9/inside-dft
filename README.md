# Inside DFT

**Electronic structure from equations to working code with PySCF and Libxc**

Why can a calculation converge to an unstable state? Can a functional give a good hydrogen atom energy and still describe a stretched bond poorly? Follow those questions from the wavefunction and molecular integrals to full PBE and B3LYP implementations. Every chapter pairs a derivation with executable code, numerical checks and a worked investigation.

[Start with molecular linear algebra](chapters/P01-molecular-linear-algebra.md) · [Learning path](#learning-path) · [Run locally](#run-locally) · [References](REFERENCES.md) · [BibTeX](REFERENCES.bib)

## Learning path

Read the **full chapter** for the equations, code, results and plots in one page. Open a **notebook** to inspect the saved calculation. To experiment, choose **Open in Colab**, connect a fresh CPU runtime and select **Runtime → Run all**. PySCF is installed by the first cell when needed. Each notebook runs independently.

### Foundational learning

| Chapter | Read on GitHub | See all outputs | Run |
|---|---|---|---|
| **P01** · Molecular linear algebra and the AO metric | [Full chapter](chapters/P01-molecular-linear-algebra.md) | [Notebook](notebooks/P01-molecular-linear-algebra.ipynb) | [![Open P01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P01-molecular-linear-algebra.ipynb) |
| **P02** · The Hamiltonian, determinants and correlation | [Full chapter](chapters/P02-electrons-and-correlation.md) | [Notebook](notebooks/P02-electrons-and-correlation.ipynb) | [![Open P02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P02-electrons-and-correlation.ipynb) |
| **P03** · Gaussian integrals, libcint and density fitting | [Full chapter](chapters/P03-gaussian-integrals.md) | [Notebook](notebooks/P03-gaussian-integrals.ipynb) | [![Open P03 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P03-gaussian-integrals.ipynb) |
| **P04** · Hartree–Fock, DIIS and orbital stability | [Full chapter](chapters/P04-hartree-fock-scf.md) | [Notebook](notebooks/P04-hartree-fock-scf.ipynb) | [![Open P04 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P04-hartree-fock-scf.ipynb) |
| **P05** · Density functionals, self-interaction and gaps | [Full chapter](chapters/P05-foundations-of-dft.md) | [Notebook](notebooks/P05-foundations-of-dft.ipynb) | [![Open P05 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/P05-foundations-of-dft.ipynb) |

### Advanced learning

| Chapter | Read on GitHub | See all outputs | Run |
|---|---|---|---|
| **01** · From molecular orbitals to PBE and PBE0 | [Full chapter](chapters/01-density-to-pbe.md) | [Notebook](notebooks/01-density-to-pbe.ipynb) | [![Open 01 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/01-density-to-pbe.ipynb) |
| **02** · B3LYP and the Libxc interface | [Full chapter](chapters/02-b3lyp-and-libxc.md) | [Notebook](notebooks/02-b3lyp-and-libxc.ipynb) | [![Open 02 in Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/notebooks/02-b3lyp-and-libxc.ipynb) |

[Advanced study guide and worked problems](STUDY.md) · [Python PBE implementation](examples/pbe.py) · [Native Libxc example](examples/libxc_b3lyp_point.c)

## Which calculation should I try first?

![Energy and wavefunction changes during H₂ dissociation](chapters/figures/P02-electrons-and-correlation-1.png)

Near dissociation, the UHF and full CI energies nearly coincide. The right panel shows the cost of breaking spin symmetry. Use [P02](chapters/P02-electrons-and-correlation.md) to reconstruct the many-electron solution and [P04](chapters/P04-hartree-fock-scf.md) to find a downhill rotation from a converged restricted determinant.

| Question | Try this calculation |
|---|---|
| How can orbitals change without changing a molecule's density? | [P01](chapters/P01-molecular-linear-algebra.md) · Rotate benzene orbitals and calculate the water dipole in two ways. |
| Does bond stretching always produce two equal occupations? | [P02](chapters/P02-electrons-and-correlation.md) · Compare the leading natural occupations of H₂ and LiH. |
| What does density fitting cost in energy and storage? | [P03](chapters/P03-gaussian-integrals.md) · Project the NH₃ density in the Coulomb metric and separate fitting and relaxation effects in benzene. |
| How do I know I have the right electronic solution? | [P04](chapters/P04-hartree-fock-scf.md) · Implement SCF, compare convergence, diagnose triplet O₂ and check stability. |
| Is the gap between orbitals an ionization energy minus an affinity? | [P05](chapters/P05-foundations-of-dft.md) · Compute three fluorine charge states and compare fixed-orbital charge sharing in H and H₂⁺. |

**Suggested background.** Start with elementary calculus, matrix multiplication and basic Python. P01 introduces the tensor notation used in the later calculations. For an implementation-first route, start with P03 and P04 and then follow the functionals below.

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
git clone https://github.com/Dilawars9/inside-dft.git
cd inside-dft
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m jupyterlab
```

Open `notebooks/P01-molecular-linear-algebra.ipynb` and run the cells in order. For just the PBE calculation, run `python examples/pbe.py`. The optional C exercise in lesson 2 looks for a C compiler and Libxc headers and libraries inside the PySCF installation. The Python exercises work independently of that build.

## Reference calculations

These are implementation checks at fixed geometries. Small basis sets and teaching grids make the examples practical on a CPU. Test basis convergence, the electronic state and the physical model before using them for a scientific prediction.

| Foundational result | Saved run |
|---|---:|
| P01 · H₂O RHF/cc-pVDZ dipole magnitude | 2.05845 D |
| P02 · LiH all-electron FCI/6-31G energy at 1.60 Å | −7.99835837 Eh |
| P03 · Benzene RHF/def2-SVP fitted minus conventional energy | +115.57 μEh |
| P04 · Triplet O₂ UHF/6-31G spin expectation | 2.03344 |
| P05 · F PBE/aug-cc-pVDZ ΔSCF gap | 14.0131 eV |

### Advanced calculations

| System | Method | Total energy / Eh |
|---|---|---:|
| H₂ at 0.74 Å | PBE | −1.161904374064 |
| H₂ at 0.74 Å | PBE0 | −1.163878465468 |
| H₂O at the geometry in lesson 2 | B3LYP, Libxc 402 | −76.384945273916 |
| Same H₂O | B3LYP with VWN5 | −76.347809486379 |

The four calculations above use 6-31G, grid level 2 and real closed-shell RKS. The foundations give their own geometries, bases and spin settings. The saved CPU runs used PySCF 2.15.0, Libxc 7.1.2, NumPy 2.0.2 and SciPy 1.13.1. Compare intermediate quantities with the tolerances in the notebooks. Last digits, orbital signs and iteration counts may vary.

## Keep the chapters reproducible

Edit the notebooks first. The [chapter builder](tools/chapters.py) extracts the text, Python cells, output streams and PNG figures. Run commands from the repository root.

```bash
python tools/chapters.py --check  # verify that saved notebooks and chapters agree
python tools/chapters.py          # render the existing saved outputs
python tools/chapters.py --run --only P03  # run one chapter and regenerate its Markdown
python tools/chapters.py --run    # execute all seven notebooks and regenerate all chapters
```

The `--run` option executes notebook code. Running all seven includes the optional C example. Review output before committing it. The [study guide](STUDY.md) includes the primary papers, software references and extensions for further study.
