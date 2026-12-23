# Reproduce and verify Inside DFT

[Learning guide](LEARNING.md) · [Numerical checkpoints](benchmarks/README.md) · [Notebook index](notebooks/README.md) · [Contributing](CONTRIBUTING.md)

Use the [PBE chapter](chapters/01-density-to-pbe.md) for a short end-to-end check. The commands below leave saved notebooks, figures and Markdown untouched. The publication command `python tools/chapters.py --run` rewrites those files.

## Start with a clean environment

From the repository root, create an isolated Python 3.12 environment. The reference constraints pin the scientific and notebook packages exercised in the course. Install the spin requirements for a full replay.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-spin.txt -c environments/reference.txt
python -m pip check
python tools/replay.py --only 01 02 08
```

For the base chapters use `requirements.txt` in the same command. The [reference constraints](environments/reference.txt) include optional packages and only constrain those requested. Chapter 13 retrieves the checksum-verified PySCF-Forge 1.1.1 source. Offline users can follow [its setup instructions](chapters/13-transverse-kernel.md) and set `INSIDE_DFT_FORGE` to the absolute path of the unpacked source directory containing `pyscf`. OpenQP chapters launch local subprocesses. Chapter 02 runs its optional C example when a compiler and the Libxc headers and library are available.

## Choose a check

| Goal | Command |
|---|---|
| Verify Markdown and figures against saved notebooks | `python tools/chapters.py --check` |
| Verify the learning roadmap and topic indexes | `python tools/build_navigation.py --check` |
| Check internal targets, figures and Colab URLs | `python tools/validate_links.py` |
| Test numerical functions, chapter paths, citation keys and guide equations | `python -m unittest discover -s tests` |
| Check plot callbacks without a display | `python tools/test_controls.py` |
| Replay the corrected scientific examples | `python tools/replay.py --only 08 30 31 32 33` |
| Run every chapter with a new JSON report | `python tools/replay.py --all --report run.json` |

Each replay starts a fresh Jupyter kernel in a temporary directory, clears the old outputs in memory, executes the code cells and checks for errors and missed cells. The runner sets the OpenMP, OpenBLAS and MKL thread counts to one. It continues after a failed chapter and returns a failing exit code at the end. Use a fresh filename for each report. The report records the Python version, platform, packages, Libxc version, notebook file digests, cell counts, elapsed times and failures. Use a matching revision when comparing digests.

The runner also checks selected independent numerical checkpoints. For 01 and 02 it checks total energies within 0.0000002 hartree. For 08 it checks the first dense singlet excitation within 0.00002 eV. For 33 it compares the order and all 56 reaction energies in the [reference CSV](benchmarks/reactions-33.csv) within 0.0005 kcal/mol. The other calculations rely on their embedded checks and the test suite. The [checkpoint table](benchmarks/README.md) gives additional comparison targets.

## Reproduce the Chapter 08 compatibility check

The [formaldehyde example](chapters/08-tddft.md) computes six TDA and six full-response excitations. Some builds with NumPy 2.5.5 and SciPy 1.18.1 returned unconverged full-response roots. In that case the example discards them and uses shift-invert iteration on the independently constructed PySCF matrices. This explicit-matrix route is practical at the scale of this lesson. Every accepted root must pass the matrix-free residual, normalization, energy and oscillator-strength checks. The expected lowest full-response energy is 3.99347 eV. Treat a failed check as a calculation failure.

To compare against the original NumPy 1.26.4 and SciPy 1.13.1 pair, use a separate environment in a new shell.

```bash
python3.12 -m venv .venv-08
source .venv-08/bin/activate
python -m pip install -r requirements.txt -c environments/chapter08.txt
python -m pip check
python tools/replay.py --only 08
```

Both numerical environments can reproduce the lesson. Which iterative path runs can depend on the platform. The tests also exercise the retry against a problem with known eigenvalues and nonzero backward coupling.

## Check mathematical rendering

Use Node.js and npm alongside the notebook environment. The first command checks Markdown boundaries and exports the TeX. The second stage uses MathJax to parse it. A raw equation can parse correctly while GitHub changes its meaning. Inspect the rendered page after changing a guide.

```bash
work=$(mktemp -d)
python tools/check_math.py > "$work/math.json"
npm install --ignore-scripts --no-save --prefix "$work" mathjax-full@3.2.2
NODE_PATH="$work/node_modules" node tools/mathjax.cjs < "$work/math.json"
```

Keep ordinary TeX in notebook Markdown cells. For standalone Markdown guides, use fenced math blocks and GitHub’s protected inline math syntax for expressions with backslashes, subscripts or inequalities. Include units and exponents inside the same expression. The [chapter renderer](tools/chapters.py) provides the conversion in `github_math`.

After pushing a revision, compare GitHub’s public HTML with the source using `python tools/check_published_math.py THEORY.md NOTATION.md STUDY.md chapters/08-tddft.md`. The command requires internet access and compares the current commit with the local files. If GitHub changes its page format or returns a rate limit, inspect the page directly. This optional check is separate from offline validation.

## Continuous validation

The [workflow](.github/workflows/validation.yml) checks every push and pull request. It runs the static checks, unit tests, MathJax and Chapters 01, 02, 08 and 30–33. A second job repeats 08 with the original numerical pair. Monday’s scheduled job and manual runs additionally replay the entire collection and exercise the interactive plots. Download the JSON records from the [Actions runs](https://github.com/Dilawars9/inside-dft/actions/workflows/validation.yml). Hosted Colab execution and visual inspection of the live controls remain separate checks.

For Linux x86-64 and Python 3.12 the workflow installs exact resolved package versions from the [reference environment](environments/linux-py312.txt) and the [Chapter 08 comparison environment](environments/linux-py312-08.txt). To refresh these files after a deliberate dependency update, run the following with uv and inspect the resulting package changes.

```bash
uv pip compile --python-version 3.12 --python-platform x86_64-unknown-linux-gnu --no-header --no-annotate -c environments/reference.txt requirements-spin.txt -o environments/linux-py312.txt
uv pip compile --python-version 3.12 --python-platform x86_64-unknown-linux-gnu --no-header --no-annotate -c environments/chapter08.txt requirements.txt -o environments/linux-py312-08.txt
```

## Scientific limits

A passing replay checks reproducibility for fixed inputs and tolerances. [Chapter 17](chapters/17-mrsf-gradients.md) documents residual differences between analytic and displaced gradients. Its finite-difference test covers selected components. [Chapter 16](chapters/16-nc-cv-mrsf.md) verifies the response algebra using a control Hamiltonian. The [benchmark](chapters/10-benchmarking/33-functional-benchmarking.md) uses a small finite basis and shared molecular species. Keep these limits visible when building on the examples.
