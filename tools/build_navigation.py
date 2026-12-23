"""Build the roadmap and both sets of subject indexes from the same catalog."""
import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
COLAB = "https://colab.research.google.com/github/Dilawars9/inside-dft/blob/main/"
groups = []
titles = {}
for block in (ROOT / "tools/learning.txt").read_text().strip().split("\n\n"):
    heading, description, *rows = block.splitlines()
    folder, name = heading.removeprefix("# ").split(" | ")
    records = [row.split(" | ") for row in rows]
    for key, title, pre, objective in records:
        if key in titles:
            raise ValueError(f"Duplicate {key}")
        titles[key] = title
    groups.append((folder, name, description, records))

books = {}
for path in (ROOT/"notebooks").rglob("*.ipynb"):
    if ".ipynb_checkpoints" in path.parts:
        continue
    key = path.stem.split("-")[0]
    chapter = ROOT / "chapters" / path.relative_to(ROOT/"notebooks").with_suffix(".md")
    if not chapter.is_file() or key not in titles or key in books:
        raise ValueError(f"Check pair or identifier for {path}")
    books[key] = (chapter, path)


def relative(path, directory):
    return os.path.relpath(path, directory)


def link(key, directory):
    if key == "—":
        return "Begin here"
    if key not in titles:
        raise KeyError(key)
    return f"[{key}]({relative(books[key][0],directory)})" if key in books else key


def table(records, directory):
    lines = ["| Chapter | Background | Investigation | Notebook |",
             "|---|---|---|---|"]
    for key, title, pre, goal in records:
        name, access = f"{key} · {title}", "Planned"
        if key in books:
            md, nb = books[key]
            name = f"[{name}]({relative(md,directory)})"
            access = (f"[View]({relative(nb,directory)}) · "
                      f"[Colab]({COLAB}{nb.relative_to(ROOT)})")
        prereq = " ".join(link(k, directory) for k in pre.split())
        lines.append(f"| {name} | {prereq} | {goal} | {access} |")
    return "\n".join(lines)


def overview(directory):
    lines = ["| Part | Topic | Available |", "|---|---|---|"]
    for folder, name, _, records in groups:
        count = sum(row[0] in books for row in records)
        target = relative(ROOT/"chapters"/folder/"README.md", directory)
        lines.append(f"| {folder[:2]} | [{name}]({target}) | {count} of {len(records)} |")
    return "\n".join(lines)


def documents():
    guide = ["# Learning Inside DFT",
             "[Home](README.md) · [Theory](THEORY.md) · [Notation](NOTATION.md) · "
             "[Glossary](GLOSSARY.md) · [Exercises](STUDY.md) · [Reading](REFERENCES.md)",
             f"**{len(books)} of {len(titles)} chapters available.** Each linked title opens the full lesson. "
             "View shows saved results. Colab starts an independent notebook. Select Runtime → Run all "
             "to activate the controls. All ten subject indexes are linked below.",
             "## Choose a starting point"]
    routes = [
        ("Start with vectors", "M01 M02 M03 M04 M05 M06 M07 M08 M09 M10 P01", "Recover the electron count of water."),
        ("Learn quantum mechanics", "Q01 Q02 Q03 Q04 Q05 Q06 Q07 Q08 Q09 Q10 P01 P02", "Follow a wavefunction from probability and spin to a correlated molecular density."),
        ("Calculate a bond force", "M05 Q06 Q07 Q04", "Vary the trial space at fixed geometry, then vary the geometry and keep the overlap derivative."),
        ("Connect determinants to DFT", "Q05 Q08 Q09 Q10 P02 P05 01", "Build an antisymmetric state, recover the pair density and identify the information lost in the electron density."),
        ("Learn DFT theory", "Q10 P05 T01 T02 T03 T04 T05 T06 T07 T08 T09 T10 01", "Build a Kohn–Sham solver and test its assumptions against interacting states and exact constraints."),
        ("Explain the correlation energy", "Q08 Q10 T04 T06 T07 T08", "Separate the physical interaction hole from the energy obtained by integrating the coupling strength."),
        ("Understand molecular gaps and dissociation", "P02 P05 T07 T09 T10", "Use charged molecules and separated fragments to distinguish a potential step from errors in approximate energies."),
        ("Recover a potential", "T01 T03 T04", "Compare a potential that a basis cannot detect with one that selects a target density."),
        ("Implement the orbital equations", "M07 P04 T02 T05 01 02", "Build an LDA matrix, extend the derivative to a GGA and inspect the hybrid operator."),
        ("Connect a state to a property", "M02 M07 Q01 Q02 Q03 07", "Use energy differences and transition integrals to calculate a response."),
        ("Compare isotopes", "M08 M09 Q04 P04", "Separate boundary errors, potential errors and nuclear mass effects."),
        ("Understand the basis", "M03 M05 M06 M07 P01", "Decide whether a small residual implies an accurate orbital."),
        ("Build density derivatives", "M02 M04 M08 01 04", "Check a density gradient before entering the GGA and meta-GGA formulas."),
        ("Distinguish two derivatives", "M08 M09 P04 15 17", "Separate spatial density derivatives from nuclear energy gradients."),
        ("Read two-electron code", "M04 M05 M10 P02 P03 P04", "Identify the exchange permutation and reconstruct the energy."),
        ("Build a functional", "P03 P04 P05 01 02 03 04", "Compare your potential with Libxc."),
        ("Read functional source code", "T02 T05 01 20 21 22 23 24", "Follow exchange and correlation from scalar formulas to Libxc, matrix elements and a working Python callback."),
        ("Reconstruct double hybrids", "M10 Q09 22 27 31 32", "Transform occupied–virtual integrals, sum opposite and same spins and keep dispersion separate."),
        ("Study a hydrogen bond", "05 06 24 28 30 32", "Compare a density-pair kernel with atom-pair dispersion. Track the orbital and basis conventions."),
        ("Compare five functionals", "09 31 32 33", "Build balanced reaction energies, inspect paired errors and measure the cost of a complete calculation."),
        ("Build a hybrid meta-GGA", "04 25 26 27 28 29", "Derive the kinetic and Fock terms separately, distinguish global and screened exchange, then combine both derivatives for ammonia."),
        ("Compare gradient approximations", "T08 01 22 23 24 06", "Separate changes of the formula from changes of the density. Check whether a small energy contribution affects the potential."),
        ("Study exchange and dispersion", "01 02 05 06 09", "Separate local and nonlocal terms."),
        ("Follow a spin flip", "Q05 P02 03 07 08 10 11 12 13 14 15 16", "Track the reference and spin blocks."),
        ("Read a gradient or spectrum", "15 17 18 19", "Check state identity before interpreting energies.")]
    for title, keys, goal in routes:
        guide.append(f"**{title}**<br>\n" + " → ".join(link(k, ROOT) for k in keys.split()) + f"<br>\n{goal}")
    guide += ["## Check your understanding after M05",
              "Follow M06–M10 in order or choose a question below. Each notebook creates its own inputs.",
              "| Question | Try this before reading the result |\n|---|---|\n"
              + "\n".join(f"| {link(k, ROOT)} · {question} | {test} |" for k,question,test in [
                  ("M06","Can QR reconstruct an unreliable basis?","Compare the reconstruction and orthogonality errors, then inspect the second pass."),
                  ("M07","Does a small residual certify the right equation?","Evaluate the same eigenvectors with and without the overlap matrix."),
                  ("M08","What is missing from a bond-axis plot?","At the midpoint compare the axial second derivative with the full Laplacian."),
                  ("M09","When is the projected Hessian incomplete?","Hold the O–H lengths fixed and compare two predictions at a 14° displacement."),
                  ("M10","Can symmetry hide an exchange error?","Compare blocks (0,0) and (0,1), then repeat the energy sum with the core frozen.")]),
              "## Quantum mechanics experiments",
              "Use the controls after running each notebook. Write down a prediction before moving the slider.",
              "| Chapter | Change one quantity | What should survive? |\n|---|---|---|\n"
              + "\n".join(f"| {link(k,ROOT)} | {action} | {result} |" for k,action,result in [
                  ("Q01","Advance an equal-weight superposition by half a period.","The two energy populations stay equal while the right-side probability changes."),
                  ("Q02","Switch from overlapping orbital tests to perpendicular alternatives.","The state is fixed. Only the exclusive alternatives must sum to one."),
                  ("Q03","Vary relative phase at fixed energy populations.","The position distribution changes while the energy spread is fixed."),
                  ("Q04","Switch H₂ to D₂ at the same vibrational index.","The electronic potential and node count are unchanged. The level spacing changes."),
                  ("Q05","Take the coupled-spin phase from 0° to 180°.","Total z projection remains zero while triplet becomes singlet."),
                  ("Q06","Set the He exponent to 2, then to 1.6875.","The more diffuse orbital lowers the energy even though the nuclear charge stays fixed."),
                  ("Q07","Move the protons through 2.49 bohr separation.","The nuclear and electronic forces cancel at the minimum of the two-function curve."),
                  ("Q08","Move the fixed alpha electron from Li towards H.","The same-spin conditional density vanishes at the moving anchor. The integrated exchange hole stays at −1."),
                  ("Q09","Choose a new ket, then lower the magnitude cutoff by raising p.","More weak couplings can appear. Triple substitutions remain zero at every threshold."),
                  ("Q10","Compare LiH at 1.6 and 5.2 Å.","Two natural occupations approach one each. The trace stays at four.")]),
              "## DFT theory experiments",
              "Run the notebook in Colab, predict the result of one control change, then compare with the saved output.",
              "| Chapter | Change one quantity | What to check |\n|---|---|---|\n"
              + "\n".join(f"| {link(k,ROOT)} | {action} | {result} |" for k,action,result in [
                  ("T01","Stretch LiH from 1.6 to 5.2 Å.","Compare the correlated and restricted dipoles. Check the integrated charge before interpreting the bond line."),
                  ("T02","Turn off the gradient term and shrink the rotation step.","A persistent error reveals the missing part of the exchange derivative."),
                  ("T03","Reverse the sign of the bias on H₂.","The density reflects, the slope changes sign and the energy stays fixed."),
                  ("T04","Change the half-occupation and read the phase curve.","For one density the phase changes the repulsion. The lower envelope gives the constrained minimum."),
                  ("T05","Raise the water mixing fraction from 0.4 to 1.","Compare the energy with both residuals and check whether the run actually converged."),
                  ("T06","Place the reference electron at the left nucleus and stretch H₂.","The partner moves to the right while the exchange hole spans both centres. Check the full three-dimensional integrals."),
                  ("T07","Select a bias of 0.12 hartree and reduce the coupling.","Compare the site populations with and without potential adjustment. Inspect the midpoint density separately."),
                  ("T08","Compress water by a factor of two.","The electron count stays fixed. Kinetic energy quadruples, exchange doubles and correlation follows a different law."),
                  ("T09","Switch from H₂ at 6 bohr to F₂ and move across the integer.","Identify which slopes follow the charged-state energies. Only the site model supplies an exact step here."),
                  ("T10","Compare HF, PBE and PBE0 at 24 and 48 bohr.","Predict both molecular limits by doubling the corresponding atomic midpoint errors.")]),
              "## Local and semilocal experiments",
              "Start with one density and its derivatives, then test the full molecular calculation. "
              "Chapters 20–24 include all formulas needed by their own notebooks. "
              "Use the [NumPy implementations](src/insidedft/semilocal/__init__.py) for independent projects.",
              "| Chapter | Try this | What to test |\n|---|---|---|\n"
              + "\n".join(f"| {link(k,ROOT)} | {action} | {result} |" for k,action,result in [
                  ("20","Move the Fermi spheres to contact. Stretch H₂ separately.","Check the vanishing momentum overlap and the exchange residual of the frozen one-electron state."),
                  ("21","Change the sign of the spin polarization.","The energy is even. The two potentials swap. Compare the spin cost on the O₂ grid."),
                  ("22","Select C–O distances on either side of 1.24 Å.","The B88 and LYP contributions can have nonzero slopes near a minimum of the sum of all terms."),
                  ("23","Move the gradient marker through 0.1 at fixed density.","The small correction peaks in magnitude. Remove it and check the orbital derivative."),
                  ("24","Switch between revPBE and RPBE near 2.91 Å.","The exchange curves cross. The molecular ordering also depends on which gradients the dimer and fragments sample.")]),
              "## Meta-GGA and hybrid experiments",
              "Read 25 and 26 after 04. For a direct route to 29, combine the kinetic matrix of 25 with the restricted Fock contraction of 27. The [reusable formulas](src/insidedft/metahybrid/__init__.py) also appear inside the notebooks. Every slider uses cached data or a small local calculation.",
              "| Chapter | Experiment | How to interpret it |\n|---|---|---|\n"
              + "\n".join(f"| {link(k,ROOT)} | {action} | {result} |" for k,action,result in [
                  ("25","Vary α at fixed s. Compare the orbital derivative with and without the kinetic matrix.","Matching the energy alone leaves the kinetic derivative untested."),
                  ("26","Compare 35 and 65 radial shells at 302 directions. Toggle the correlation switch.","Read both the spread with rotation and the shift in the angular mean."),
                  ("27","Move from 25% to either endpoint of the exchange scan.","A fixed determinant gives the tangent. The relaxed energy drops below it."),
                  ("28","Compare zero screening, HSE06 and 0.6 inverse bohr.","The kernel weakens monotonically. The difference between two exchange energies can change sign."),
                  ("29","Compare opposite heights and add the five contributions at the planar geometry.","Reflection tests symmetry. A second grid tests integration. The path keeps N–H distances fixed.")]),
              "## Final four experiments",
              "Run 30 and 32 at 2.72 Å to compare the same nuclear geometry. Chapter 30 uses fixed RHF states. Chapter 32 optimizes a double-hybrid reference and tests ghost centers. For a like-for-like basis convention, select own fragment bases in 32. For the perturbation derivation, work through 31 first.",
              "| Chapter | Change one thing | Check your reasoning |\n|---|---|---|\n"
              + "\n".join(f"| {link(k,ROOT)} | {action} | {result} |" for k,action,result in [
                  ("30","Move from 2.72 to 3.2 Å.","Compare the refit residual with the VV10 contribution. Why does a shortcut work only at some distances?"),
                  ("31","Stretch N₂ from 1.098 to 2 Å.","Track excitation costs and the size of the doubles correction before interpreting the flatter curve."),
                  ("32","Switch counterpoise on, then set the same-spin weight to zero.","Identify the term that changes sign and the term independent of the ghost basis."),
                  ("33","Change MAE to RMS and CCSD(T) to CCSD.","Separate the sensitivity of the runner-up from the stability of the lowest MAE. Inspect the worst reaction.")]),
              "**Finish with an independent report.** Use the [reaction inputs](benchmarks/panel-33.json) and [saved energies](benchmarks/reactions-33.csv) to reconstruct the errors. State the basis, reference, grid, metric and cost budget. Predict the effect of dropping one reaction before calculating it. See [reusable code](src/insidedft/postscf/__init__.py) and [numerical checkpoints](benchmarks/README.md).",
              "## Find a subject", overview(ROOT),
              "Use the background column to revisit a prerequisite. For local runs see "
              "[installation](README.md#run-locally). The spin series has extra dependencies. "
              "Chapter 18 runs multiple gradient jobs. M01–M10 use small CPU calculations. M09 runs a scan of 41 independent water geometries. Q04 builds an 81-point H₂ curve on CPU and reuses it for both isotopes. Q10 solves 21 small full configuration interaction problems once and reuses the results when the slider moves. T09 computes three fluorine charge states on two grids. T10 builds six H₂ geometries before activating its controls."]
    for section in ["chapters", "notebooks"]:
        d = ROOT/section
        landing = [f"# {section.capitalize()}", "[Learning guide](../LEARNING.md) · [Home](../README.md)"]
        for i, (folder, name, description, rows) in enumerate(groups):
            sub = d/folder
            available = [r for r in rows if r[0] in books]
            heading = f"{folder[:2]} · {name}"
            if section == "chapters":
                guide += [f"## {heading}", description, table(rows, ROOT)]
            landing.append(f"- [{heading}]({folder}/README.md) · {len(available)} of {len(rows)} available")
            nav = ["[All subjects](../README.md)", "[Learning guide](../../LEARNING.md)",
                   "[Theory](../../THEORY.md)", "[References](../../REFERENCES.md)"]
            if i:
                nav.insert(0, f"[← Previous subject](../{groups[i-1][0]}/README.md)")
            if i+1 < len(groups):
                nav.append(f"[Next subject →](../{groups[i+1][0]}/README.md)")
            page = ["# "+heading, " · ".join(nav), description]
            if available:
                page += ["Open a chapter for the full derivation, View for saved outputs, or Colab to run it.",
                         table(available, sub)]
            if i == 0:
                page += ["[Reusable NumPy functions](../../src/insidedft/linalg/__init__.py) · "
                         "[Reference checks](../../benchmarks/README.md) · "
                         "[Molecular geometries](../../molecules/README.md)"]
            if folder == "02-quantum-mechanics":
                page += ["[Reusable quantum functions](../../src/insidedft/quantum/__init__.py) · "
                         "[Reference values](../../benchmarks/README.md) · "
                         "[Run the ten experiments](../../LEARNING.md#quantum-mechanics-experiments)"]
            if folder == "04-dft-theory":
                page += ["[DFT implementations](../../src/insidedft/theory/__init__.py) · "
                         "[Numerical checkpoints](../../benchmarks/README.md) · "
                         "[Ten experiments](../../LEARNING.md#dft-theory-experiments)"]
            if folder == "08-local-and-semilocal-functionals":
                page += ["[NumPy recipes](../../src/insidedft/semilocal/__init__.py) · "
                         "[Numerical checkpoints](../../benchmarks/README.md) · "
                         "[Interactive experiments](../../LEARNING.md#local-and-semilocal-experiments)"]
            if folder.startswith(("08-", "09-")):
                page += ["[Meta-GGA and hybrid experiments](../../LEARNING.md#meta-gga-and-hybrid-experiments) · "
                         "[Reusable formulas](../../src/insidedft/metahybrid/__init__.py)"]
            if folder.startswith(("09-", "10-")):
                page += ["[Four experiments](../../LEARNING.md#final-four-experiments) · "
                         "[Reusable functions](../../src/insidedft/postscf/__init__.py) · "
                         "[Reaction energies](../../benchmarks/reactions-33.csv)"]
            if len(available) < len(rows):
                page += ["## Planned", "\n".join(f"- {k} · {t}" for k,t,_,_ in rows if k not in books)]
            yield sub/"README.md", "\n\n".join(page)
        yield d/"README.md", "\n\n".join(landing)
    yield ROOT/"LEARNING.md", "\n\n".join(guide)
    readme = ROOT/"README.md"
    start, end = "<!-- learning:start -->", "<!-- learning:end -->"
    before, tail = readme.read_text().split(start)
    _, after = tail.split(end)
    summary = (f"**{len(books)} chapters available · {len(titles)} in the full learning plan**\n\n"
               + overview(ROOT) + "\n\n### Mathematical foundations\n\n" +
               table([r for r in groups[0][3] if r[0] in books], ROOT) +
               "\n\n### Quantum mechanics\n\n"
               "[Ten interactive experiments](LEARNING.md#quantum-mechanics-experiments) · "
               "[Quantum mechanics index](chapters/02-quantum-mechanics/README.md)\n\n" +
               table([r for r in groups[1][3] if r[0] in books], ROOT))
    t_start, t_end = "<!-- theory:start -->", "<!-- theory:end -->"
    pre, rest = after.split(t_start)
    _, post = rest.split(t_end)
    theory = ("### DFT theory\n\n[Ten interactive experiments](LEARNING.md#dft-theory-experiments) · "
              "[Theory index](chapters/04-dft-theory/README.md) · "
              "[Reusable code](src/insidedft/theory/__init__.py)\n\n" +
              table([r for r in groups[3][3] if r[0] in books], ROOT))
    after = pre+t_start+"\n"+theory+"\n"+t_end+post
    s_start, s_end = "<!-- semilocal:start -->", "<!-- semilocal:end -->"
    pre, rest = after.split(s_start)
    _, post = rest.split(s_end)
    semilocal = ("### Local and semilocal functionals\n\n"
                 "[Interactive experiments](LEARNING.md#local-and-semilocal-experiments) · "
                 "[Chapter index](chapters/08-local-and-semilocal-functionals/README.md) · "
                 "[NumPy recipes](src/insidedft/semilocal/__init__.py)\n\n" +
                 table([r for r in groups[7][3] if r[0] in books], ROOT))
    semilocal += ("\n\n### Hybrid and double-hybrid functionals\n\n"
                  "[Meta-GGA and hybrid experiments](LEARNING.md#meta-gga-and-hybrid-experiments) · "
                  "[Chapter index](chapters/09-hybrid-and-double-hybrid-functionals/README.md) · "
                  "[Reusable formulas](src/insidedft/metahybrid/__init__.py)\n\n" +
                  table([r for r in groups[8][3] if r[0] in books], ROOT))
    semilocal += ("\n\n### Benchmarking\n\n"
                  "[Final four experiments](LEARNING.md#final-four-experiments) · "
                  "[Reaction inputs](benchmarks/panel-33.json) · [Saved energies](benchmarks/reactions-33.csv) · "
                  "[Reusable calculations](src/insidedft/postscf/__init__.py)\n\n" +
                  table([r for r in groups[9][3] if r[0] in books], ROOT))
    after = pre+s_start+"\n"+semilocal+"\n"+s_end+post
    yield readme, before+start+"\n"+summary+"\n"+end+after


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for file, content in documents():
        data = content.rstrip()+"\n"
        if args.check:
            if not file.exists() or file.read_text() != data:
                raise SystemExit(f"Regenerate {file.relative_to(ROOT)}")
        else:
            file.parent.mkdir(parents=True,exist_ok=True)
            file.write_text(data)
    print(f"{len(books)} published pairs, {len(titles)} roadmap entries, {len(groups)} subjects")
