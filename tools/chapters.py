"""Render executed notebooks as GitHub Markdown. Run with --check to detect drift."""
import argparse
import base64
from pathlib import Path
import re
import nbformat

root = Path(__file__).resolve().parents[1]
destination = root / "chapters"
alt = {
    "30": "Hydrogen fluoride interaction curves and the change of individual terms from ωB97X to ωB97X-V",
    "31": "Nitrogen stretch with and without the B2PLYP doubles correction and the largest amplitude",
    "32": "DSD-BLYP dimer interaction and reference, opposite-spin, same-spin and D3 contributions",
    "33": "Signed errors on eight reactions and measured time versus error for five functionals",
    "25": "TPSS exchange versus iso-orbital indicator and the distribution of electrons in bent water",
    "26": "SCAN and rSCAN interpolation weights and acetylene orientation errors on a fixed grid",
    "27": "Orbital relaxation energy and LiF orbital gap versus global exact exchange fraction",
    "28": "Screened fraction of the Coulomb operator and the hybrid correction in ethylene",
    "29": "Constrained ammonia inversion energy and its decomposition into five contributions",
    "20": "Overlap of Fermi spheres and local versus orbital exchange along the H₂ bond",
    "21": "Correlation per electron and spin potentials of VWN and PW92 at fixed density",
    "22": "B88 and LYP contributions to a formaldehyde carbonyl stretch and the BLYP energy curve",
    "23": "PW91 enhancement and two correlation corrections at different gradients and densities",
    "24": "Exchange enhancement and counterpoise-corrected water dimer interaction curves",

    "T06": "Conditional electron density and exchange and correlation holes along the H₂ bond",
    "T07": "Fixed site occupations, interaction integrand and density-restoring bias along the adiabatic connection",
    "T08": "Coordinate-scaled water density and exchange and correlation energies under compression",
    "T09": "Electron addition and removal slopes and the separation of fundamental and orbital gaps",
    "T10": "Fractional-charge and fractional-spin errors in hydrogen compared with molecular dissociation limits",
    "T01": "LiH density, its change from RHF and accumulated electron transfer at a selected bond length",
    "T02": "Water exchange energy along an orbital rotation and finite difference errors with both terms or just the local term",
    "T03": "Electronic energy and variational upper bounds for H₂ under a charge bias, with the bond density",
    "T04": "Constrained singlet energy, supporting potential and a fixed-density pair-amplitude phase scan in H₂",
    "T05": "Energy and orbital residual histories for different mixing fractions in the water Kohn–Sham solver",
    "Q06": "Variational hydrogen and helium energies as the trial orbitals change size",
    "Q07": "H₂⁺ energy curves and nuclear and electronic contributions to the bond force",
    "Q08": "Conditional densities around a fixed alpha electron and the same-spin exchange hole in LiH⁺",
    "Q09": "LiH⁺ Hamiltonian couplings and allowed substitutions from the selected determinant",
    "Q10": "Natural occupations and correlation in LiH as the bond stretches",
    "Q01": "H₂⁺ wavefunction density along the bond and probability of finding the electron on the right",
    "Q02": "Nonorthogonal measurement directions and projection probabilities for HeH⁺",
    "Q03": "Energy outcomes and the spread of the H₂⁺ position distribution",
    "Q04-1": "Hydrogen radial functions and their probability densities for the first three s states",
    "Q04-2": "A vibrational state and its probability density on the shared H₂ and D₂ potential",
    "Q05": "Angular momentum probabilities, rotating spin and the singlet and triplet sectors",
    "M06": "Water basis singular values and orthogonality errors as two columns coincide",
    "M07": "H₂⁺ potential curves and axial probability density at the selected separation",
    "M08": "Hydrogen radial distribution and bond-axis density derivatives for H₂",
    "M09": "Water bending energy, local predictions and curvature corrections",
    "M10": "Direct and exchange integrals and MP2 pair contributions in LiH",
    "M01": "Water bond vectors and nuclear repulsion along a fixed-length bend",
    "M02": "Relative phase, interference density and one-electron energy in hydrogen",
    "M03": "Small-basis projections and residuals for the hydrogen molecule",
    "M04": "Rotating water in space and redistributing its orbital dipoles",
    "M05": "Benzene pi levels, orbital amplitudes and bond orders",
    "10": "Spin-resolved spectra of hydrogen and lithium hydride",
    "11": "Open-shell subspace overlaps along ethylene torsion",
    "12": "Spin content of the water response roots",
    "13": "Convergence of transverse spin response and the effect of backward amplitudes",
    "14": "Spin closure of the four open shells and water root energies",
    "15": "Separate response and spin-pairing matrices for lithium hydride",
    "16": "Signed changes to the triplet response matrix by spin block",
    "17": "Numerical derivative errors on two water surfaces",
    "18": "Energy surfaces and gaps along distorted ethylene scans",
    "19": "Spin-orbit fine structure in water and core excitations of hydrogen cyanide",
    "03": "Spin densities along triplet oxygen and the effect of omitting the mixed gradient",
    "04": "Kinetic energy densities, iso-orbital indicator and r²SCAN interpolation",
    "05": "Exchange fraction against separation and exchange energy under screening",
    "06": "Frozen argon pair energy, asymptotic coefficient and effective exponent",
    "07": "Field response and convergence of finite differences for carbon monoxide",
    "08": "Vertical singlet excitations of formaldehyde in TDA and full TDDFT",
    "09": "Training and held-out reaction errors of a modified PBE exchange functional",
    "P01": "Diffuse orbital conditioning on water and the effect of two kinds of benzene orbital rotation",
    "P02": "H₂ dissociation energies, natural occupations and unrestricted spin contamination",
    "P03": "Water basis-set convergence and estimated tensor storage for benzene and naphthalene",
    "P04": "Convergence of plain iteration, damped iteration and DIIS for water and ammonia",
    "P05": "Fractional charge in hydrogen and the cost of localizing the electron in H₂⁺",
    "01": "Occupied and empty orbitals and electron density along the H₂ bond",
    "02": "Water total energy and orbital relaxation as the exact exchange fraction changes",
}


def github_math(text):
    """Keep GitHub's Markdown layer from rewriting TeX before MathJax sees it."""
    def display(m):
        # A terminal double backslash otherwise gains a third slash in the HTML.
        tex = m[1].strip().replace("\\\\\n", "\\\\[0pt]\n")
        return "```math\n" + tex + "\n```"

    def inline_tex(expr):
        # Literal inequalities can become double-escaped HTML entities.
        tex = expr.replace("<", r"\lt ").replace(">", r"\gt ")
        return "$`" + tex + "`$" if re.search(r"[\\_*]", tex) else "$" + expr + "$"

    return re.sub(r"\$\$(.*?)\$\$|\$([^$\n`]+)\$",
                  lambda m: display(m) if m[1] is not None else inline_tex(m[2]), text, flags=re.S)


def render(path):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    blocks = []
    figures = {}
    for cell in book.cells:
        if cell.cell_type == "markdown":
            # GitHub can mistake a bare less-than sign followed by a letter for HTML.
            for formula in re.findall(r"\$\$(.*?)\$\$", cell.source, flags=re.S):
                if re.search(r"<[a-zA-Z]", formula):
                    raise ValueError(f"Use a LaTeX less-than command in {path.name}, cell {cell.id}")
            blocks.append(github_math(cell.source).strip())
        elif cell.cell_type == "code":
            if cell.execution_count is None:
                raise ValueError(f"Run all cells in {path} first")
            blocks.append("```python\n" + cell.source.rstrip() + "\n```")
            for out in cell.outputs:
                if out.output_type == "stream":
                    text = out.text
                elif out.output_type in ("display_data", "execute_result"):
                    if "image/png" in out.data:
                        name = f"figures/{path.stem}-{len(figures)+1}.png"
                        figures[name] = base64.b64decode(out.data["image/png"])
                        key = path.stem.split("-")[0]
                        caption = alt.get(f"{key}-{len(figures)}",alt.get(key,"Notebook figure"))
                        blocks.append(f"![{caption}]({name})")
                        continue
                    text = out.data["text/plain"]
                else:
                    raise ValueError(f"Unexpected output in {path.name}: {out.output_type}")
                blocks.append("```text\n" + "\n".join(line.rstrip() for line in text.rstrip().splitlines()) + "\n```")
        else:
            raise ValueError(f"Unsupported cell type {cell.cell_type}")
    if path.stem.startswith("P"):
        blocks.append("[Reading guide](../REFERENCES.md) · [BibTeX](../REFERENCES.bib)")
    elif path.stem.startswith(("01-", "02-")):
        blocks.append("[Return to the course](../README.md) · [Practice problems](../STUDY.md)")
    return {path.stem + ".md": ("\n\n".join(blocks) + "\n").encode(), **figures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", nargs="+", help="Run one or more prefixes such as M06 M07")
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", action="store_true", help="Reexecute locally before rendering")
    args = parser.parse_args()
    if args.check and args.run:
        parser.error("Use --check on saved outputs, or --run to regenerate them")
    paths = sorted(p for p in (root / "notebooks").rglob("*.ipynb")
                   if p.stem.startswith(tuple(args.only or [""])))
    if not paths:
        parser.error("No matching notebooks")
    for path in paths:
        if args.run:
            from nbclient import NotebookClient
            book = nbformat.read(path, as_version=4)
            NotebookClient(book, kernel_name="python3", timeout=180, record_timing=False).execute()
            book.metadata.pop("language_info", None)
            # Keep static plots portable. Recreate live controls only on Run all.
            if any("interactive" in c.metadata.get("tags", []) for c in book.cells):
                book.metadata.pop("widgets", None)
                for cell in book.cells:
                    if "interactive" in cell.metadata.get("tags", []):
                        if any(o.output_type == "error" or o.output_type == "stream"
                               for o in cell.outputs):
                            raise RuntimeError(f"Inspect widget output in {path}")
                        cell.outputs = []
            nbformat.write(book, path)
        for name, data in render(path).items():
            file = destination / path.parent.relative_to(root / "notebooks") / name
            if args.check:
                if not file.exists() or file.read_bytes() != data:
                    raise SystemExit(f"Out of date: {name}")
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
        print(f"OK  {path.name}")


if __name__ == "__main__":
    main()
