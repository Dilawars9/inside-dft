"""Render executed notebooks as GitHub Markdown. Run with --check to detect drift."""
import argparse
import base64
from pathlib import Path
import re
import nbformat

root = Path(__file__).resolve().parents[1]
destination = root / "chapters"
alt = {
    "01": "Occupied and empty orbitals and electron density along the H₂ bond",
    "02": "Water total energy and orbital relaxation as the exact exchange fraction changes",
}


def render(path):
    book = nbformat.read(path, as_version=4)
    nbformat.validate(book)
    blocks = []
    figures = {}
    for cell in book.cells:
        if cell.cell_type == "markdown":
            # GitHub math fences keep TeX alignment and subscripts intact.
            text = re.sub(r"\$\$(.*?)\$\$", lambda m: "```math\n" + m[1].strip() + "\n```",
                          cell.source, flags=re.S)
            blocks.append(text.strip())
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
                        blocks.append(f"![{alt.get(path.stem[:2], 'Notebook figure')}]({name})")
                        continue
                    text = out.data["text/plain"]
                else:
                    raise ValueError(f"Unexpected output in {path.name}: {out.output_type}")
                blocks.append("```text\n" + "\n".join(line.rstrip() for line in text.rstrip().splitlines()) + "\n```")
        else:
            raise ValueError(f"Unsupported cell type {cell.cell_type}")
    blocks.append("[Return to the course](../README.md) · [Practice problems](../STUDY.md)")
    return {path.stem + ".md": ("\n\n".join(blocks) + "\n").encode(), **figures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--run", action="store_true", help="Reexecute locally before rendering")
    args = parser.parse_args()
    if args.check and args.run:
        parser.error("Use --check on saved outputs, or --run to regenerate them")
    for path in sorted((root / "notebooks").glob("*.ipynb")):
        if args.run:
            from nbclient import NotebookClient
            book = nbformat.read(path, as_version=4)
            NotebookClient(book, kernel_name="python3", timeout=180, record_timing=False).execute()
            book.metadata.pop("language_info", None)
            nbformat.write(book, path)
        for name, data in render(path).items():
            file = destination / name
            if args.check:
                if not file.exists() or file.read_bytes() != data:
                    raise SystemExit(f"Out of date: {name}")
            else:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_bytes(data)
        print(f"OK  {path.name}")


if __name__ == "__main__":
    main()
