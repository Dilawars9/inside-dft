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
             "to activate the controls. Unlinked chapters are planned.",
             "## Choose a starting point"]
    routes = [
        ("Start with vectors", "M01 M02 M03 M04 M05 P01", "Recover the electron count of water."),
        ("Build a functional", "P03 P04 P05 01 02 03 04", "Compare your potential with Libxc."),
        ("Study exchange and dispersion", "01 02 05 06 09", "Separate local and nonlocal terms."),
        ("Follow a spin flip", "P02 03 07 08 10 11 12 13 14 15 16", "Track the reference and spin blocks."),
        ("Read a gradient or spectrum", "15 17 18 19", "Check state identity before interpreting energies.")]
    for title, keys, goal in routes:
        guide.append(f"**{title}**<br>\n" + " → ".join(link(k, ROOT) for k in keys.split()) + f"<br>\n{goal}")
    guide += ["## Find a subject", overview(ROOT),
              "Use the background column to revisit a prerequisite. For local runs see "
              "[installation](README.md#run-locally). The spin series has extra dependencies. "
              "Chapter 18 runs multiple gradient jobs. M01–M05 use small CPU calculations."]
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
               table([r for r in groups[0][3] if r[0] in books], ROOT))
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
