"""Run saved chapters in fresh Python kernels without writing notebook outputs."""
import argparse
import csv
import hashlib
import json
import os
import platform
import re
import sys
import tempfile
import time
import traceback
from importlib.metadata import distributions
from pathlib import Path

import nbformat
import numpy as np
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
# Label, value and absolute tolerance, in Eh except for the excitation in eV.
REFERENCES = {
    "01": [(r"Built-in PBE\s+", -1.161904374064, 2e-7)],
    "02": [(r"Libxc 402\s+", -76.384945273916, 2e-7),
           (r"VWN5 variant\s+", -76.347809486379, 2e-7)],
    "08": [(r"TDDFT roots \(eV\) \[\s*", 3.9934702, 2e-5)],
}


def check_results(key, stdout):
    for label, expected, tol in REFERENCES.get(key, []):
        match = re.search(label + r"([-+.\deE]+)", stdout)
        if not match:
            raise ValueError(f"Missing checkpoint {label}")
        np.testing.assert_allclose(float(match[1]), expected, atol=tol, rtol=0)
    if key == "33":
        source = (ROOT / "benchmarks/reactions-33.csv").read_text()
        expected = list(csv.reader(source.splitlines()))
        lines = stdout.splitlines()
        start = lines.index(source.splitlines()[0])
        rows = list(csv.reader(lines[start:start+len(expected)]))
        if [r[0] for r in rows] != [r[0] for r in expected]:
            raise ValueError("Reaction identities or order changed")
        def energies(table):
            return np.array([r[1:] for r in table[1:]], dtype=float)
        np.testing.assert_allclose(energies(rows), energies(expected), atol=5e-4, rtol=0)


def run(key, path):
    book = nbformat.read(path, as_version=4)
    for cell in book.cells:
        if cell.cell_type == "code":
            cell.outputs = []
            cell.execution_count = None
    with tempfile.TemporaryDirectory(prefix="inside-dft-") as work:
        client = NotebookClient(book, kernel_name="python3", timeout=600,
                                force_raise_errors=True, record_timing=False)
        client.execute(cwd=work)
    code = [c for c in book.cells if c.cell_type == "code" and c.source.strip()]
    if not code or any(c.execution_count is None for c in code):
        raise RuntimeError("Code cells left unexecuted")
    outputs = [o for c in code for o in c.outputs]
    if any(o.output_type == "error" for o in outputs):
        raise RuntimeError("Unexpected error output")
    stdout = "".join(o.text for o in outputs if o.get("name") == "stdout")
    check_results(key, stdout)
    if key == "08":
        print("Full response solver:", "shift-invert" if "Discarding unconverged" in stdout
              else "PySCF default")
    return len(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    args = parser.add_mutually_exclusive_group(required=True)
    args.add_argument("--only", nargs="+", help="Exact chapter IDs, for example 01 08 T05")
    args.add_argument("--all", action="store_true")
    parser.add_argument("--report", type=Path, help="Write a new JSON run record")
    options = parser.parse_args()
    if options.report and options.report.exists():
        parser.error("Choose a new report path")
    paths = {}
    for path in sorted((ROOT / "notebooks").rglob("*.ipynb")):
        if ".ipynb_checkpoints" in path.parts:
            continue
        key = path.stem.split("-")[0]
        if key in paths:
            parser.error(f"Duplicate chapter {key}")
        paths[key] = path
    selected = options.only or sorted(paths)
    if not selected or set(selected) - paths.keys() or len(set(selected)) != len(selected):
        parser.error("Supply unique, existing chapter IDs")
    for name in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
        os.environ[name] = "1"
    os.environ.pop("PYTHONOPTIMIZE", None)
    from pyscf.dft import libxc
    report = dict(python=sys.version, platform=platform.platform(), libxc=libxc.__version__,
                  packages={d.name:d.version for d in distributions()}, chapters={})
    print("Python", platform.python_version(), "Libxc", libxc.__version__, flush=True)
    failures = []
    for key in selected:
        path = paths[key]
        print(f"Running {path.stem}", flush=True)
        entry = dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        start = time.monotonic()
        try:
            entry["cells"] = run(key, path)
        except Exception as exc:
            traceback.print_exc()
            failures.append(key)
            entry["failure"] = type(exc).__name__
        entry["seconds"] = round(time.monotonic()-start, 2)
        report["chapters"][key] = entry
    if options.report:
        with options.report.open("x") as stream:
            json.dump(report, stream, indent=2, sort_keys=True)
    if failures:
        raise SystemExit(f"Failed {failures}")
    print(f"Passed {len(selected)} notebooks")


if __name__ == "__main__":
    main()
