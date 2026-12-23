"""Regression checks for public paths, guide math, notebook solvers and replays."""
import ast
import json
import re
import unittest
from pathlib import Path

import numpy as np

from tools.build_navigation import books, titles
from tools.check_math import formulas
from tools.replay import check_results

ROOT = Path(__file__).resolve().parents[1]


class Validation(unittest.TestCase):
    def test_published_paths(self):
        published = (ROOT / "tools/published.txt").read_text().splitlines()
        self.assertGreaterEqual(len(set(published)), 68)
        for stem in published:
            key = Path(stem).name.split("-")[0]
            self.assertEqual(books[key], (ROOT / "chapters" / (stem+".md"),
                                          ROOT / "notebooks" / (stem+".ipynb")))
        self.assertTrue(books.keys() <= titles.keys())

    def test_guide_math(self):
        for name in ("NOTATION.md", "STUDY.md", "THEORY.md"):
            text = (ROOT/name).read_text()
            parsed = [tex for _,tex,_ in formulas(text, name)]
            self.assertTrue(parsed)
            if name == "NOTATION.md":
                for expr in (r"\mathrm{bohr}^{-2}", r"\mathrm{bohr}^{-1}", r"\gamma\gt 1", r"n\gt 0"):
                    self.assertIn(expr, parsed)
            if name == "THEORY.md":
                self.assertIn(r"\mathrm{Tr}(V_{xc}\,\delta D)", parsed)
                self.assertTrue(any(r"D=C\,\mathrm{diag}(n)C^\dagger" in tex for tex in parsed))

    def test_math_failures(self):
        for expr in [r"bohr$^{-2}$", r"$a\,b$", "$x>y$", "$`n&gt;0`$", "$x", "```math\nx",
                     "$`A&B`$", "```math\n\\mu<\\nu\n```"]:
            with self.subTest(expr=expr), self.assertRaises(ValueError):
                list(formulas(expr, "test"))

    def test_citation_keys(self):
        bib = (ROOT/"REFERENCES.bib").read_text()
        keys = re.findall(r"^@\w+\{([^,]+),",bib,re.M)
        self.assertEqual(len(keys),len(set(keys)))
        self.assertGreaterEqual(len(keys),100)
        cited = set(re.findall(r"`([^`\n]+)`",(ROOT/"REFERENCES.md").read_text()))
        self.assertFalse(set(keys)-cited)

    def test_replay_guards(self):
        with self.assertRaises(AssertionError):
            check_results("08","TDDFT roots (eV) [4.019007]")
        saved = (ROOT/"benchmarks/reactions-33.csv").read_text()
        check_results("33",saved)
        rows = saved.splitlines()
        rows[1] = rows[1].rsplit(",",1)[0]+",0.0"
        with self.assertRaises(AssertionError):
            check_results("33","\n".join(rows))

    def test_shift_invert_even_when_native_solver_converges(self):
        # Independent stable diagonal blocks give exact roots sqrt(a²-b²).
        from scipy.sparse.linalg import eigs
        book = json.loads(books["08"][1].read_text())
        function, = [node for c in book["cells"] if c["cell_type"] == "code"
                     for node in ast.parse("".join(c["source"])).body
                     if isinstance(node, ast.FunctionDef) and node.name == "shift_invert_roots"]
        namespace = dict(size=12, no=3, nv=4, np=np, eigs=eigs)
        exec(compile(ast.Module(body=[function], type_ignores=[]),"08-tddft","exec"), namespace)
        a = np.linspace(1.,4.,12)
        b = np.full_like(a,.3)
        w, pairs = namespace["shift_invert_roots"](np.diag(a),np.diag(b),6)
        np.testing.assert_allclose(w,np.sqrt(a*a-b*b)[:6],atol=1e-10,rtol=0)
        for omega,(x,y) in zip(w,pairs):
            self.assertAlmostEqual(np.sum(x*x-y*y),.5)
            np.testing.assert_allclose((a-omega)*x.ravel()+b*y.ravel(),0,atol=1e-10)
            np.testing.assert_allclose(b*x.ravel()+(a+omega)*y.ravel(),0,atol=1e-10)
