"""Analytic checks of T01–T05 and parity with the self-contained notebooks."""
import inspect
import json
from pathlib import Path
import sys
import unittest

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from insidedft import theory as th


class TheoryTests(unittest.TestCase):
    def test_ci_spin_trace_and_phase(self):
        C = np.array([[1,2j,0],[0,1,1j],[0,0,-1.]])/np.sqrt(8)
        D = th.ci_one_body(C,3,(1,1))
        np.testing.assert_allclose(D,C@C.conj().T+C.T@C.conj(),atol=2e-14)
        # Alpha strings 011 and 110 share orbital 1. Moving 0 to 2 crosses it.
        c = np.array([[1.],[0.],[1.]])/np.sqrt(2)
        np.testing.assert_allclose(th.ci_one_body(c,3,(2,0)),
                                   [[.5,0,-.5],[0,1,0],[-.5,0,.5]],atol=2e-14)
        with self.assertRaises(ValueError):
            th.ci_one_body(2*C,3,(1,1))

    def test_pbe_scaling_and_partials(self):
        r = np.array([.01,.1,1.,3.])
        s = .7*r**(8/3)
        f,fr,fs = th.pbe_x_partials(r,s)
        # At fixed reduced gradient, f scales as density to the 4/3 power.
        np.testing.assert_allclose(3*r*fr+8*s*fs,4*f,rtol=1e-13)
        a,b = .31*r,-.7*s
        h = 1e-5
        plus = th.pbe_x_partials(r+h*a,s+h*b)[0]
        minus = th.pbe_x_partials(r-h*a,s-h*b)[0]
        np.testing.assert_allclose((plus-minus)/(2*h),fr*a+fs*b,rtol=1e-9)
        with self.assertRaises(ValueError):
            th.pbe_x_partials(.1,-.1)

    def test_product_basis(self):
        rng = np.random.default_rng(5)
        a = rng.normal(size=(3,3))
        h = a+a.T
        eri = np.einsum("ij,kl->ijkl",h,h)
        H = th.two_electron_matrix(h,eri)
        # Apply to a product vector directly, without flattening the ERIs.
        x,y = rng.normal(size=(2,3))
        ref = np.outer(h@x,y)+np.outer(x,h@y)+np.outer(h@x,h@y)
        np.testing.assert_allclose(H@np.outer(x,y).ravel(),ref.ravel(),atol=1e-13)
        H2 = th.two_electron_matrix(h+.2*np.eye(3),eri)
        np.testing.assert_allclose(H2-H,.4*np.eye(9),atol=1e-14)

    def test_search_dual_bound(self):
        p = np.linspace(0,1,101)
        F = th.singlet_search(p,1,2,.4,2)
        np.testing.assert_allclose(F[[0,-1]],[1,2])
        self.assertTrue(np.all(np.diff(F,2)>0))
        for bias in [-3.,-.3,0.,1.]:
            e,Y = np.linalg.eigh([[1,.4],[.4,2+bias]])
            x = Y[1,0]**2
            self.assertAlmostEqual(th.singlet_search(x,1,2,.4,2)+bias*x,e[0])
            self.assertTrue(np.all(F+bias*p >= e[0]-1e-13))
        with self.assertRaises(ValueError):
            th.singlet_search(.5,1,2,.4,1)

    def test_pw_volume_derivative(self):
        n = np.logspace(-9,3,40)
        f,v = th.lda_pw92(n)
        self.assertTrue(np.all(v<f))
        def volume(x):
            return x*th.lda_pw92(x)[0]
        h = 1e-5*n
        np.testing.assert_allclose((volume(n+h)-volume(n-h))/(2*h),v,rtol=2e-9)
        with self.assertRaises(ValueError):
            th.lda_pw92([0.])

    def test_notebook_sources(self):
        kernels = [th.ci_one_body,th.pbe_x_partials,th.two_electron_matrix,
                   th.singlet_search,th.lda_pw92]
        for i,kernel in enumerate(kernels,1):
            book, = (root/"notebooks").rglob(f"T{i:02}-*.ipynb")
            cells = json.loads(book.read_text())["cells"]
            code = [c for c in cells if c["cell_type"]=="code"]
            self.assertTrue(any(inspect.getsource(kernel).strip() in "".join(c["source"]) for c in code))
            self.assertTrue(any("interactive" in c["metadata"].get("tags",[]) for c in code))
            self.assertTrue(any("image/png" in out.get("data",{}) for c in code for out in c["outputs"]))
            self.assertTrue(all(c["execution_count"] is not None for c in code))
            md = root/"chapters"/book.relative_to(root/"notebooks").with_suffix(".md")
            self.assertEqual(md.read_text().splitlines()[0],cells[0]["source"][0].strip())
