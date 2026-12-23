"""Independent limits, directional derivatives, Libxc comparisons and teaching copies."""
import ast
import inspect
import json
from pathlib import Path
import sys
import unittest

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from insidedft import metahybrid as mh

try:
    from pyscf.dft import libxc
except ImportError:
    libxc = None


class TestRecipes(unittest.TestCase):
    def setUp(self):
        self.n = np.geomspace(.002,2.,23)
        self.s = self.n**(8/3)*np.linspace(.05,3,23)**2
        self.u = .3*(3*np.pi**2)**(2/3)*self.n**(5/3)
        self.t = self.s/(8*self.n)+self.u*np.linspace(.01,3,23)

    def test_teaching_copies(self):
        funcs = dict(inspect.getmembers(mh,inspect.isfunction))
        found = set()
        for i in range(25,30):
            path, = (root/"notebooks").rglob(f"{i}-*.ipynb")
            for cell in json.loads(path.read_text())["cells"]:
                if cell["cell_type"] != "code":
                    continue
                source = "".join(cell["source"])
                for node in ast.parse(source).body:
                    if isinstance(node,ast.FunctionDef) and node.name in funcs:
                        self.assertIn(inspect.getsource(funcs[node.name]).strip(),source)
                        found.add(node.name)
        self.assertEqual(found,set(funcs))

    def test_uniform_gas(self):
        n,u = self.n,self.u
        for recipe in (mh.tpss,mh.scan):
            x,c = recipe(n,0*n,u)
            np.testing.assert_allclose(x,-.75*(3*n/np.pi)**(1/3))
            np.testing.assert_allclose(c,mh.pw_end(n,False))
        np.testing.assert_allclose(mh.m06_2x(n,0*n,u)[0],.46*mh.pbe_x(n,0*n))

    def test_one_orbital(self):
        n,s = self.n,self.s
        np.testing.assert_allclose(mh.m06_2x(n,s,s/(8*n))[1],0,atol=1e-14)

    def test_switch(self):
        for corr in (True,False):
            np.testing.assert_allclose(mh.switch([0.,1.],corr),[1.,0.])
            pair = mh.switch([2.5,2.5+1e-10],corr,True)
            self.assertLess(abs(pair[0]-pair[1]),1e-8)
            self.assertAlmostEqual(mh.switch(0.,corr,True).item(),1.)

    def test_density_matrix_derivative(self):
        rng = np.random.default_rng(38)
        ao = rng.normal(size=(4,40,5))
        D = np.diag([.5,.4,.3,.2,.1])
        d = rng.normal(size=D.shape)
        d = (d+d.T)/2
        w = rng.uniform(size=40)
        for recipe in (mh.tpss,mh.scan,mh.m06_2x):
            def energy(dm):
                n,_,s,t = mh.fields(ao,dm)
                return (w*n)@sum(recipe(n,s,t))
            n,grad,s,t = mh.fields(ao,D)
            _,vn,vs,vt = mh.partials(recipe,n,s,t)
            V = sum(mh.matrix(ao,w,grad,vn,vs,vt))
            fd = (energy(D+1e-6*d)-energy(D-1e-6*d))/2e-6
            np.testing.assert_allclose(np.sum(V*d),fd,atol=3e-7,rtol=1e-7)

    def test_jk(self):
        rng = np.random.default_rng(119)
        U = rng.normal(size=(4,3,3))
        U = U+U.transpose(0,2,1)
        D = np.diag([2.,2.,0.])
        J,K = mh.jk(np.einsum("aij,akl->ijkl",U,U),D)
        np.testing.assert_allclose(J,sum(np.trace(m@D)*m for m in U))
        np.testing.assert_allclose(K,sum(m@D@m for m in U))

    @unittest.skipUnless(libxc,"Install PySCF to compare with Libxc")
    def test_meta_gga(self):
        n,s,t = self.n,self.s,self.t
        for name,recipe in [("TPSS",mh.tpss),("SCAN",mh.scan),
                            ("RSCAN",lambda *args:mh.scan(*args,True)),("M06-2X",mh.m06_2x)]:
            with self.subTest(name=name):
                ref,v,*_ = libxc.eval_xc(name,np.array([n,s**.5,n*0,n*0,t]),deriv=1)
                np.testing.assert_allclose(mh.partials(recipe,n,s,t),(ref,v[0],v[1],v[3]),
                                           atol=2e-8,rtol=2e-8)

    @unittest.skipUnless(libxc,"Install PySCF to compare with Libxc")
    def test_screened_hole(self):
        n = .1*np.ones(5)
        k = (3*np.pi**2*n)**(1/3)
        s = np.array([.02,.35,1.2,4.,18.])
        gx = 2*k*n*s
        ref = libxc.eval_xc("HSE06",np.array([n,gx,n*0,n*0]),deriv=0)[0]
        model = mh.hole_factor(s,0.,240)-.25*mh.hole_factor(s,.11/k,240)
        np.testing.assert_allclose(-3*k/(4*np.pi)*model+mh.pbe_c(n,gx*gx),ref,atol=1e-8,rtol=0)
        with self.assertRaises(ValueError):
            mh.hole_factor(0.,-.1)
