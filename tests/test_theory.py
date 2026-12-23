"""Analytic checks of T01–T10 and parity with the self-contained notebooks."""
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

    def test_hole_on_disjoint_sites(self):
        X = np.eye(2)
        C = np.array([[0.,1.],[1.,0.]])/np.sqrt(2.)
        partner,hx,hc = th.singlet_hole(C,X[0],X)
        np.testing.assert_allclose(partner,[0.,1.])
        np.testing.assert_allclose(hx,[-.5,-.5])
        np.testing.assert_allclose(hc,[-.5,.5])
        np.testing.assert_allclose(hx+hc,[-1.,0.],atol=1e-14)
        # One orbital doubly occupied gives no correlation hole.
        phi = np.array([1.,1j])/np.sqrt(2.)
        _,_,hc = th.singlet_hole(np.outer(phi,phi),X[0],X)
        np.testing.assert_allclose(hc,0,atol=1e-14)
        with self.assertRaises(ValueError):
            th.singlet_hole(np.diag([1.,0.]),X[1],X)

    def test_density_inverse(self):
        H = np.array([[0.,-1.],[-1.,0.]])
        Q = np.diag([-1.,1.])
        # Lower eigenvalue is -sqrt(1+b²). Its derivative is -b/sqrt(1+b²).
        for q in (-.85,0.,.4):
            b,y,F = th.constrained_ground(H,Q,q)
            self.assertAlmostEqual(b,-q/np.sqrt(1-q*q),places=10)
            self.assertAlmostEqual(F,-np.sqrt(1-q*q),places=11)
            self.assertAlmostEqual(y@Q@y,q,places=11)
        with self.assertRaises(ValueError):
            th.constrained_ground(H,Q,1.2)
        with self.assertRaises(RuntimeError):
            th.constrained_ground(0*H,Q,0.)

    def test_scaling_gradient_and_volume(self):
        xyz = np.array([[1.,0.,0.],[0.,2.,-1.]])
        w = np.array([.3,.7])
        r = np.exp(-np.sum(xyz**2,axis=1))
        fields = np.vstack((r,-2*xyz.T*r))
        gamma = 1.7
        x,v,d = th.uniform_scale(xyz,w,fields,gamma)
        np.testing.assert_allclose(d[0],gamma**3*np.exp(-gamma**2*np.sum(x*x,axis=1)))
        np.testing.assert_allclose(d[1:],-2*gamma**2*x.T*d[0])
        self.assertAlmostEqual(v@d[0],w@r)
        for expected,actual in zip((xyz,w,fields),th.uniform_scale(x,v,d,1/gamma)):
            np.testing.assert_allclose(expected,actual)
        with self.assertRaises(ValueError):
            th.uniform_scale(xyz,w,fields,0.)

    def test_gap_sign_and_constant(self):
        E = np.array([-2.,-3.,-3.25])
        results = th.gap_components(E,-.8,-.3)
        np.testing.assert_allclose(results,[1.,.25,.75,.5,.25])
        # Shift the potential by a constant per electron and add a nuclear offset.
        shifted = th.gap_components(E+4+.3*np.arange(1,4),-.5,0.)
        np.testing.assert_allclose(shifted[:2],[.7,-.05])
        np.testing.assert_allclose(shifted[2:],results[2:])

    def test_one_orbital_fractional_occupations(self):
        a = np.linspace(0,1,15)
        b = 1-a
        h,J = -.5,.625
        np.testing.assert_allclose(sum(th.one_orbital_terms(a,0.,h,J)),a*h)
        np.testing.assert_allclose(sum(th.one_orbital_terms(a,b,h,J)),h+J*a*b)
        with self.assertRaises(ValueError):
            th.one_orbital_terms(-.01,.5,h,J)

    def test_notebook_sources(self):
        kernels = [th.ci_one_body,th.pbe_x_partials,th.two_electron_matrix,
                   th.singlet_search,th.lda_pw92,th.singlet_hole,
                   th.constrained_ground,th.uniform_scale,th.gap_components,
                   th.one_orbital_terms]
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
