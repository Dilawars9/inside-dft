"""Independent algebra, units and index checks for M06–M10."""
from pathlib import Path
import inspect
import json
import sys
import unittest

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from insidedft import linalg as la


class AdvancedFoundations(unittest.TestCase):
    def test_qr(self):
        A = np.array([[1j,1,2],[1,2,4],[2j,3,6.0000001],[0,1j,2j]])
        Q,R = la.gram_schmidt(A,2)
        np.testing.assert_allclose(Q@R,A,atol=1e-13)
        np.testing.assert_allclose(Q.conj().T@Q,np.eye(3),atol=1e-13)
        with self.assertRaises(ValueError):
            la.gram_schmidt(A[:,[0,1,1]])

    def test_jacobi(self):
        A = np.random.default_rng(7).normal(size=(11,6))
        A[:,-1] = A[:,0]+1e-9*A[:,-1]
        U,z,Vt = la.jacobi_svd(A)
        np.testing.assert_allclose((U*z)@Vt,A,atol=2e-13)
        np.testing.assert_allclose(U.T@U,np.eye(6),atol=2e-12)
        np.testing.assert_allclose(z,np.linalg.svd(A,compute_uv=False),atol=2e-13)
        with self.assertRaises(ValueError):
            la.jacobi_svd(np.zeros((3,2)))

    def test_eigenproblem(self):
        from scipy.linalg import eigh
        S = np.array([[1.,.2j],[-.2j,1.]])
        H = np.array([[1.,.4],[.4,3.]])
        e,C,_ = la.canonical_eigh(H,S)
        np.testing.assert_allclose(e,eigh(H,S,eigvals_only=True))
        np.testing.assert_allclose(C.conj().T@S@C,np.eye(2),atol=1e-13)
        e,C,X = la.canonical_eigh(H,np.diag([1.,1e-13]))
        self.assertEqual(C.shape,(2,1))
        np.testing.assert_allclose(e,[1])
        with self.assertRaises(ValueError):
            la.canonical_eigh(H,-S)

    def test_quadrature(self):
        r = np.linspace(-1.,3.,17)
        for k in range(4):
            expected = (3**(k+1)-(-1)**(k+1))/(k+1)
            self.assertAlmostEqual(la.simpson(r**k,.25),expected)
        with self.assertRaises(ValueError):
            la.simpson(r[:-1],.25)

    def test_density_product_rule(self):
        # f=x²+y+3z, at (2,1,-1). rho=2 f².
        ao = np.zeros((10,1,1))
        ao[:5,0,0] = [2,4,1,3,2]
        rho,g,lap = la.density_derivatives(ao,np.array([[2.]]))
        np.testing.assert_allclose(rho,[8])
        np.testing.assert_allclose(g[:,0],[32,8,24])
        np.testing.assert_allclose(lap,[4*(16+1+9+4)])

    def test_hessian(self):
        H = np.array([[1.,-1,4],[-1,2,3],[4,3,-2]])
        x = np.array([2.,1.,0.])
        _,g,Q = la.central_model(lambda x: 0.5*x@H@x,x,[.2,.01,.03])
        np.testing.assert_allclose(g,H@x,atol=1e-11)
        np.testing.assert_allclose(Q,H,atol=1e-10)
        with self.assertRaises(ValueError):
            la.central_model(lambda x: 0,x,[.2,0,.1])

    def test_rectangular_transformation(self):
        rng = np.random.default_rng(12)
        eri = rng.normal(size=(4,)*4)
        C = [rng.normal(size=(4,k))+1j*rng.normal(size=(4,k)) for k in [1,2,3,4]]
        ref = np.einsum("uvwx,up,vq,wr,xs->pqrs",eri,C[0].conj(),C[1],C[2].conj(),C[3])
        np.testing.assert_allclose(la.transform_eri(eri,*C),ref,atol=1e-11)

    def test_notebook_functions(self):
        groups = [(la.gram_schmidt,la.jacobi_svd),(la.canonical_eigh,),
                  (la.simpson,la.density_derivatives),(la.central_model,),(la.transform_eri,)]
        for i,functions in enumerate(groups,6):
            book, = (root/"notebooks").rglob(f"M{i:02}-*.ipynb")
            cells = json.loads(book.read_text())["cells"]
            joined = "\n".join("".join(c["source"]) for c in cells if c["cell_type"]=="code")
            for function in functions:
                self.assertIn(inspect.getsource(function).strip(),joined)
