"""Independent checks for the numerical kernels and the inline teaching copies."""
import inspect
import json
from pathlib import Path
import sys
import unittest
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from insidedft import linalg as la


class Foundations(unittest.TestCase):
    def test_angle(self):
        a = [1,0,0]
        for t in [1e-9,1.2,np.pi-1e-9]:
            self.assertAlmostEqual(la.bond_angle(a,[np.cos(t),np.sin(t),0]),t,places=13)
        with self.assertRaises(ValueError):
            la.bond_angle(a,[0,0,0])

    def test_phase(self):
        for s in [-.3,0,.8]:
            S = np.array([[1,s],[s,1]])
            for phi in np.linspace(0,2*np.pi,11):
                c = la.phase_pair(phi,s)
                self.assertAlmostEqual(np.vdot(c,S@c),1)
        with self.assertRaises(ValueError):
            la.phase_pair(np.pi,1.)

    def test_projection(self):
        X = np.array([[1,1j],[2,3],[0,1]])
        target = np.array([1j,1,2])
        a = la.project_basis(X.conj().T@X, X.conj().T, target)
        np.testing.assert_allclose(a,np.linalg.lstsq(X,target,rcond=None)[0])
        np.testing.assert_allclose(X.conj().T@(target-X@a),0,atol=1e-13)

    def test_rotations(self):
        U = np.array([[1,1j],[1j,1]])/np.sqrt(2)
        D = la.rotate_density(np.eye(2),[2,2],U)
        np.testing.assert_allclose(D,2*np.eye(2),atol=1e-14)
        D = la.rotate_density(np.eye(2),[2,0],U)
        np.testing.assert_allclose(D,[[1,-1j],[1j,1]])

    def test_benzene(self):
        e,V = np.linalg.eigh(la.huckel(6,ring=True))
        np.testing.assert_allclose(e,[-2,-1,-1,1,1,2])
        D = 2*V[:,:3]@V[:,:3].T
        np.testing.assert_allclose(D[0,[1,5]],2/3)
        np.testing.assert_array_equal(la.huckel(6,ring=True,closing=0),la.huckel(6))

    def test_notebook_copies(self):
        for i,f in enumerate([la.bond_angle,la.phase_pair,la.project_basis,
                              la.rotate_density,la.huckel],1):
            book, = (root/"notebooks").rglob(f"M{i:02}-*.ipynb")
            joined = "\n".join("".join(c["source"]) for c in json.loads(book.read_text())["cells"]
                               if c["cell_type"] == "code")
            self.assertIn(inspect.getsource(f).strip(),joined)
