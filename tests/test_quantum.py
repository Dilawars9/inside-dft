"""Q01–Q05. Independent analytical checks and parity with the teaching copies."""
import inspect
import json
from pathlib import Path
import sys
import unittest
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from insidedft import quantum as qm


class QuantumTests(unittest.TestCase):
    def test_phase_against_half_space(self):
        a = qm.two_state(np.pi/2,np.linspace(0,2*np.pi,5))
        np.testing.assert_allclose((abs(a)**2).sum(axis=1),1)
        right = np.array([[.5,.4],[.4,.5]])
        p = np.einsum("ti,ij,tj->t",a.conj(),right,a)
        np.testing.assert_allclose(p,[.9,.5,.1,.5,.9])

    def test_nonorthogonal_projection(self):
        # Compare the metric result with a Euclidean least-squares fit.
        X = np.array([[1,2j,0],[.3,1,.2],[.1,0,1],[.2,0,.1j]])
        S = X.conj().T@X
        B = np.array([[1,2j],[2,0],[0,-1j]])
        P = qm.metric_projector(B,S)
        c = np.array([1j,2,-1])
        ref = np.linalg.lstsq(X@B,X@c,rcond=None)[0]
        np.testing.assert_allclose(P@c,B@ref,atol=2e-13)
        np.testing.assert_allclose(P@P,P,atol=2e-13)
        np.testing.assert_allclose(P.conj().T@S,S@P,atol=2e-13)

    def test_spread(self):
        amp = np.array([1,1j])/np.sqrt(2)
        np.testing.assert_allclose(qm.spectral_moments([2.,6.],amp),[4,2])
        np.testing.assert_allclose(qm.spectral_moments([4.,4.],amp),[4,0],atol=1e-14)
        with self.assertRaises(ValueError):
            qm.spectral_moments([1,2],[1,1])

    def test_free_box(self):
        # Exact eigenvalues of the discrete kinetic matrix with Dirichlet ends.
        N = 50
        mass = 3.
        h = .04
        r = h*np.arange(1,N+1)
        diag,off = qm.radial_diagonals(r,0*r,mass)
        values = np.linalg.eigvalsh(np.diag(diag)+np.diag(off,1)+np.diag(off,-1))
        ref = (1-np.cos(np.pi*np.arange(1,N+1)/(N+1)))/(mass*h*h)
        np.testing.assert_allclose(values,ref,atol=1e-11)
        d2,_ = qm.radial_diagonals(r,-1/r,mass,2)
        np.testing.assert_allclose(d2-diag,-1/r+3/(mass*r**2),atol=1e-12)
        for invalid in [[0,1,2],[1,2,4],[2,1]]:
            with self.assertRaises(ValueError):
                qm.radial_diagonals(invalid,invalid)

    def test_spin_algebra(self):
        x,y,z = qm.angular_momentum(.5)
        np.testing.assert_allclose(2*y,[[0,-1j],[1j,0]])
        for j in [.5,1,2.5,3]:
            x,y,z = qm.angular_momentum(j)
            np.testing.assert_allclose(x@y-y@x,1j*z,atol=1e-13)
            np.testing.assert_allclose(x@x+y@y+z@z,j*(j+1)*np.eye(len(z)),atol=1e-13)
        with self.assertRaises(ValueError):
            qm.angular_momentum(.75)

    def test_sources_and_titles(self):
        funcs = [qm.two_state,qm.metric_projector,qm.spectral_moments,
                 qm.radial_diagonals,qm.angular_momentum]
        for number,fn in enumerate(funcs,1):
            book, = (root/"notebooks").rglob(f"Q{number:02}-*.ipynb")
            cells = json.loads(book.read_text())["cells"]
            key = book.stem.split("-")[0]
            self.assertTrue(cells[0]["source"][0].startswith("# "+key+" · "))
            md = root/"chapters"/book.relative_to(root/"notebooks").with_suffix(".md")
            self.assertEqual(md.read_text().splitlines()[0],cells[0]["source"][0].strip())
            source = "\n".join("".join(c["source"]) for c in cells if c["cell_type"]=="code")
            self.assertIn(inspect.getsource(fn).strip(),source)
            self.assertTrue(any("interactive" in c["metadata"].get("tags",[]) for c in cells))
            self.assertTrue(any("image/png" in o.get("data",{}) for c in cells for o in c.get("outputs",[])))
