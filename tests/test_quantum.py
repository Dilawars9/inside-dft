"""Q01–Q10. Independent analytical checks and parity with the teaching copies."""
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

    def test_hydrogen_scaling(self):
        a = 8/(9*np.pi)
        S,H = qm.gaussian_hydrogen([a,2*a])
        np.testing.assert_allclose(S.diagonal(),1)
        self.assertAlmostEqual(H[0,0],-4/(3*np.pi))
        # Rescale every length by 1/Z in the whole basis.
        S2,H2 = qm.gaussian_hydrogen([4*a,8*a],charge=2.)
        np.testing.assert_allclose(S2,S)
        np.testing.assert_allclose(H2,4*H)
        with self.assertRaises(ValueError):
            qm.gaussian_hydrogen([a,0.])

    def test_h2plus_curve(self):
        S,A,B = qm.h2plus_1s([2.49283041,60.])
        U = (A+B)/(1+S)+1/np.array([2.49283041,60.])
        np.testing.assert_allclose(U,[-.56483099237,-.5],atol=1e-10,rtol=0)
        with self.assertRaises(ValueError):
            qm.h2plus_1s(0.)

    def test_slater_exchange(self):
        M = np.array([[1,2j,0],[.7,-.1,.8j],[2,-1j,1]])
        value = np.linalg.det(M)/np.sqrt(6)
        self.assertAlmostEqual(qm.slater_amplitude(M),value)
        self.assertAlmostEqual(qm.slater_amplitude(M[[1,0,2]]),-value)
        self.assertAlmostEqual(qm.slater_amplitude(M[[1,1,2]]),0.)

    def test_signed_substitutions(self):
        h,g = np.zeros((6,6)),np.zeros((6,)*4)
        h[0,2],g[0,1,2,1],g[0,4,2,5] = 2.,3.,7.
        bra = (0,1,4)
        self.assertEqual(qm.slater_condon(bra,(1,2,4),h,g),-5.)
        self.assertEqual(qm.slater_condon(bra,(1,2,5),h,g),-7.)
        self.assertEqual(qm.slater_condon(bra,(2,3,5),h,g),0.)
        with self.assertRaises(ValueError):
            qm.slater_condon(bra,(2,1,4),h,g)

    def test_complex_pair_density(self):
        # One alpha and one beta. Trace out each spin directly in the CI table.
        c = np.array([[0,2,1j],[1,1j,1],[3j,0,1]])
        c = c/np.linalg.norm(c)
        D,G = qm.ci_rdms(c,3,(1,1))
        one = c@c.conj().T+c.T@c.conj()
        pair = (np.einsum("pr,qs->pqrs",c.conj(),c)
                +np.einsum("rp,sq->pqrs",c.conj(),c))
        np.testing.assert_allclose(D,one,atol=1e-14)
        np.testing.assert_allclose(G,pair,atol=1e-14)
        np.testing.assert_allclose(np.einsum("pqrr->pq",G),D.T,atol=1e-14)

    def test_three_electron_exchange(self):
        # Mix alpha strings 011 and 110, with one beta electron in orbital 0.
        # The occupied middle alpha orbital gives the replacement a minus sign.
        c = np.zeros((3,3))
        c[[0,2],0] = 1/np.sqrt(2)
        D,G = qm.ci_rdms(c,3,(2,1))
        np.testing.assert_allclose(D,[[1.5,0,-.5],[0,1,0],[-.5,0,.5]],atol=1e-14)
        np.testing.assert_allclose(np.einsum("pqrr->pq",G),2*D.T,atol=1e-14)
        self.assertAlmostEqual(np.einsum("pprr->",G),6)
        with self.assertRaises(ValueError):
            qm.ci_rdms(c*2,3,(2,1))

    def test_sources_and_titles(self):
        funcs = [qm.two_state,qm.metric_projector,qm.spectral_moments,
                 qm.radial_diagonals,qm.angular_momentum,qm.gaussian_hydrogen,
                 qm.h2plus_1s,qm.slater_amplitude,qm.slater_condon,qm.ci_rdms]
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
