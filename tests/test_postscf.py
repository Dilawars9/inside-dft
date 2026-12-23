"""Independent limits, D3 data, tensor layout and benchmark checks for chapters 30–33."""
import ast
import csv
import inspect
import json
from pathlib import Path
import sys
import unittest

import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from insidedft import postscf as p, semilocal

try:
    from pyscf import dft, gto
except ImportError:
    dft = gto = None


def code(chapter):
    path, = (root/"notebooks").rglob(f"{chapter}-*.ipynb")
    return [cell for cell in json.loads(path.read_text())["cells"] if cell["cell_type"]=="code"]


class TestPostSCF(unittest.TestCase):
    def test_notebook_copies(self):
        functions = dict(inspect.getmembers(p,inspect.isfunction),blyp_parts=semilocal.blyp_parts)
        found = set()
        for key in range(30,34):
            for cell in code(key):
                source = "".join(cell["source"])
                for node in ast.parse(source).body:
                    if isinstance(node,ast.FunctionDef) and node.name in functions:
                        self.assertIn(inspect.getsource(functions[node.name]).strip(),source)
                        found.add(node.name)
        self.assertEqual(found,set(functions))

    @unittest.skipUnless(dft,"Install the notebook requirements for Libxc and SciPy")
    def test_screened_exchange(self):
        x,w = np.polynomial.legendre.leggauss(100)
        x = (x+1)/2
        for t in [0.,.0001,.5,.99999,1.,1.00001,5.,30.]:
            ref = 4/3*w@((1-1.5*x+.5*x**3)*(-np.expm1(-(x*t)**2)))
            self.assertAlmostEqual(float(p.sr_ratio(t)),ref,places=12)
        with self.assertRaises(ValueError):
            p.sr_ratio(-1)

    @unittest.skipUnless(dft,"Install PySCF for Libxc")
    def test_wb97_grid(self):
        n = np.geomspace(1e-7,5.,60)
        sigma = .8*n**(8/3)
        for name in ("WB97X","WB97X_V"):
            ref = dft.libxc.eval_xc(name,np.array([n,np.sqrt(sigma),0*n,0*n]),deriv=0)[0]
            np.testing.assert_allclose(sum(p.wb97(n,sigma,name)),ref,atol=2e-11,rtol=0)

    @unittest.skipUnless(dft,"Install the notebook requirements for SciPy")
    def test_pair_grid_diagonal_and_blocks(self):
        rng = np.random.default_rng(444)
        r,w,n,s = rng.normal(size=(11,3)),rng.random(11),rng.random(11),rng.random(11)
        energy = p.vv10_energy(r,w,n,s,block=1)
        for block in (2, np.int64(4), 12):
            self.assertAlmostEqual(energy,p.vv10_energy(r,w,n,s,block=block))
        kappa = 9*np.pi*(n[0]/(9*np.pi))**(1/6)
        mass = w[0]*n[0]
        expected = (3/36)**.75/32*mass-.375*mass**2/kappa**3
        self.assertAlmostEqual(p.vv10_energy(r[:1],w[:1],n[:1],s[:1]),expected)

    @unittest.skipUnless(dft,"Install the notebook requirements for SciPy")
    def test_invalid_blocks(self):
        for block in (-1, 0, 1.5, True, np.bool_(True)):
            with self.subTest(block=block), self.assertRaisesRegex(ValueError, "block size"):
                p.vv10_energy(np.zeros((2,3)),np.ones(2),np.full(2,.1),np.zeros(2),block=block)

    def test_energy_vectors(self):
        g = np.ones((2,2,2,2))
        o, v = np.array([-.5,-.2]), np.array([.1,.3])
        opposite,same,t = p.pair_energies(g,o,v)
        self.assertEqual(t.shape,g.shape)
        self.assertEqual(opposite.shape,same.shape)
        self.assertEqual(opposite.shape,(2,2))
        self.assertAlmostEqual(opposite.sum(),-15.450618825618825)
        for eo,ev in [(o[:,None],v), (o,v[:,None]), (o[:,None],v[:,None]),
                      (o.astype(complex),v), (o,[.1,np.inf]), ([-np.inf,-.2],v)]:
            with self.subTest(eo=eo,ev=ev), self.assertRaisesRegex(ValueError,"finite vectors"):
                p.pair_energies(g,eo,ev)

    def test_tensor_layout_and_spin(self):
        rng = np.random.default_rng(31)
        O,V = rng.normal(size=(5,2)),rng.normal(size=(5,3))
        b = rng.normal(size=(4,5,5))
        b = b+b.transpose(0,2,1)
        eri = np.einsum("xpq,xrs->pqrs",b,b)
        g = p.ovov(eri,O,V)
        # Direct low-rank reference with independent contraction order.
        u = O.T@b@V
        np.testing.assert_allclose(g,np.einsum("xia,xjb->iajb",u,u))
        eo,ev = np.array([-2.,-.8]),np.array([.2,.3,.5])
        op,ss,t = p.pair_energies(g,eo,ev)
        gap = ev[None,:]-eo[:,None]
        den = gap[:,:,None,None]+gap[None,None,:,:]
        np.testing.assert_allclose(ss,-.5*((g-g.swapaxes(1,3))**2/den).sum((1,3)),atol=1e-12,rtol=1e-12)
        np.testing.assert_allclose(ss.diagonal(),0.,atol=1e-10)
        np.testing.assert_allclose(op,(t*g).sum((1,3)))
        with self.assertRaises(ValueError):
            p.pair_energies(g,eo,ev-1.1)

    def test_dispersion(self):
        # Independent simple-dftd3 v1.2.1 RationalDampingParam
        # s6=.57, s8=0, a1=0, a2=5.4, s9=0, no ghosts.
        refs = {2.4:-.0005216617551718418,2.72:-.00046937037339527205,
                3.4:-.0003523391862284293,5.0:-.0002201899290939222}
        for R,ref in refs.items():
            xyz = np.array([row[1] for row in p.hf_pair(R)])/.52917721092
            self.assertAlmostEqual(p.hf_d3([9,1,9,1],xyz),ref,places=11)
            self.assertAlmostEqual(p.hf_d3([1,9,1,9],xyz[::-1]+1.),ref,places=11)
        with self.assertRaises(ValueError):
            p.hf_d3([1,8],xyz[:2])

    def test_paired_statistics(self):
        e = np.array([[2.,-1.],[-3.,2.],[1.,0.]])
        np.testing.assert_allclose(p.paired_mae(e,0,1,100),1.)
        np.testing.assert_allclose(p.error_summary(e)[:,0],[0.,2.,np.sqrt(14/3),3.])
        with self.assertRaises(ValueError):
            p.error_summary([[np.nan]])

    def test_exported_panel(self):
        base = root/"benchmarks"
        panel = json.loads((base/"panel-33.json").read_text())
        saved = (base/"reactions-33.csv").read_text()
        for cell in code(33):
            for node in ast.parse("".join(cell["source"])).body:
                if isinstance(node,ast.Assign) and isinstance(node.targets[0],ast.Name):
                    key = node.targets[0].id
                    if key in ("geometry","cases"):
                        self.assertEqual(dict(ast.literal_eval(node.value)),
                                         panel["geometry" if key=="geometry" else "reactions"])
        outputs = ["".join(out.get("text",[])) for cell in code(33) for out in cell["outputs"]]
        self.assertIn(saved,outputs)
        rows = list(csv.reader(saved.splitlines()))[1:]
        self.assertEqual([row[0] for row in rows],list(panel["reactions"]))
        values = np.array([row[1:] for row in rows],float)
        metrics = p.error_summary(values[:,2:]-values[:,1:2])
        np.testing.assert_allclose(metrics[1],[14.457,12.147,12.948,11.761,5.388],atol=.0006,rtol=0)
