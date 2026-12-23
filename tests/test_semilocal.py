"""Analytic checks, optional Libxc comparisons and teaching-copy parity for 20–24."""
import inspect
import json
from pathlib import Path
import sys
import unittest
import numpy as np

root = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(root/"src"))
from insidedft import semilocal as sl
try:
    from pyscf.dft import libxc
except ImportError:
    libxc = None


class SemilocalTests(unittest.TestCase):
    def test_dirac_spin_scaling(self):
        n = np.geomspace(1e-6,10,16)
        f,va,vb = sl.dirac_exchange(n/2,n/2)
        np.testing.assert_allclose(f,-.75*(3/np.pi)**(1/3)*n**(4/3))
        np.testing.assert_allclose(va,vb)
        np.testing.assert_allclose(va*n,4*f/3)
        np.testing.assert_allclose(sl.dirac_exchange(n,0)[0],2**(1/3)*f)
        with self.assertRaises(ValueError):
            sl.dirac_exchange(-.2,.1)

    def test_spin_interpolation(self):
        n = np.geomspace(.0001,4,11)
        z = np.linspace(0,1,len(n))
        for name in ("VWN","PW92","PW_MOD"):
            eps = sl.local_correlation(n,z,name)
            np.testing.assert_allclose(eps,sl.local_correlation(n,-z,name))
            self.assertTrue(np.all(eps < 0))
            self.assertTrue(np.all(eps[1:]>sl.local_correlation(n[1:],0.,name)))
        for modified in (True,False):
            name = "PW_MOD" if modified else "PW92"
            np.testing.assert_allclose(sl.local_correlation(n,0.,name),
                                       sl.pw_unpolarized(n,modified))
        with self.assertRaises(ValueError):
            sl.local_correlation(n,1.1,"VWN")

    def test_lyp_linearity(self):
        n = np.array([.001,.1,.9])
        s = .7*n**(8/3)
        _,c0 = sl.blyp_parts(n,0.)
        _,c1 = sl.blyp_parts(n,s)
        _,c2 = sl.blyp_parts(n,2*s)
        np.testing.assert_allclose(c2-2*c1+c0,0.,atol=1e-15)
        _,_,deriv = sl.gga_partials(lambda n,s:(sl.blyp_parts(n,s)[1],),n,s)
        np.testing.assert_allclose(deriv,n*(c1-c0)/s,rtol=2e-11)

    def test_pw91_limits(self):
        n = .1
        k = (3*np.pi**2*n)**(1/3)
        s = np.array([0,1e-4,1e7])
        x,c,h0,h1 = sl.pw91_parts(n,(2*k*n*s)**2)
        np.testing.assert_allclose(h0[0]+h1[0],0,atol=1e-15)
        np.testing.assert_allclose(c[2]+h0[2]+h1[2],0,atol=1e-11)
        self.assertAlmostEqual((x[1]/x[0]-1)/s[1]**2,.1235,places=6)
        self.assertAlmostEqual(x[2]/x[0]*s[2]**2,68.575,places=2)

    def test_revised_pbe_limits(self):
        n = .2
        k = (3*np.pi**2*n)**(1/3)
        s = np.array([0.,.8,2.6005634664377046,6.,1e6])
        parts = [sl.pbe_family(n,(2*k*n*s)**2,name)
                 for name in ("PBE","revPBE","RPBE","PBEsol")]
        F = np.array([ex/ex[0] for ex,ec in parts])
        np.testing.assert_allclose(F[:,-1],[1.804,2.245,1.804,1.804])
        np.testing.assert_allclose(parts[1][1],parts[2][1])
        self.assertLess(F[1,1],F[2,1])
        self.assertAlmostEqual(F[1,2],F[2,2])
        self.assertGreater(F[1,3],F[2,3])
        with self.assertRaises(ValueError):
            sl.pbe_family(n,0.,"unknown")

    def test_total_directional_derivative(self):
        n = np.array([.04,.3,.8])
        s = np.array([.0007,.01,.035])
        a,b = n*.3,-.45*s
        for recipe in (sl.blyp_parts,sl.pw91_parts,lambda n,s:sl.pbe_family(n,s,"PBEsol")):
            def energy(t):
                return (n+t*a)*sum(recipe(n+t*a,s+t*b))
            e,fr,fs = sl.gga_partials(recipe,n,s)
            d = 1e-5
            np.testing.assert_allclose((energy(d)-energy(-d))/(2*d),fr*a+fs*b,rtol=2e-8)
            with self.assertRaises(ValueError):
                recipe(n,-s)

    @unittest.skipIf(libxc is None,"Install PySCF to compare with Libxc")
    def test_libxc_gga(self):
        n = np.geomspace(1e-5,1,21)
        s = np.linspace(0,6,n.size)**2*n**(8/3)
        rho = np.stack((n,np.sqrt(s),0*n,0*n))
        for code in ("BLYP","PW91","PBE","revPBE","RPBE","PBEsol"):
            with self.subTest(code=code):
                recipe = {"BLYP":sl.blyp_parts,"PW91":sl.pw91_parts}.get(
                    code,lambda n,s:sl.pbe_family(n,s,code))
                e,v,_,_ = libxc.eval_xc(code,rho,deriv=1)
                for val,ref in zip(sl.gga_partials(recipe,n,s),(e,*v)):
                    np.testing.assert_allclose(val,ref,rtol=2e-9,atol=2e-10)

    @unittest.skipIf(libxc is None,"Install PySCF to compare with Libxc")
    def test_libxc_spin(self):
        n = np.geomspace(1e-4,3,15)
        z = np.linspace(-.95,.95,n.size)
        rho = np.stack((n*(1+z)/2,n*(1-z)/2))
        for name,code in (("VWN",7),("PW92",12),("PW_MOD",13)):
            ref,v,_,_ = libxc.eval_xc(code,rho,spin=1,deriv=1)
            np.testing.assert_allclose(sl.local_correlation(n,z,name),ref,atol=1e-13)
            slope = sl.local_correlation(n,z+1j*1e-24,name).imag/1e-24
            np.testing.assert_allclose(2*slope,v[0][:,0]-v[0][:,1],atol=1e-12)

    def test_notebook_sources(self):
        for i,kernels in enumerate(((sl.dirac_exchange,), (sl.local_correlation,),
                (sl.blyp_parts,sl.gga_partials),
                (sl.pw91_parts,sl.pw_unpolarized,sl.gga_partials),
                (sl.pbe_family,sl.pw_unpolarized,sl.gga_partials)),20):
            path, = (root/"notebooks").rglob(f"{i}-*.ipynb")
            cells = json.loads(path.read_text())["cells"]
            code = [c for c in cells if c["cell_type"]=="code"]
            for fn in kernels:
                self.assertTrue(any(inspect.getsource(fn).strip() in "".join(c["source"]) for c in code))
            self.assertTrue(any("interactive" in c["metadata"].get("tags",[]) for c in code))
            self.assertTrue(any("image/png" in out.get("data",{}) for c in code for out in c["outputs"]))
            self.assertTrue(all(c["execution_count"] is not None for c in code))
            self.assertTrue(cells[0]["source"][0].startswith(f"# {i} · "))
