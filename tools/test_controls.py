"""Execute interactive chapters headlessly and exercise their plot callbacks."""
import os
os.environ["MPLBACKEND"] = "Agg"
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
import json
import matplotlib.pyplot as plt
plt.show = lambda: None  # Render explicitly on the headless canvas below.

root = Path(__file__).resolve().parents[1]
cases = {
    "30": ("wb_view", [(2.45,),(2.72,),(4.2,)]),
    "31": ("nitrogen_view", [(.95,),(1.098,),(2.,)]),
    "32": ("dsd_view", [(2.45,.47,.4,False),(2.72,.47,.4,True),(3.6,0.,.8,True),(4.2,.8,0.,False)]),
    "33": ("benchmark_view", [(key,metric,ref) for key in ("PBE","BLYP","PBE0","SCAN","B2PLYP")
           for metric in ("MAE","RMS","Max") for ref in ("CCSD(T)","CCSD")],),
    "25": ("tpss_view", [(.1,0.),(.6,1.),(2.,4.)]),
    "26": ("scan_view", [(0,False),(1,True),(2,False),(3,True),(4,False)]),
    "27": ("hybrid_view", [(0.,),(.25,),(.5,)]),
    "28": ("screen_view", [(0.,),(.11,),(.6,),(1.,)]),
    "29": ("inversion_view", [(-.5,),(0.,),(.38,),(.5,)]),
    "20": ("exchange_view", [(0.,.8), (1.,1.4), (2.2,5.6)]),
    "21": ("correlation_view", [(.25,-.95,"VWN"), (2.,.5,"PW92"), (8.,.95,"PW_MOD")]),
    "22": ("blyp_view", [(1.08,), (1.2,), (1.44,)]),
    "23": ("pw91_view", [(.25,.01), (2.,.1), (6.,.35)]),
    "24": ("family_view", [("PBE",2.55), ("revPBE",2.91), ("RPBE",3.4), ("PBEsol",4.5)]),
    "T01": ("density_view", [(1.6,), (3.2,), (5.2,)]),
    "T02": ("derivative_view", [(1,True), (5,False), (10,True)]),
    "T03": ("hk_view", [(-.5,), (0.,), (.5,)]),
    "T04": ("search_view", [(1.4,.01), (2.6,.5), (6.,.99)]),
    "T05": ("scf_view", [(.2,), (.4,), (1.,)]),
    "T06": ("hole_view", [(1.4,-1.), (4.,0.), (6.,1.)]),
    "T07": ("connection_view", [(0.,0), (.12,25), (.24,50)]),
    "T08": ("scaling_view", [(.5,), (1.,), (2.,)]),
    "T09": ("gap_view", [("H₂ sites · 1.4 bohr",-1.), ("H₂ sites · 6.0 bohr",0.), ("F₂ · PBE",1.)]),
    "T10": ("error_view", [("HF",1.4), ("PBE",24.), ("PBE0",48.)]),
    "Q01": ("wave_view", [(0,0), (90,.5), (180,1)]),
    "Q02": ("projection_view", [(-90,False), (0,True), (90,False)]),
    "Q03": ("observable_view", [(0.,0), (.5,90), (1.,360)]),
    "Q04": ("isotope_view", [("H₂",0), ("H₂",3), ("D₂",2)]),
    "Q05": ("spin_view", [(0,0,0), (90,360,180), (360,720,360)]),
    "Q06": ("trial_view", [(.03,1.), (.45,1.6875), (1.,2.5)]),
    "Q07": ("bond_view", [(1.2,), (2.5,), (6.,)]),
    "Q08": ("hole_view", [(-1.,), (2.5,), (4.5,)]),
    "Q09": ("coupling_view", [(0,2), (45,8), (89,12)]),
    "Q10": ("natural_view", [(1.2,), (3.6,), (5.2,)]),
    "M01": ("bend", [(55,), (90,), (175,)]),
    "M02": ("interference", [(0,0), (180,90), (360,360)]),
    "M03": ("compare", [(.5,0), (.74,1), (2.4,1)]),
    "M04": ("two_rotations", [(0,0), (90,45), (360,180)]),
    "M05": ("ring_view", [(0,1), (.5,3), (1,6)]),
    "M06": ("basis_view", [(1,2), (9,7), (11,12)]),
    "M07": ("ion_view", [(.8,"sto-3g",1), (2.,"cc-pvdz",0), (8.,"cc-pvdz",1)]),
    "M08": ("calculus_view", [(.5,.5,"Density"), (1.,2.5,"Slope"), (2.,10.,"Laplacian")]),
    "M09": ("bend_model", [(-20,), (0,), (20,)]),
    "M10": ("pair_view", [(0,0), (0,1), (1,1)]),
}
for key, (name, values) in cases.items():
    path, = (root/"notebooks").rglob(key+"-*.ipynb")
    ns = {}
    with redirect_stdout(StringIO()):
        for cell in json.loads(path.read_text())["cells"]:
            if cell["cell_type"] == "code":
                exec("".join(cell["source"]), ns)
        plt.close("all")
        for args in values:
            ns[name](*args)
            fig = plt.gcf()
            assert len(fig.axes) >= 2
            fig.canvas.draw()
            plt.close("all")
    print(key, name, len(values), "plot checks passed")
