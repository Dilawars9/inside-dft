"""Execute the five trusted math notebooks headlessly and call the plot callbacks."""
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
    "M01": ("bend", [(55,), (90,), (175,)]),
    "M02": ("interference", [(0,0), (180,90), (360,360)]),
    "M03": ("compare", [(.5,0), (.74,1), (2.4,1)]),
    "M04": ("two_rotations", [(0,0), (90,45), (360,180)]),
    "M05": ("ring_view", [(0,1), (.5,3), (1,6)]),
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
