"""Development only: the TEM twin with a log of what every camera image was computed with (optics, centre, rotation, ...)."""
import json, os, runpy, sys
import numpy as np
from tem_twin3.multiscale import engine as E
f = open(os.environ["TWLOG"], "a"); im = E.Engine.image
def image(self, o, c, field, n=512, rot_rad=0.0, k3=0.0, ks=0.0, stage_deg=(0.0, 0.0), lod=None, **kw):
    r = im(self, o, c, field, n, rot_rad=rot_rad, k3=k3, ks=ks, stage_deg=stage_deg, lod=lod, **kw)
    f.write(json.dumps(dict(sample=self.specimen.name, c=list(map(float, c)), field=field, n=n, rot_deg=float(np.degrees(rot_rad)), k3=k3, ks=ks, stage=list(map(float, stage_deg)), lod=r["lod"], window=r.get("window"), optics=o), default=float) + "\n"); f.flush()
    return r
E.Engine.image = image
p = int(os.environ["TWPORT"]); sys.argv = ["tem_twin3", "--headless", "--port", str(p), "--link-port", str(p + 1), "--workbench-port", str(p + 2)]; runpy.run_module("tem_twin3", run_name="__main__")
