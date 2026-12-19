"""Offline factory experiment: render specimen regions with EDMORE's stand-alone VirtualTEM (same engine as the twin)."""
import sys, time
import numpy as np
sys.path.insert(0, "/Users/fabijanpitlovic/Documents/mic-hackathon-3/mlm3-agents/EDMORE/vendor/talos-twin")
from tem_twin3 import multiscale as ms
sp = ms.build(sys.argv[1])
tem = ms.VirtualTEM(sp, kv=300)
tem.move_to(float(sys.argv[2]), float(sys.argv[3]))
field, n = float(sys.argv[4]), int(sys.argv[5])
t0 = time.time()
r = tem.image(n=n, field_nm=field, defocus_nm=float(sys.argv[6]) if len(sys.argv) > 6 else 0.0)
print("render %.1f s lod %s px %.3f" % (time.time() - t0, r.get("lod"), r["px_nm"]))
im = r["image"]; print("img", im.shape, im.min(), im.mean(), im.max())
tr = tem.truth(field); print("particles", len(tr.get("particles", [])))
np.savez_compressed(sys.argv[7] if len(sys.argv) > 7 else "/tmp/x.npz", image=im, px=r["px_nm"])
