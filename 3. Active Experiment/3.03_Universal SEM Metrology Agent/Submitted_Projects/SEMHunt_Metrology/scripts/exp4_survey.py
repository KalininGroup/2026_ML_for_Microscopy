"""Practice: prepare() on the server, then one survey frame; saves a preview."""
import sys, json, time
import numpy as np
from lab import open_run, preview
from semhunt.scope import Scope
task = sys.argv[1]; x, z, mag = float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4])
kw = json.loads(sys.argv[5]) if len(sys.argv) > 5 else {}
t = open_run(task, tag="exp4", fresh=True)
print("specimen", t.ch["specimen"], "tries", t.ch.get("tries"))
sc = Scope(t)
a = time.monotonic(); info = sc.prepare(x, z, mag, **kw); b = time.monotonic()
f = sc.grab("survey"); c = time.monotonic()
print("prepare %.2f s, frame %.2f s" % (b - a, c - b), {k: (np.round(v, 4).tolist() if isinstance(v, list) else v) for k, v in info.items() if k != "start"})
print("frame meta", f.meta, "pix", f.pix, "p1/50/99", np.percentile(f.img, [1, 50, 99]))
print("run", t.server_run)
preview(f.img, str(t.out / "survey.png")); print(t.out / "survey.png")
