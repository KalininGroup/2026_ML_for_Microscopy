"""Calibration (practice): how gunTransmission, the crossover read-out and the alignment meters respond."""
import json, sys
import numpy as np
from lab import open_run, panel_num

t = open_run(sys.argv[1] if len(sys.argv) > 1 else "try-hunt-particle-find", tag="exp1gun")
rows = []
def rec(label):
    ro = t.readouts()
    c = t.controls
    row = dict(label=label, gt=[c.get("gtX"), c.get("gtY")], gs=[c.get("gsX"), c.get("gsY")], ap=[c.get("apX"), c.get("apY")],
               sc=[c.get("scX"), c.get("scY")], T=ro["gunTransmission"], xover=ro["xover"], apMeta=ro["panel"]["apMeta"],
               scMeta=ro["panel"]["scMeta"], gunMeta=ro["panel"]["gunMeta"], spotMeta=ro["panel"]["spotMeta"], mag=ro["mag"], pixel=ro["pixel"])
    rows.append(row); print(json.dumps(row)); return ro
rec("start")
t.set(xover=True); rec("xover on")
rng = np.random.default_rng(1)
for i in range(10):
    g = rng.uniform(-0.3, 0.3, 4).round(3)
    a = rng.uniform(-0.5, 0.5, 4).round(3)
    t.set(gtX=float(g[0]), gtY=float(g[1]), gsX=float(g[2]), gsY=float(g[3]), apX=float(a[0]), apY=float(a[1]), scX=float(a[2]), scY=float(a[3]))
    rec(f"probe {i}")
json.dump(rows, open(t.out / "gun_rows.json", "w"), indent=1)
print(t.state().get("run"))
