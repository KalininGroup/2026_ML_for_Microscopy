"""Development helper: score parse_gui on the saved practice screens, and list what it missed."""
import glob, json, sys
import numpy as np
from PIL import Image
sys.path.insert(0, "MLM3_Challenges"); sys.path.insert(0, "agent")
from mlm3 import gui_agent as g
import agent as A
class Still:
    def __init__(s, i): s.i, s.size = i, (1600, 1000)
    def screenshot(s): return s.i
tot = []
for f in sorted(glob.glob(sys.argv[1] if len(sys.argv) > 1 else "runs/screens/*_max.png")):
    im = np.asarray(Image.open(f).convert("RGB")); tr = json.load(open(f[:-3] + "json"))
    p = A.parse_gui(Still(im), {"instrument": "SEM" if "sem" in f else "TEM", "level": 1}); m = g.score_parse(p, tr); tot.append(m["score"])
    print(f.split("/")[-1], {k: round(v, 2) for k, v in m.items()})
    print("   missed", [(t["type"][:6], t["label"]) for t in tr if not any(A.iou(q["bbox"], t["bbox"]) >= .5 for q in p)][:12])
    print("   extra ", [(q["type"][:6], q["label"], [int(z) for z in q["bbox"]]) for q in p if not any(A.iou(q["bbox"], t["bbox"]) >= .5 for t in tr)][:8])
print("mean", np.mean(tot))
