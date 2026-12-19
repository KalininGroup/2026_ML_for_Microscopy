"""All repeat pairs of the Nanosurf files: measured and predicted agreement per detail size, null controls.
Writes the JSON that repeat_figure.py, report_card.py, cleaning_test.py and levelling_test.py read.
conda run -n microhack python -I results/track_q/repeat_pairs.py <repo root> <data folder> <out.json>

Analysis script as used on 2026-12-15 (track Q), kept for reruns."""
import sys, json
from pathlib import Path
from itertools import combinations
sys.path.insert(0, sys.argv[1])
import numpy as np
from scipy.stats import spearmanr
from copilot.quality import nhf
from copilot.quality.repeat import *
D = [nhf.load_nhf(p) for p in nhf.list_files(Path(sys.argv[2]))]
label = {d["name"]: r for r, group in nhf._runs(D) for d in group}
run = lambda d: label[d["name"]]
P = {d["name"]: predict(d["height_trace"], d["height_retrace"], 2.0) for d in D}
f = lambda v: " ".join(f"{x:5.2f}" for x in v)
out, null, rot = [], [], []
print("bands nm", EDGES_NM)
for a, b in combinations(D, 2):
    if run(a) != run(b): continue
    same = a["item_name"] == b["item_name"]
    if same:
        m = measure(a["height_trace"], a["height_retrace"], b["height_trace"], b["height_retrace"], 2.0)
        pr = np.sqrt(P[a["name"]]["curve"] * P[b["name"]]["curve"])
        out.append(dict(a=a["name"], b=b["name"], run=run(a), gap=abs(a["number"] - b["number"]), meas=m["curve"].tolist(), pred=pr.tolist(), same_pass=m["same_pass"].tolist(), fb=(0.5 * (P[a["name"]]["pass_agreement"] + P[b["name"]]["pass_agreement"])).tolist(), overall=m["overall"], tm=m["trusted_nm"], tp=trusted_nm(pr), shift=m["shift_px"], res=m["residual_px"]))
        r = measure(a["height_trace"], a["height_retrace"], b["height_trace"][::-1, ::-1], b["height_retrace"][::-1, ::-1], 2.0); rot.append(r["curve"])
        print(a["name"], b["name"], m["shift_px"], f"overall {m['overall']:.3f} res {m['residual_px']:.2f} | trusted measured {m['trusted_nm']:.1f} predicted {trusted_nm(pr):.1f}")
    elif len(null) < 40: null.append(measure(a["height_trace"], a["height_retrace"], b["height_trace"], b["height_retrace"], 2.0)["curve"])
near = [o for o in out if o["res"] < 0.3]
for r in dict.fromkeys(o["run"] for o in out):
    q = [o for o in out if o["run"] == r]
    for k in ("meas", "pred", "same_pass", "fb"): print(f"{r:9s} n{len(q)} {k:9s}", f(np.median([o[k] for o in q], 0)))
print("null other spot  mean", f(np.mean(null, 0)), "\n            max |.|", f(np.abs(null).max(0))); print("null rotated 180 mean", f(np.mean(rot, 0)), "\n            max |.|", f(np.abs(rot).max(0)))
M, Q = np.array([o["meas"] for o in out]), np.array([o["pred"] for o in out])
print("all pairs: median |pred-meas| per band", f(np.median(abs(M - Q), 0)), "signed", f(np.median(Q - M, 0)), "rho all bands", spearmanr(M.ravel(), Q.ravel())[0], "rho trusted", spearmanr([o["tm"] for o in out], [o["tp"] for o in out])[0])
json.dump(dict(pairs=out, null=np.array(null).tolist(), rot=np.array(rot).tolist(), edges=EDGES_NM, pred={k: v["curve"].tolist() for k, v in P.items()}), open(sys.argv[3], "w"))
