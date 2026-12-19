"""Track T: which shift reproduces the simulator's double-tip ghost? x = max(S, S(r+s*dv, c+s*du) - dz), s = +1 or -1."""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from copilot import contracts as c
from copilot.official import datasets

_, t, _ = datasets._sim()
done = 0
for i in range(600):
    lab = datasets.label("tune", i)
    if lab["degradation_class"] != 3 or lab["onset_line"] > 500:
        continue
    s = datasets.generate(lab); S = s["true_surface"]; T = s["height_trace"]; px = lab["pixel_size_nm"]
    tips = t.tip_schedule(t.CLASSES[3], lab["onset_line"], **lab["tip_params"])
    tip = c.TipParams.from_auburn(tips[-1]); lb = tip.lobes[0]
    du, dv = round(lb.du_nm / px), round(lb.dv_nm / px)
    rows = slice(lab["onset_line"] + 60, 1000)
    res = {}
    for sg in (1, -1):
        sh = np.roll(S, (-sg * dv, -sg * du), (0, 1))        # sh[r, c] = S[r + sg*dv, c + sg*du]
        m = np.maximum(S, sh - lb.recess_nm)
        a, b = T[rows, 100:-100], m[rows, 100:-100]
        a = a - np.median(a, 1, keepdims=True); b = b - np.median(b, 1, keepdims=True)
        res[sg] = np.corrcoef(a.ravel(), b.ravel())[0, 1]
    a = T[rows, 100:-100]; b = S[rows, 100:-100]
    a = a - np.median(a, 1, keepdims=True); b = b - np.median(b, 1, keepdims=True)
    print(i, "du,dv px", du, dv, "dz", round(lb.recess_nm, 2), "px", px, "corr +", round(res[1], 4), " corr -", round(res[-1], 4), " no ghost", round(np.corrcoef(a.ravel(), b.ravel())[0, 1], 4), flush=True)
    done += 1
    if done == 6:
        break
