"""Fit saved sweep frames with the bank, template interpolation by shift (old) and by edge warp (new).
Usage: ml_fit_cmp.py 'glob1,glob2' (relative to the sweep folder)"""
import sys, glob, json, math
import numpy as np
sys.path.insert(0, "src")
from semhunt.solvers import _metalens as ml
S = "scratch/ml/sweep/"
B = ml.ConeBank("src/semhunt/solvers/data/cone_bank.npz")
fns = sorted(sum([glob.glob(S + g) for g in sys.argv[1].split(",")], []))
errs = {False: [], True: []}
for fn in fns:
    d = np.load(fn); tp = json.loads(str(d["truth"])); pix = float(d["metas"][0][2])
    pr = ml.pillar_profile(list(d["imgs"]), pix)
    ct = math.degrees(tp["cone_angle"]); rt = tp["pillar_diameter"] * 5e8
    line = [fn.split("/")[-1][:30], f"rad-ht {rt - 300 * math.tan(math.radians(ct)):6.1f}"]
    for w in (False, True):
        B.WARP = w
        f = B.fit(pr["r"], pr["p"], pr["n"], pr["pitch_um"], blur=True)
        e = f["cone"] / ct - 1; errs[w].append(abs(e))
        line.append(f"{'warp' if w else 'shift'} {f['cone']:6.2f}/{ct:5.2f} ({e:+.4f}) rad {f['rad'] * 1000:6.1f}/{rt:6.1f}")
    print(*line, flush=True)
for w in (False, True):
    a = np.array(errs[w])
    print("warp" if w else "shift", "n", len(a), "median", round(float(np.median(a)), 4), "p90", round(float(np.percentile(a, 90)), 4), "max", round(float(a.max()), 4))
