"""2.2 test 2: lost and unmatched silicon sites across plausible matching radii, frame t -> t+1.
Scale from pixel_scale.py (FFT {11-20} median, independent of the coordinates). For each radius: the share of Si
sites in frame t with a Si site within the radius in t+1 (matched), with only a C site there (Si->C relabel), or with
nothing (lost); and the share of Si sites in t+1 with no Si within the radius in t (unmatched / new).
Run: python si_matching.py   -> si_matching.json"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pixel_scale import D
HERE = Path(__file__).resolve().parent
S = float(np.median([r["scale_fft110"] for r in json.load(open(HERE / "scale.json"))]))   # A/px
RADII_A = (0.3, 0.5, 0.62, 0.7, 1.0, 1.4, 2.0)   # 0.62 A = 4 px, the radius used in review 17

if __name__ == "__main__":
    C = np.load(D / "3DStack13-1-coord.npy", allow_pickle=True).item()
    fr = [np.asarray(C[f], float) for f in sorted(C)]
    nsi = [int((a[:, 2] == 1).sum()) for a in fr]
    print("scale %.4f A/px; Si per frame: min %d, median %d, max %d" % (S, min(nsi), np.median(nsi), max(nsi)))
    out = []
    for rA in RADII_A:
        r = rA / S; m = lost = relab = new = tot = tot1 = 0
        for a, b in zip(fr[:-1], fr[1:]):
            sa, sb, cb = a[a[:, 2] == 1, :2], b[b[:, 2] == 1, :2], b[b[:, 2] == 0, :2]
            if len(sa) == 0 or len(sb) == 0: continue
            ds, _ = cKDTree(sb).query(sa); dc, _ = cKDTree(cb).query(sa)
            m += (ds <= r).sum(); relab += ((ds > r) & (dc <= r)).sum(); lost += ((ds > r) & (dc > r)).sum(); tot += len(sa)
            db, _ = cKDTree(sa).query(sb); new += (db > r).sum(); tot1 += len(sb)
        row = dict(radius_A=rA, radius_px=r, matched=m / tot, relabelled_C=relab / tot, lost=lost / tot, unmatched_next=new / tot1)
        out.append(row)
        print("r %.1f A (%4.1f px): matched %5.1f %%  Si->C %5.1f %%  lost %5.1f %%  | new in t+1 %5.1f %%" % (rA, r, 100 * row["matched"], 100 * row["relabelled_C"], 100 * row["lost"], 100 * row["unmatched_next"]))
    json.dump(dict(scale_A_per_px=S, si_per_frame=nsi, radii=out), open(HERE / "si_matching.json", "w"), indent=1)
