"""Where do the attempts end? Reads results/stops.csv (where_it_stops.py). Sharpness: power in the fine detail (the band of maxima.py) relative to the expert's setting; it is computed on
the recorded images, so a stop outside the recorded range has none. python stops_table.py      (after tables.sh; seconds)"""
import csv
from collections import Counter
import numpy as np
from focus import reduce

R = list(csv.DictReader(open("results/stops.csv")))
for v in dict.fromkeys(r["field"] for r in R):
    q = [r for r in R if r["field"] == v]; n = len(q); o = Counter(r["outcome"] for r in q)
    z = np.load(f"../../outputs/3.25/tables/{v}.npz"); F = reduce(z["P"])[2][2:-2, 2:-2, 2:-2]; h = np.array(F.shape) // 2; S = np.exp(F - F[tuple(h)])
    print(f"{v}: {n} starts, exactly right {o['success'] / n:.1%}, wrong stop {o['wrong_stop'] / n:.1%}, left the range {o['left_area'] / n:.1%}, out of images {o['truncated'] / n:.1%}")
    w = [tuple(int(r[k]) for k in ("end_focus", "end_stig_x", "end_stig_y")) for r in q if r["outcome"] == "wrong_stop"]; s = np.array([S[tuple(np.array(e) + h)] if (abs(np.array(e)) <= h).all() else np.nan for e in w])
    for e, m in Counter(w).most_common(5): print(f"    ends {m:4d} times ({m / n:5.1%}) at focus {e[0]:+d}, stigmators {e[1]:+d} {e[2]:+d}: sharpness {s[w.index(e)]:.2f}")
    print("    wrong stops by sharpness:", ", ".join(f"{name} {k}" for name, k in (("above 0.9:", (s > .9).sum()), ("0.5 to 0.9:", ((s <= .9) & (s > .5)).sum()), ("below 0.5:", (s <= .5).sum()), ("outside the recorded range:", np.isnan(s).sum()))), f" of {len(w)}")
    g = [r for r in q if r["outcome"] == "left_area"]; d = lambda rs: np.mean([max(abs(int(r[k])) / H for k, H in zip(("start_focus", "start_stig_x", "start_stig_y"), h)) for r in rs])
    if g: print(f"    left the range: {np.median([int(r['images']) for r in g]):.0f} images before (median); largest distance of the start from the optimum, share of the half range: {d(g):.2f} against {d([r for r in q if r['outcome'] == 'success']):.2f} for the successes; last focus {Counter(int(r['end_focus']) for r in g).most_common(3)}")
