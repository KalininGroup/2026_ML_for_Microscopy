"""stops.png: the expert's image, the image where our controller wrongly stops most often, and a bad end, for the three worst fields. From results/stops.csv and the dataset.
python stops_figure.py"""
import csv
from collections import Counter
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sem_fastgym.oob_synth import GridImages

ROOT, SIDE = "../../ext/SEM-FASTGym/data/sem_fastgym_v1", 360
R = list(csv.DictReader(open("results/stops.csv"))); at = lambda r, k: tuple(int(r[f"{k}_{q}"]) for q in ("focus", "stig_x", "stig_y"))
fig, ax = plt.subplots(3, 3, figsize=(11.4, 12.7), dpi=110); say = lambda e: f"focus {e[0]:+d}, stigmators {e[1]:+d} {e[2]:+d}"
for row, (v, what) in zip(ax, (("vol_14", "stop"), ("vol_21", "left"), ("vol_17", "left"))):
    q = [r for r in R if r["field"] == v]; n = len(q); w = Counter(at(r, "end") for r in q if r["outcome"] == "wrong_stop").most_common(); G = GridImages(ROOT, v); ok = sum(r["outcome"] == "success" for r in q); left = [r for r in q if r["outcome"] == "left_area"]
    bad = w[1][0] if what == "stop" else at(left[0], "start")                                        # 14: the first of its rare stops; 21, 17: the first attempt that left the range
    T = (((0, 0, 0), f"field {int(v[4:])}: the expert's setting\nreached by {ok} of {n} attempts"), (w[0][0], f"usual wrong stop, {w[0][1]} of {n}\n{say(w[0][0])}"),
         (bad, f"a blurred stop, {sum(m for e, m in w[1:] if e != (0, 1, 0))} of {n}\n{say(bad)}" if what == "stop" else f"start of an attempt that left the range, {len(left)} of {n}\n{say(bad)}"))
    for a, (e, t) in zip(row, T):
        x = np.asarray(G.image(e)).astype(float); y0, x0 = (x.shape[0] - SIDE) // 2, (x.shape[1] - SIDE) // 2; x = x[y0:y0 + SIDE, x0:x0 + SIDE]; print(v, e, G.image(e).shape, t.replace("\n", "; "))
        a.imshow(x, cmap="gray", vmin=np.percentile(x, .5), vmax=np.percentile(x, 99.7)); a.set_title(t, fontsize=10.5); a.set_xticks([]); a.set_yticks([])
fig.tight_layout(h_pad=1.6); fig.savefig("stops.png", facecolor="white")
