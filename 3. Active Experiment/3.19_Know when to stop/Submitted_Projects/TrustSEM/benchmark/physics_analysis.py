# Note: identifiers (functions, variables, file and column names) and printed messages are in Spanish, the language the team worked in; comments are in English.
import csv
import numpy as np
from scipy.stats import spearmanr

R = list(csv.DictReader(open("benchmark/results/patrones/fisica.csv")))
TXT = {"id", "muestra", "sem", "detector", "ataque", "tipo", "dwell"}
for r in R:
    for k in r:
        if k not in TXT: r[k] = float(r[k])
    r["abs_desfase"] = abs(r["desfase"])
med = lambda g, k: float(np.median([x[k] for x in g]))
cols = ["abs_desfase", "desfase", "iou_otsu", "separacion", "surco", "negro_extra", "fondo_oscuro", "rugosidad"]


def tabla(claves, c=cols):
    print("\n== " + " x ".join(claves)); print("grupo".ljust(34), "n".rjust(4), " ".join(k[:9].rjust(9) for k in c))
    for g in sorted({tuple(str(r[k]) for k in claves) for r in R}):
        s = [r for r in R if tuple(str(r[k]) for k in claves) == g]
        print(" · ".join(g).ljust(34), str(len(s)).rjust(4), " ".join(f"{med(s, k):9.2f}" for k in c))


for k in ["detector", "ataque", "muestra", "voltaje", "dwell", "tipo", "sem"]:
    tabla([k])
tabla(["muestra", "ataque", "detector"])
print("\n== Spearman con |desfase| e IoU")
x = ["separacion", "surco", "negro_extra", "fondo_oscuro", "rugosidad", "carburo", "borde_um", "px_nm", "voltaje"]
for k in x:
    print(k.ljust(14), *[f"{spearmanr([r[k] for r in R], [r[m] for r in R]).statistic:+.2f}" for m in ("abs_desfase", "iou_otsu")])
b, m = [r for r in R if r["abs_desfase"] <= 5], [r for r in R if r["abs_desfase"] > 15]
print(f"\n== buenas (|desfase|<=5): {len(b)} · malas (>15): {len(m)} · total {len(R)}")
for k in x:
    print(k.ljust(14), f"{med(b, k):9.2f} {med(m, k):9.2f}")
