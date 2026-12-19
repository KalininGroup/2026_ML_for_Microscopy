"""Two tables of the page, from saved results: part A by dose and by defocus (fits of dev_ctf.py), part B by camera length (table of test_diffraction.py).
python where_it_fails.py"""
import csv, json, sys
import numpy as np
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth")
from score_analysis import case_score
O = "../../outputs/1.09/"
for d in ("fresh_all", "fresh_small"):
    T = list(csv.DictReader(open(f"{O}{d}/dev.csv"))); R = json.load(open(f"{O}{d}/fits.json"))
    S = np.array([(case_score({k: str(v) for k, v in r.items() if k != "told"}, t), case_score(dict(defocus_nm=t["ref_df"], astigmatism_nm=t["ref_a"], astigmatism_deg=t["ref_deg"]), t)) for t, r in zip(T, R)])
    z = np.array([float(t["defocus_nm"]) for t in T]); c = np.array([t["counts"] for t in T]); show = lambda n, k: print(f"  {n:22s} {k.sum():4d} cases  ours {S[k, 0].mean():5.1f}  routine {S[k, 1].mean():5.1f}")
    print(d); show("all", z < 0)
    for v in ("50", "200", "1000", "noise-free"): show("counts " + v, c == v)
    for a, b in ((-150, -100), (-100, -50), (-50, -20)): show(f"defocus {a} to {b}", (z >= a) & (z < b))
Q = list(csv.DictReader(open(O + "test_diffraction.csv")))
for s in ("same", "other"):
    print(s)
    for n, sp in (("gold", ["au"]), ("silicon, SrTiO3", ["si", "sto"]), ("all", ["au", "si", "sto"])):
        for L in (("600", "800", "1000"), ("1500", "2000")):
            q = [x for x in Q if x["set"] == s and x["true"] in sp and x["L"] in L]; ok = [x["found"] == x["true"] for x in q]
            print(f"  {n:16s} {L[0]}-{L[-1]} mm: {len(q):3d} images, crystal right {sum(ok):3d}, also within 0.02 A {sum(o and abs(float(x['err'])) < .02 for o, x in zip(ok, q)):3d}, score {np.mean([float(x['score']) for x in q]):.1f}; error when the crystal is right, median {np.median([abs(float(x['err'])) for o, x in zip(ok, q) if o]):.3f} A")
