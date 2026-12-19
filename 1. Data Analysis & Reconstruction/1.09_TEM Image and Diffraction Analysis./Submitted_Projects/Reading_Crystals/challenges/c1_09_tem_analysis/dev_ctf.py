"""Score of part A on cases made by make_dev.py: python dev_ctf.py FOLDER [parameter=value ...]. The fits are kept in FOLDER/fits.json."""
import csv, json, os, sys
from multiprocessing import Pool
import numpy as np
sys.path.insert(0, "../../ext/TEM-view-hackathon-2026/challenges/03-analysis-ground-truth")
from score_analysis import case_score
from ctf import Fit
D = sys.argv.pop(1); T = list(csv.DictReader(open(D + "/dev.csv"))); kw = {k: float(v) for k, v in (a.split("=") for a in sys.argv[1:])}
def one(i): return Fit(np.load(f"{D}/dev-{i:03d}.npz")["image"], 200 / 224, **kw).run()
if __name__ == "__main__":
    with Pool(int(os.environ.get("WORKERS", 4))) as p: R = p.map(one, range(len(T)), chunksize=1)
    S, Q = [], []; json.dump([{k: float(v) for k, v in r.items()} for r in R], open(D + "/fits.json", "w"))
    for t, r in zip(T, R):
        a = case_score({k: str(v) for k, v in r.items() if k != 'told'}, t); b = case_score(dict(defocus_nm=t["ref_df"], astigmatism_nm=t["ref_a"], astigmatism_deg=t["ref_deg"]), t); S.append(a); Q.append(b)
        if a < 80: print(t["case"], t["counts"], "true %.1f %.1f %.0f" % tuple(float(t[k]) for k in ("defocus_nm", "astigmatism_nm", "astigmatism_deg")), "ours %.1f %.1f %.0f" % (r["defocus_nm"], r["astigmatism_nm"], r["astigmatism_deg"]), "score %.0f reference %.0f" % (a, b))
    e = np.array([r["defocus_nm"] - float(t["defocus_nm"]) for r, t in zip(R, T)]); ea = np.array([r["astigmatism_nm"] - float(t["astigmatism_nm"]) for r, t in zip(R, T)])
    print(kw, "ours %.1f reference %.1f | defocus error median %.2f spread %.2f | astigmatism error median %.2f spread %.2f" % (np.mean(S), np.mean(Q), np.median(e), np.median(np.abs(e - np.median(e))) * 1.48, np.median(ea), np.median(np.abs(ea - np.median(ea))) * 1.48))
    for d in ("50", "200", "1000", "noise-free"): k = [i for i, t in enumerate(T) if t["counts"] == d]; print("  ", d, "ours %.1f reference %.1f" % (np.mean([S[i] for i in k]), np.mean([Q[i] for i in k])))
