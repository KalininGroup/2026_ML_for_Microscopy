"""Measure the 90 series of the challenge once (kept in outputs/1.10/measures.pkl), answer, and score the labelled ones.
python run.py [fresh] [write]    fresh: measure again; write: also write the answers to outputs/1.10/predictions.csv"""
import csv, os, pathlib, pickle, sys, numpy as np
from multiprocessing import Pool
from origin import *
K = pathlib.Path("../../ext/TEM-view-hackathon-2026/challenges/05-sample-instrument-beam"); D = K / "data"; O = pathlib.Path("../../outputs/1.10"); sys.path.insert(0, str(K)); WORKERS = int(os.environ.get("WORKERS", 4))


def one(c):
    z = np.load(D / c["file"]); f, s, px = z["frames"], z["stage_nm"], float(c["pixel_A"]); return c["case"], (measure(f, s, px), *defects(f, s, px)[:2])


def line(v, what):
    """The measures of one series in one line."""
    m, hot, col = v; a = m["agree"]; far = np.nanmean([1 - a[0, 4], 1 - a[0, 3], 1 - a[1, 4]])
    return f"{what} | far {far:.3f} coarse {m['coarse'] if 0 <= m['coarse'] <= 1 else np.nan:.4f} hot {hot} col {col:.2f} adjacent {np.round([1 - a[k, k + 1] for k in range(4)], 3)} contrast {np.round(m['contrast'], 2)} peaks {np.round(m['spots'], 2)}"


if __name__ == "__main__":
    from score_origin import score
    cs = list(csv.DictReader(open(D / "cases.csv"))); lab = {r["case"]: r["origin"] for r in csv.DictReader(open(D / "dev_labels.csv"))}; q = O / "measures.pkl"
    if "labelled" in sys.argv: cs = [c for c in cs if c["case"] in lab]; q = O / "measures_labelled.pkl"
    if not q.exists() or "fresh" in sys.argv:
        with Pool(WORKERS) as p: M = dict(p.imap(one, cs))
        pickle.dump(M, open(q, "wb"))
    M = pickle.load(open(q, "rb")); R = {c["case"]: classify(*M[c["case"]], c["specimen"], float(c["kV"])) for c in cs}
    for c in sorted(cs, key=lambda c: (c["specimen"], lab.get(c["case"], ""))):
        if c["case"] in lab: o = R[c["case"]]; print("ok " if o[0] == lab[c["case"]] else "BAD", c["case"], c["specimen"], lab[c["case"]][:6], "->", line(M[c["case"]], " ".join(o)))
    print("labelled series:", score({k: v[0] for k, v in R.items()}, [dict(case=c["case"], origin=lab[c["case"]], specimen=c["specimen"], split="test") for c in cs if c["case"] in lab]))
    if "write" in sys.argv:
        w = csv.writer(open(O / "predictions.csv", "w", newline="")); w.writerow(["case", "origin"]); w.writerows((c["case"], R[c["case"]][0]) for c in sorted(cs, key=lambda c: (c["split"], c["specimen"], lab.get(c["case"], ""))))
