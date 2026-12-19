"""Rows of study.py and study_net.py -> results/study.json: F1, precision, recall with 95 % intervals (images drawn again 2000 times), dose per defect found.
Dose units: 1 = the full scan. Electrons use 35 pA and 20 us per pixel, the values of the experiment that the images imitate (Khan 2023)."""
import json, pathlib, sys
import numpy as np
from collections import defaultdict
from crystal import ROOT
OUT = ROOT / "outputs/1.25"; E = 35e-12 * 20e-6 / 1.602e-19                     # electrons per pixel of the full scan


def f1(l, h, n, thr): k = l >= thr; a = (h & k).sum(); return 2 * a / max(k.sum() + n, 1)
def best(R):
    l = np.concatenate([r["l"] for r in R]); h = np.concatenate([r["hit"] for r in R]); n = sum(r["n"] for r in R); o = np.argsort(-l); tp = np.cumsum(h[o]); F = 2 * tp / (np.arange(1, len(o) + 1) + n); return float(l[o][F.argmax()])


def table(sets):
    rows = {p: defaultdict(list) for p in ("dev", "test")}
    for s in sets:
        for p in rows:
            for r in json.load(open(OUT / f"study_rows_{s}_{p}.json")): rows[p][r["name"], r["q"]].append(r)
    g = np.random.default_rng(0); out = []
    for (name, q), R in rows["test"].items():
        ref = ("step corrected", 0) if "corrected" in name else ("aimed", 0) if name.split()[0] in ("step", "rate", "jitter", "slow-jump") else (name, q); thr = best(rows["dev"][ref])
        C = np.array([[np.sum((np.array(r["l"]) >= thr) & (np.array(r["hit"]) > 0)), np.sum(np.array(r["l"]) >= thr), r["n"], r["share"], r["atoms"], r["image"], r["seed"]] for r in R]); ids = np.unique(C[:, 5]); G = np.array([C[C[:, 5] == i, :5].sum(0) for i in ids]); m = len(R)
        B = G[g.integers(len(ids), size=(2000, len(ids)))].sum(1); fb = 2 * B[:, 0] / (B[:, 1] + B[:, 2]); t = G.sum(0); per = [2 * a[0] / (a[1] + a[2]) for a in (C[C[:, 6] == s].sum(0) for s in np.unique(C[:, 6]))]
        out.append(dict(name=name, q=q, seeds=len(per), f1=2 * t[0] / (t[1] + t[2]), lo=np.quantile(fb, .025), hi=np.quantile(fb, .975), seed_sd=float(np.std(per, ddof=1)) if len(per) > 1 else None, precision=t[0] / max(t[1], 1), recall=t[0] / t[2], share=t[3] / m, atoms=t[4] / m,
            electrons_per_defect=t[3] * 2 ** 20 * E / max(t[0], 1), seconds=float(np.mean([r["sec"] for r in R])), landing_pm=float(np.mean([r["land"] for r in R])) * 284.2 / 13.78, failed=sum(r["error"] is not None for r in R), cpu=float(np.median([r["cpu"] for r in R])), limit=thr))
    return out


if __name__ == "__main__":
    T = [{k: (round(float(v), 4) if isinstance(v, float) else v) for k, v in r.items()} for r in table(sys.argv[1:] or ["dose", "drift", "slow", "net"])]
    if len(sys.argv) == 1: (pathlib.Path(__file__).resolve().parent / "results/study.json").write_text("[\n" + ",\n".join(json.dumps(r) for r in T) + "\n]\n")
    print("STUDY " + json.dumps(T, separators=(",", ":")))
