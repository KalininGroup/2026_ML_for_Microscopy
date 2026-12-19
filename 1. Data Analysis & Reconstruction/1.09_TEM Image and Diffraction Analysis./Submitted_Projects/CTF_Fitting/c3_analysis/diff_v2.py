"""Diffraction v2: baseline matcher + nominal-a prior + intensity-weighted forbidden-reflection penalty + snap to nominal.
Eval on self cases: python c3_analysis/diff_v2.py eval   (seeds 1,2)   ; predict: python c3_analysis/diff_v2.py predict
"""
import csv, json, math, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(__file__))
import diff_baseline as B

ROOT = B.ROOT
SNAP = 0.015  # snap a to nominal when within this fraction (assumes truth uses the nominal cell: unverified)
PRIOR = 0.15


def match2(sp, k, prior=PRIOR, snap=SNAP):
    rad = np.hypot(sp[:, 0], sp[:, 1]) * k
    inten = np.maximum(sp[:, 2], 1e-9)
    best = None
    for spec, a0 in B.NOMINAL.items():
        g = B.ALLOWED[spec]
        for a in np.arange(a0 * 0.94, a0 * 1.06, 0.0005):
            gg = g / a
            gg = gg[gg <= rad.max() * 1.05]
            if gg.size == 0:
                continue
            d = np.abs(rad[:, None] - gg[None, :]) / rad[:, None]
            rec = (d.min(1) < 0.012)  # observed spot explained by an allowed ring
            prec = (d.min(0) < 0.012).mean()
            recw = (inten * rec).sum() / inten.sum()  # intensity-weighted: strong spots must be allowed
            sc = 2 * recw * prec / (recw + prec + 1e-9) - 0.3 * np.mean(d.min(1)) - prior * abs(a / a0 - 1) / 0.02 * 0.1
            if best is None or sc > best[0]:
                best = (sc, spec, a)
    sc, spec, a = best
    a0 = B.NOMINAL[spec]
    return spec, (a0 if abs(a / a0 - 1) < snap else a), a, sc


def evaluate(seeds=(1, 2), **kw):
    sys.path.insert(0, os.path.join(ROOT, "shared"))
    from diff_selfscore import CACHE
    tot, acc = [], []
    for s in seeds:
        for t in json.load(open(os.path.join(CACHE, f"truth_{s}.json"))):
            img = np.load(os.path.join(CACHE, t["file"])); k = float(t["cal"]["k_per_px_invA"])
            sp = B.spots(img)
            if len(sp) < 2:
                spec, a = "au", 4.078
            else:
                spec, a, araw, sc = match2(sp, k, **kw)
            S = (50 if spec == t["specimen"] else 0) + 50 * math.exp(-((a - t["a_A"]) / 0.02) ** 2)
            tot.append(S); acc.append(spec == t["specimen"])
            if spec != t["specimen"]:
                print("MISS", t["file"], t["specimen"], t["zone"], t["cl"], t["dose"], "->", spec, round(a, 3), "n_spots", len(sp))
    print(kw, "score", round(float(np.mean(tot)), 1), "specimen acc", round(float(np.mean(acc)), 2), "n", len(tot))


if __name__ == "__main__":
    if sys.argv[1] == "eval":
        evaluate(prior=2.0); evaluate(prior=2.0, snap=0.0)
    else:
        out = []
        for r in csv.DictReader(open(os.path.join(B.D, "cases.csv"))):
            if r["part"] != "diffraction":
                continue
            sp = B.spots(np.load(os.path.join(B.D, r["file"]))["pattern"])
            if len(sp) < 2:
                spec, a, n = "au", 4.078, len(sp)
            else:
                spec, a, _, _ = match2(sp, float(r["k_per_px_invA"]), prior=2.0)
            out.append(dict(case=r["case"], specimen=spec, a_A=round(float(a), 4)))
            print(out[-1], len(sp), flush=True)
        with open(os.path.join(ROOT, "c3_analysis", "predictions_diff_v2.csv"), "w", newline="") as fh:
            w = csv.DictWriter(fh, ["case", "specimen", "a_A"]); w.writeheader(); w.writerows(out)
