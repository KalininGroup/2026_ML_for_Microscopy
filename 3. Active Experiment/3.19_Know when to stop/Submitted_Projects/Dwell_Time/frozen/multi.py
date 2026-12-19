"""Measurements on every acquisition unit (starter subset + development instruments).

Registered frames share one scale per region type, so pixel size is taken from the frame kind:
Detail 0.01923 um/px, Overview 0.10417 um/px (Helios NanoLab reference frame).
Per unit and view: 2-class fraction at physical blurs, darkest-of-3 fraction, dark-class spread,
scale instability, and the dark-and-smooth estimate (bse_high only).
"""
import json
import sys
import numpy as np
import cv2
from skimage.filters import threshold_otsu, threshold_multiotsu

PX = {"Detail": 0.0192308, "Overview": 0.104167}
SIG = [0.3, 0.45, 0.65, 1.0]


def norm(a):
    a = a.astype(np.float32)
    lo, hi = np.percentile(a, [1, 99])
    return np.clip((a - lo) / (hi - lo + 1e-6), 0, 1)


def feats(im, p, high):
    r = {}
    for s in SIG:
        sm = cv2.GaussianBlur(im, (0, 0), s / p)
        t = threshold_otsu(sm)
        r[f"G{s}"] = float((sm < t).mean())
        r[f"T3_{s}"] = float((sm < threshold_multiotsu(sm, 3)[0]).mean())
        if s == 0.45:
            a, b = sm[sm < t], sm[sm >= t]
            r["spread"] = float(a.std() / (b.mean() - a.mean() + 1e-6))
            dark = sm < t
    r["scale"] = abs(r["G0.3"] - r["G0.65"])
    if high:
        d = im - cv2.GaussianBlur(im, (0, 0), max(0.1 / p, 0.7))
        for w, R in ((0.3, 0.6), (0.6, 1.0)):
            e = np.log(cv2.GaussianBlur(d * d, (0, 0), w / p) + 1e-7)
            tex = (dark & (e >= threshold_otsu(e[dark]))).astype(np.uint8)
            k = max(int(round(R / p)), 1)
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * k + 1, 2 * k + 1))
            patch = cv2.morphologyEx(tex, cv2.MORPH_OPEN, ker).astype(bool)
            r[f"ds_{w}_{R}"] = float((dark & ~patch).mean())
    r["noise"] = float((im - cv2.blur(im, (3, 3))).std())
    return r


def run(split):
    if split == "starter":
        base = "/home/claude/ext/michack3-reliable-sem/data/processed"
        idx = json.load(open(f"{base}/index.json"))["regions"]
        units = []
        for u in idx:
            kind = "Detail" if "_Detail_" in u["roi"] else "Overview"
            units.append(dict(roi="Helios_" + u["roi"] + "_10kV", src=u["roi"], specimen=u["specimen"], sem="Helios NanoLab",
                              voltage=10000, kind=kind, field="Helios NanoLab|" + u["roi"],
                              cost={v: u["views"][v]["dwell_s"] for v in ("bse_low", "bse_high")}))
        load = lambda u, v: np.load(f"{base}/images/{u['src']}__{v}.npy")
        lab = lambda u: np.load(f"{base}/labels/{u['src']}.npy")
    else:
        base = f"/home/claude/kws/extra/{split}/processed"
        idx = json.load(open(f"{base}/index.json"))["regions"]
        units = [dict(roi=u["roi"], src=u["roi"], specimen=u["specimen"], sem=u["sem"], voltage=u["voltage"],
                      kind=u["kind"], field=u["field"],
                      cost={v: u["views"][v]["dwell_s"] for v in ("bse_low", "bse_high")}) for u in idx]
        load = lambda u, v: np.load(f"{base}/images/{u['src']}__{v}.npy")
        lab = lambda u: np.load(f"{base}/labels/{u['src']}.npy")
    out = []
    for u in units:
        p = PX[u["kind"]]
        u["region"] = u["specimen"] + "_" + u["kind"] + "_" + ("Nital" if "Nital" in u["field"] else "Vilella")
        u["ref"] = float(lab(u).mean())
        u["side"] = int(lab(u).shape[0])
        u["low"] = feats(norm(load(u, "bse_low")), p, False)
        u["high"] = feats(norm(load(u, "bse_high")), p, True)
        out.append(u)
        print(u["roi"], round(u["ref"], 3), flush=True)
    json.dump(out, open(f"/home/claude/kws/multi_{split}.json", "w"), indent=1)


if __name__ == "__main__":
    run(sys.argv[1])
