"""Second method, for comparison: the pole by registration to the other frames (register.py). Tilt change measured on the pattern (pole displacement / Bragg scale) against the file-name tilts."""
import glob, json
import numpy as np
from data import frames
from pole import find
from register import prepare, locate, reference

SCALE = 21.5  # px per degree, from crystal.py (Bragg widths of GaAs at 300 kV), no tilt label used
F = frames("../../data/1.28"); P = [prepare(f["img"]) for f in F]
k0 = [f["name"].startswith("21.08.52") for f in F].index(True); at = find(F[k0]["img"], 60)[0]
R = [locate(*p[:2], *P[k0][:2], at) for p in P]
for _ in range(2):
    R = [locate(*P[k][:2], *reference(P, [r[0] for r in R], [j for j in range(len(F)) if not P[j][3] and R[j][2] > 1.25 and F[j]["tilt"] != F[k]["tilt"]], at), at) for k in range(len(F))]
pole = np.array([r[0] - p[2] for r, p in zip(R, P)]); conf = np.array([r[2] for r in R]); ap = np.array([p[3] for p in P])
tilt = np.array([f["tilt"] or (np.nan, np.nan) for f in F]); good = ~ap & (conf > 1.15)
print("full frames", (~ap).sum(), "accepted", good.sum(), "| aperture frames", ap.sum(), "with confidence", np.round(conf[ap], 2))
for name, fix, run in (("alpha run (beta = 0.24)", 1, 0), ("beta run (alpha = -0.80)", 0, 1)):
    k = np.nonzero(good & (np.abs(tilt[:, fix] - (.24, -.80)[fix == 0]) < .005))[0]; t, p = tilt[k, run], pole[k] / SCALE
    A = np.c_[t, np.ones(len(k))]; W, *_ = np.linalg.lstsq(A, p, rcond=None); res = np.linalg.norm(p - A @ W, axis=1)
    loo = [];
    for i in range(len(k)):
        m = np.arange(len(k)) != i; w, *_ = np.linalg.lstsq(np.c_[p[m], np.ones(m.sum())], t[m], rcond=None); loo.append(abs(np.r_[p[i], 1] @ w - t[i]))
    print(name, "n", len(k), "| degrees seen on the pattern per degree in the file name: %.2f" % np.linalg.norm(W[0]), "direction %.0f deg" % np.degrees(np.arctan2(W[0, 1], W[0, 0])), "| residual median %.2f max %.2f deg" % (np.median(res), res.max()), "| leave-one-out error median %.2f max %.2f" % (np.median(loo), max(loo)))
    for i in np.argsort(t): print("   %6.2f  pole at (%.2f, %.2f) deg  time %s  conf %.2f" % (t[i], *p[i], F[k[i]]["name"][:8], conf[k[i]]))
import h5py
from bands import disc
one = json.load(open("results/recorded.json")); beam = np.array([disc(f["img"], p[2])[0] for f, p in zip(F, P)]); far = np.array([np.hypot(*(np.array(q["pole"]) * SCALE + b - r[0])) / SCALE for q, b, r in zip(one, beam, R)]); ok = np.array([q["accepted"] for q in one])
print("same pole from one pattern alone (bands.py) and from the registration, accepted patterns %d: distance median %.3f, worst %.3f deg" % (ok.sum(), np.median(far[ok]), far[ok].max()))
for f in sorted(glob.glob("../../data/1.28/*.emd")):
    h = h5py.File(f); g = h["Data/Image"]; md = json.loads(bytes(g[list(g)[0]]["Metadata"][:, 0]).rstrip(b"\0").decode()); s = md["Stage"]
    print(f[-45:], {q: round(np.degrees(float(v)), 3) for q, v in s.items() if "Tilt" in q}, md["Optics"].get("CameraLength"))
