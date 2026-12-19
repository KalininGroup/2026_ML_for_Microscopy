"""Is the single-pattern answer right, and is its uncertainty honest?
python check.py PROCESSES sim SEED   simulated patterns with known tilt, with the brightness and noise of the camera -> results/simulated.json (SEED 1) or simulated_SEED.json
python check.py PROCESSES real       the recorded patterns -> results/recorded.json (then tilt.py compares them with the stage)"""
import json, sys
from multiprocessing import Pool
import numpy as np, cv2
from bands import solve, name, SCALE, accepted, total
LEVEL, NOISE = (0, 1.5, 2.1, 4.6, 16, 46, 100, 220, 800, 3500), (1.6, 1.6, 1.9, 2.9, 4.8, 6.1, 7.5, 10, 50, 130)     # counts and their noise, measured on the recorded frames


def noisy(g, seed):
    """Simulated intensity -> counts of the camera."""
    y, x = np.indices(g.shape); I = g / g[np.hypot(x - 259, y - 256) < 20].mean() * 3500 + 1.4; return np.maximum(I + np.random.default_rng(seed).normal(size=g.shape) * np.interp(I, LEVEL, NOISE), 0).astype(np.float32)


def record(q):
    m = name(q) if len(q["bands"]) else dict(names=[], rotation=None, rms=None)
    return dict(pole=np.round((q["pole"] - q["beam"]) / SCALE, 4).tolist(), uncertainty=round(total(q), 4), accepted=accepted(q), support=round(float(q["support"]), 1), star_rotation=m["rotation"], star_rms=m["rms"] and round(m["rms"], 2),
                bands=[dict(plane=n, angle=round(float(np.degrees(b["angle"]) % 180), 1), width=round(b["width"] / SCALE, 2), strength=round(b["z"], 1)) for n, b in zip(m["names"], q["bands"])])


if __name__ == "__main__":
    n, what = int(sys.argv[1]), sys.argv[2]; cv2.setNumThreads(1)
    if what == "sim":
        seed = int(sys.argv[3]); S = np.load("../../outputs/1.28/sim_%d.npz" % seed); img = [noisy(g, 100 * seed + k) for k, g in enumerate(S["img"])]; head = [dict(tilt=np.round(t, 4).tolist()) for t in S["tilt"]]
    else:
        from data import frames
        F = frames("../../data/1.28"); img = [f["img"] for f in F]; head = [dict(frame=f["name"][:8], tilt=f["tilt"]) for f in F]
    with Pool(n) as P: R = [{**h, **record(q)} for h, q in zip(head, P.map(solve, img, chunksize=1))]
    json.dump(R, open("results/%s.json" % ("recorded" if what == "real" else "simulated" if seed == 1 else "simulated_%d" % seed), "w"), separators=(",", ":"))
    for r in R: print(r.get("frame", ""), r["tilt"], "pole", r["pole"], "+- %.3f" % r["uncertainty"], "yes" if r["accepted"] else "NO", "support", r["support"], "star", r["star_rotation"], r["star_rms"], " ".join(b["plane"] for b in r["bands"]))
    if what == "sim":
        T, p, s, ok = [np.array([r[k] for r in R]) for k in ("tilt", "pole", "uncertainty", "accepted")]; e = np.hypot(*(p - T).T); far = np.hypot(*T.T)
        print("patterns %d, accepted %d | under 4 deg: %d of %d, over: %d of %d" % (len(R), ok.sum(), ok[far < 4].sum(), (far < 4).sum(), ok[far >= 4].sum(), (far >= 4).sum()))
        print("accepted: error median %.3f, 90 %% %.3f, worst %.3f deg | over 0.3 deg: %d | stated median %.3f | within 1 and 2 stated: %.0f %%, %.0f %% (Gaussian in two axes: 39 %%, 86 %%)" % (np.median(e[ok]), np.quantile(e[ok], .9), e[ok].max(), (e[ok] > .3).sum(), np.median(s[ok]), 100 * np.mean(e[ok] < s[ok]), 100 * np.mean(e[ok] < 2 * s[ok])))
        print("refused: error median %.2f, worst %.2f; right within 0.3 deg: %d of %d" % (np.median(e[~ok]), e[~ok].max(), (e[~ok] < .3).sum(), (~ok).sum()) if (~ok).any() else "none refused")
        g = (p[ok] * T[ok]).sum() / (T[ok] ** 2).sum(); print("pole distance found per degree of true tilt: %.3f" % g)
