"""Coordination-label checks for the Si classes (answers "are the CN labels from the biased finder coordinates right?").

1. confusion: synthetic MACE structures (3-fold Si_sub3, 4-fold Si_DV4, 2-fold Si_edge2) rendered like the data
   (multipeak.synth settings), fitted with multipeak.fit_instance from finder-like starts -> P(fitted CN | true CN).
   Extra row "3-fold, one C lost": a 3-fold Si whose third C is missing from the start list (what a finder that loses
   a C under the bright Si tail would give; it would be labelled 2-fold / edge).
2. Missing-C test for every 2-fold instance: add a candidate C at the empty third site (opposite the two bonds,
   1.6 Å), refit, and compare chi^2. Calibrated on the synthetic "3-fold, one C lost" (should fire) and true edge
   Si (should not); then applied to the data's finder-2 instances (multipeak.json rows) -> how many "edge" Si are
   really 3-fold with a lost C.
Usage: python cn_confusion.py synth [n_rep] | data | both [n_rep]   -> cn_confusion.json
"""
import json, sys
import numpy as np
from scipy.spatial import cKDTree
from multipeak import fit_instance, si_c, load, PX, RB
from imgmodel import psf_profile

NOISE, A_SI, A_C, BG = 0.053, 0.25, 0.06, 0.04
rp, PROF_SI = psf_profile(0.30); _, PROF_C = psf_profile(0.35)


def render(dv, cls, rng, n=61):
    ang = rng.uniform(0, 2 * np.pi); R = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    rc = np.array([30.0, 30.0]) + rng.uniform(-0.5, 0.5, 2) + (dv @ R.T)[:, ::-1] / PX
    yy, xx = np.mgrid[0:n, 0:n].astype(float); img = np.full((n, n), BG)
    for (y, x), s in zip(rc, cls):
        rr = np.hypot(yy - y, xx - x) * PX
        img += A_SI * np.interp(rr, rp, PROF_SI, right=0) if s else A_C * np.interp(rr, rp, PROF_C, right=0)
    return img + rng.normal(0, NOISE, img.shape), rc


def finder_start(rc, k, rng):
    st = rc + rng.normal(0, 0.08 / PX, rc.shape)
    dd = np.hypot(*(rc - rc[k]).T) * PX; sh = (dd > 0) & (dd < RB)
    st[sh] -= 0.05 / PX * (rc[sh] - rc[k]) / (dd[sh, None] / PX)
    return st


def chi2(fr, img):
    return fr["rms"] ** 2  # mean squared residual over the same fit disc


def missing_c_test(img, rc, cl, k):
    """Delta chi^2 (in units of noise^2 x pixels) from adding a C at the empty third site of a 2-fold Si.
    Returns None if the site is already occupied (another atom within 1.0 Å) or the fit fails."""
    d = np.hypot(*(rc - rc[k]).T) * PX; nb = np.where((d > 0) & (d < RB) & (cl == 0))[0]
    if len(nb) != 2: return None
    u = (rc[nb] - rc[k]) / (d[nb, None] / PX); w = -(u[0] + u[1])
    if np.linalg.norm(w) < 0.2: return None  # bonds nearly opposite: no defined third site
    site = rc[k] + w / np.linalg.norm(w) * 1.6 / PX
    if np.min(np.hypot(*(rc - site).T)) * PX < 1.0: return None
    f0 = fit_instance(img, rc, cl, k)
    f1 = fit_instance(img, np.vstack([rc, site]), np.r_[cl, 0], k)
    if f0 is None or f1 is None: return None
    h = int(np.ceil(4.2 / PX)); yy, xx = np.mgrid[-h:h + 1, -h:h + 1]
    npix = int((np.hypot(yy, xx) * PX < 3.0).sum())
    return float(npix * (f0["rms"] ** 2 - f1["rms"] ** 2) / NOISE ** 2)


def synth(n_rep=60, seed=1):
    from ase.io import read
    rng = np.random.default_rng(seed); conf = {}; mtest = {}
    for name, true_cn in (("Si_sub3", 3), ("Si_DV4", 4), ("Si_edge2", 2), ("Si_sub3_lost", 3)):
        a = read(f"models/{name.replace('_lost', '')}.extxyz"); sym = np.array(a.get_chemical_symbols())
        k0 = int(np.where(sym == "Si")[0][0]); L = a.cell.diagonal()[:2]
        dv = (a.positions[:, :2] - a.positions[k0, :2] + L / 2) % L - L / 2
        sel = np.hypot(*dv.T) < 7.0; dv = dv[sel]; cls = (sym[sel] == "Si").astype(int); k = int(np.argmin(np.hypot(*dv.T)))
        cnts = {}; dch = []
        for _ in range(n_rep):
            img, rc = render(dv, cls, rng); st = finder_start(rc, k, rng); cl = cls.copy()
            if name.endswith("_lost"):  # the finder lost one first-shell C: drop it from the atom list
                dd = np.hypot(*(rc - rc[k]).T) * PX; j = rng.choice(np.where((dd > 0) & (dd < RB))[0])
                st = np.delete(st, j, 0); cl = np.delete(cl, j); k2 = k - (j < k)
            else:
                k2 = k
            fr = fit_instance(img, st, cl, k2)
            if fr is None: continue
            c = int(len(si_c(fr, None, fr["n_si"]))); cnts[c] = cnts.get(c, 0) + 1
            if name in ("Si_edge2", "Si_sub3_lost"):
                x = missing_c_test(img, st, cl, k2)
                if x is not None: dch.append(x)
        conf[name] = dict(true_cn=true_cn, fitted_cn={str(c): v for c, v in sorted(cnts.items())})
        print(name, "fitted CN", dict(sorted(cnts.items())), flush=True)
        if dch:
            mtest[name] = dch
            print(f"  missing-C dchi2: median {np.median(dch):.1f}, 5/95 % {np.percentile(dch, 5):.1f} / {np.percentile(dch, 95):.1f}", flush=True)
    # threshold: 95th percentile of the true-edge null distribution
    thr = float(np.percentile(mtest["Si_edge2"], 95)) if "Si_edge2" in mtest else 25.0
    tpr = float(np.mean(np.array(mtest.get("Si_sub3_lost", [0])) > thr))
    print(f"missing-C test: threshold {thr:.1f} (5 % false alarm on true edge Si), detects {tpr:.0%} of 3-fold with a lost C")
    return dict(confusion=conf, missing_c=dict(threshold=thr, power=tpr, null=mtest.get("Si_edge2"), lost=mtest.get("Si_sub3_lost")))


def data(thr):
    S, F = load(); rows = json.load(open("multipeak.json")); out = []
    for r in rows:
        if r["cn_finder"] != 2: continue
        t, k = r["t"], r["k"]; rc = F[t][:, :2].astype(float); cl = F[t][:, 2].astype(int)
        x = missing_c_test(S[t], rc, cl, k)
        if x is not None: out.append(dict(t=t, k=k, dchi2=x))
    v = np.array([o["dchi2"] for o in out]); frac = float(np.mean(v > thr)) if len(v) else float("nan")
    print(f"data finder-2 Si: {len(v)} testable of {sum(r['cn_finder'] == 2 for r in rows)}; dchi2 median {np.median(v):.1f}; "
          f"{frac:.0%} above threshold {thr:.1f} (a 3-fold Si with a lost C)")
    return dict(n=len(v), frac_above=frac, dchi2=v.round(2).tolist(), rows=out)


if __name__ == "__main__":
    mode = sys.argv[1]; n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    res = json.load(open("cn_confusion.json")) if mode == "data" else {}
    if mode in ("synth", "both"): res["synth"] = synth(n)
    if mode in ("data", "both"):
        s = res["synth"]["missing_c"]; d = data(s["threshold"])
        # correct the data fraction for false alarms (5 %) and power: true lost-C fraction
        d["lost_c_fraction_corrected"] = float(np.clip((d["frac_above"] - 0.05) / max(s["power"] - 0.05, 1e-3), 0, 1))
        print(f"corrected fraction of finder-2 Si that are 3-fold with a lost C: {d['lost_c_fraction_corrected']:.0%}")
        res["data"] = d
    json.dump(res, open("cn_confusion.json", "w"), indent=1)
