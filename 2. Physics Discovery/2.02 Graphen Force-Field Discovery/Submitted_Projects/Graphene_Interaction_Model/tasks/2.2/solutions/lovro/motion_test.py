"""2.2 test 3: motion predictions vs persistence on identical links, and whether a restoring force is identifiable.
Links: mutual nearest neighbours between consecutive frames within 0.7 A (half a C-C bond), any species. Every
predictor is scored on exactly the same links. Fit on frame pairs inside 0..39, score on pairs inside 40..49.
Predictors of x(t+1) from frames <= t:
  persist   x(t)
  drift     x(t) + global median displacement of the previous pair (t-1 -> t)
  spring    drift + k * (centroid of the 3 nearest neighbours in frame t - x(t)); in ideal graphene every atom sits at
            the centroid of its three neighbours, so this is a harmonic (valence-spring) restoring force, k fitted on 0..39
Noise control: if positions are true sites plus independent localization noise e, consecutive displacements have
lag-1 correlation -0.5 and the spring term recovers k = var(e)/(var(e) + var(structure)) even with no force. Both are
measured. Run: python motion_test.py  -> motion.json"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from pixel_scale import D
HERE = Path(__file__).resolve().parent
S = float(np.median([r["scale_fft110"] for r in json.load(open(HERE / "scale.json"))]))   # A/px
R_LINK = 0.7 / S


def links(a, b):
    """mutual nearest neighbours a->b within R_LINK; returns index arrays ia, ib"""
    da, ja = cKDTree(b[:, :2]).query(a[:, :2]); db, jb = cKDTree(a[:, :2]).query(b[:, :2])
    ia = np.where((da <= R_LINK) & (jb[ja] == np.arange(len(a))))[0]
    return ia, ja[ia]


def centroid_offset(a):
    """centroid of the 3 nearest neighbours minus the atom (px); NaN where the 3rd neighbour is beyond 1.3 bonds"""
    d, j = cKDTree(a[:, :2]).query(a[:, :2], k=4)
    off = a[j[:, 1:4], :2].mean(1) - a[:, :2]
    off[d[:, 3] > 1.3 * 1.42 / S] = np.nan
    return off


if __name__ == "__main__":
    C = np.load(D / "3DStack13-1-coord.npy", allow_pickle=True).item()
    F = [np.asarray(C[f], float) for f in sorted(C)]
    L = [links(F[t], F[t + 1]) for t in range(len(F) - 1)]
    drift = [np.median(F[t + 1][jb, :2] - F[t][ia, :2], 0) for t, (ia, jb) in enumerate(L)]
    rows = []                                                   # per link: pair t, species, disp, prev drift, centroid offset
    for t in range(1, len(F) - 1):
        ia, jb = L[t]; a = F[t]
        rows.append(dict(t=t, si=a[ia, 2] == 1, d=F[t + 1][jb, :2] - a[ia, :2], dr=np.broadcast_to(drift[t - 1], (len(ia), 2)),
                         c=centroid_offset(a)[ia]))
    fit = [r for r in rows if r["t"] + 1 <= 39]; test = [r for r in rows if r["t"] >= 40]
    cat = lambda rs, k: np.concatenate([r[k] for r in rs])
    # fit k (one scalar, isotropic) by least squares of (d - drift) on centroid offset, frames 0..39, finite rows only
    y = cat(fit, "d") - cat(fit, "dr"); x = cat(fit, "c"); ok = np.isfinite(x).all(1)
    k = float((x[ok] * y[ok]).sum() / (x[ok] ** 2).sum())
    # noise control: lag-1 correlation of consecutive displacements of the same atom (chained links t-1->t->t+1)
    cors = []
    for t in range(1, len(F) - 1):
        ia0, jb0 = L[t - 1]; ia1, jb1 = L[t]
        pos = {j: i for i, j in enumerate(jb0)}; common = [(pos[i], n) for n, i in enumerate(ia1) if i in pos]
        if len(common) < 50: continue
        p, n = map(np.array, zip(*common))
        d0 = F[t][jb0[p], :2] - F[t - 1][ia0[p], :2]; d1 = F[t + 1][jb1[n], :2] - F[t][ia1[n], :2]
        d0 = d0 - np.median(d0, 0); d1 = d1 - np.median(d1, 0)
        cors.append(float((d0 * d1).sum() / np.sqrt((d0 ** 2).sum() * (d1 ** 2).sum())))
    out = dict(scale_A_per_px=S, link_radius_A=0.7, k_fit=k, lag1_corr_median=float(np.median(cors)),
               lag1_corr_fit=float(np.median(cors[:38])), lag1_corr_test=float(np.median(cors[39:])), test={})
    print("scale %.4f A/px, link radius 0.7 A; fitted k = %.3f (frames 0..39)" % (S, k))
    print("lag-1 displacement correlation: median %.3f (0..39: %.3f, 40..49: %.3f); pure localization noise gives -0.5" % (out["lag1_corr_median"], out["lag1_corr_fit"], out["lag1_corr_test"]))
    preds = {"persist": lambda r: np.zeros_like(r["d"]), "drift": lambda r: r["dr"],
             "spring": lambda r: r["dr"] + k * np.nan_to_num(r["c"])}
    for name, f in preds.items():
        med = [float(np.median(np.linalg.norm(r["d"] - f(r), axis=1))) * S for r in test]
        si = np.concatenate([np.linalg.norm(r["d"] - f(r), axis=1)[r["si"]] for r in test]) * S
        out["test"][name] = dict(median_frame_error_A=float(np.median(med)), pooled_si_error_A=float(np.mean(si)), n_si=int(len(si)),
                                 per_frame=med)
        print("%-8s median per-frame error %.4f A | pooled Si error %.4f A (n=%d)" % (name, np.median(med), si.mean(), len(si)))
    nl = [len(r["d"]) for r in test]; print("test links per pair: %d-%d (pairs %d)" % (min(nl), max(nl), len(nl)))
    w = {n: sum(a < b for a, b in zip(out["test"]["spring"]["per_frame"], out["test"][n]["per_frame"])) for n in ("persist", "drift")}
    print("spring better than persist on %d/%d frames, than drift on %d/%d" % (w["persist"], len(nl), w["drift"], len(nl)))
    json.dump(out, open(HERE / "motion.json", "w"), indent=1)
