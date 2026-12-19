"""Challenge 1.10 -- sample, instrument or beam?

Every feature maps to a sentence a microscopist would say out loud, because
the challenge asks for methods you can explain:

    "the image moved by more than the stage log admits"  -> drift_nm
    "something changed, and by how much"                 -> d_last / d_mean
    "the change was already there at frame 1"            -> q1
    "it jumped once and stopped"                         -> jump
    "it kept going"                                      -> ramp / spec_ramp
    "the optics changed"                                 -> aniso_step / hf_trend
    "the specimen lost contrast"                         -> contrast_drop

The model is deliberately small: 30 labelled cases cannot support more.
"""
from __future__ import annotations

import csv
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter, shift as ndshift
from scipy.stats import spearmanr
from skimage.registration import phase_cross_correlation

warnings.filterwarnings("ignore")

ROOT = (Path(__file__).resolve().parents[1] / "data" / "temview-hackathon2026"
        / "challenges" / "05-sample-instrument-beam")
ORIGINS = ("sample", "instrument", "beam")

# What the README says is fair to use: UiO-66 only occurs as beam; Au, Si and
# SrTiO3 never do. Graphene and apoferritin occur in all three classes.
ALLOWED = {"mof": ("beam",), "au": ("sample", "instrument"),
           "si": ("sample", "instrument"), "sto": ("sample", "instrument"),
           "gr": ORIGINS, "bio": ORIGINS}

# candidate feature sets for the leaderboard in main()
SUBSETS = {
    "physics-8": ["drift_nm", "d_last", "q1", "jump",
                  "spec_tot", "spec_ramp", "aniso_step", "hf_trend"],
    "n-stable-8": ["drift_nm", "d_mean", "d_last", "spec_step",
                   "spec_ramp", "aniso_step", "hf_trend", "contrast_drop"],
    "no-spectral": ["drift_nm", "d_last", "q1", "jump", "aniso_step"],
    "everything": ["drift_nm", "d_last", "d_mean", "q1", "jump", "ramp",
                   "spec_tot", "spec_step", "spec_ramp", "aniso_step",
                   "hf_trend", "contrast_drop"],
}


# ------------------------------------------------------------------ data

def load_cases(root=ROOT):
    cases = {r["case"]: r for r in csv.DictReader(open(root / "data/cases.csv"))}
    labels = {r["case"]: r["origin"]
              for r in csv.DictReader(open(root / "data/dev_labels.csv"))}
    return cases, labels


def load_case(case, root=ROOT):
    d = np.load(root / "data" / "series" / f"{case}.npz")
    return d["frames"].astype(np.float32), d["stage_nm"].astype(np.float64)


# ------------------------------------------------- registration physics

def _corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def content_shift_px(frames, sigma=1.0):
    """Measured content motion of each frame w.r.t. frame 0, in (x, y) pixels.

    sigma=1 only: heavier blur destroys the envelope and the estimator locks
    onto the wrong peak (we measured this: sigma>=2 is much worse).
    """
    g = np.stack([gaussian_filter(x.astype(np.float64), sigma) for x in frames])
    out = []
    for k in range(len(g)):
        s, _, _ = phase_cross_correlation(g[0], g[k], upsample_factor=20)
        out.append([-s[1], -s[0]])          # (row, col) -> (x, y); content = -shift
    return np.array(out)


def fit_sign(cases, labels, root=ROOT):
    """The stage-log -> image-motion sign is an instrument property.

    Calibrate once on dev cases labelled `sample`, where the log is right by
    construction, then reuse it for every case including the hidden test set.
    """
    err = {1.0: [], -1.0: []}
    for case, lab in labels.items():
        if lab != "sample":
            continue
        frames, stage = load_case(case, root)
        meas_nm = content_shift_px(frames) * float(cases[case]["pixel_A"]) / 10.0
        for s in err:
            err[s].append(float(np.median(np.linalg.norm(meas_nm - s * stage, axis=1))))
    return min(err, key=lambda s: float(np.median(err[s])))


def aligned_change(frames, px, local=1.5, step=0.5):
    """Residual 1-corr after removing the logged motion, allowing +-local px.

    Undoing the log first, then searching only a small neighbourhood, keeps the
    estimator honest: it cannot "find" a large spurious shift in a lattice.
    """
    t = int(np.ceil(np.abs(px).max())) + 3
    t = min(t, min(frames.shape[1:]) // 4)
    reg = np.stack([ndshift(frames[i], (px[i, 1], px[i, 0]), order=1, mode="nearest")
                    for i in range(len(frames))])[:, t:-t, t:-t]
    offs = np.arange(-local, local + 1e-9, step)
    d = []
    for i in range(1, len(frames)):
        best = max(_corr(reg[0], ndshift(reg[i], (dy, dx), order=1, mode="nearest"))
                   for dy in offs for dx in offs)
        d.append(1.0 - best)
    return np.array(d)


# ------------------------------------------------------ invariant spectra

def radial_profile(img, nbins=10):
    """Log power in radial bins. Translation-invariant, so the stage log and
    its 0.02 nm readout error drop out entirely."""
    F = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    n = img.shape[0]
    yy, xx = np.indices((n, n))
    r = np.hypot(yy - n // 2, xx - n // 2)
    idx = np.clip((r / (n / 2) * nbins).astype(int), 0, nbins - 1)
    tot = np.bincount(idx.ravel(), minlength=nbins)
    val = np.bincount(idx.ravel(), weights=np.log1p(F).ravel(), minlength=nbins)
    return val / np.maximum(tot, 1)


def anisotropy(img):
    """Vertical/horizontal power ratio. An astigmatism step moves it; a pure
    translation does not."""
    F = np.abs(np.fft.fftshift(np.fft.fft2(img - img.mean()))) ** 2
    n = img.shape[0]
    yy, xx = np.indices((n, n))
    dy, dx = yy - n // 2, xx - n // 2
    m = np.hypot(dy, dx) > 0.05 * n
    v = F[m & (np.abs(dx) < np.abs(dy))].mean()
    h = F[m & (np.abs(dy) <= np.abs(dx))].mean()
    return float(v / (h + 1e-12))


# ------------------------------------------------------------- features

def features(frames, stage_nm, pixel_A, sign):
    """Return one dict per case. Works for any n >= 2; growth features need n >= 3."""
    f = np.asarray(frames, np.float64)
    f = f / f.mean((1, 2), keepdims=True)
    n = len(f)
    stage = np.asarray(stage_nm, np.float64)
    px = stage * 10.0 / pixel_A                       # logged motion in (x, y) px

    # 1. motion the log does not explain, in nanometres (readout error 0.02 nm)
    meas_nm = content_shift_px(f) * pixel_A / 10.0
    drift_nm = float(np.median(np.linalg.norm(meas_nm - sign * stage, axis=1)))

    # 2. what is left once the logged motion is removed
    d = aligned_change(f, px)
    d_last = float(d[-1])
    safe = max(d_last, 1e-6)
    shrink = d_last / (d_last + 0.08)                 # ratios are meaningless at d_last~0
    q1 = float(d[0] / safe) * shrink
    jump = float(max(np.diff(d).max(), 0.0) / safe) * shrink if n > 2 else 0.0
    ramp = float(spearmanr(np.arange(1, n), d).statistic) if n >= 3 else 0.0

    # 3. translation-invariant change: optics and specimen, not position
    rad = np.stack([radial_profile(x) for x in f])
    dist = np.linalg.norm(rad - rad[0], axis=1)
    steps = np.linalg.norm(np.diff(rad, axis=0), axis=1)
    ani = np.array([anisotropy(x) for x in f])
    sd = f.std((1, 2))

    return dict(
        drift_nm=min(drift_nm, 4.0),
        d_last=d_last,
        d_mean=float(d.mean()),
        q1=q1,
        jump=jump,
        ramp=ramp,
        spec_tot=float(dist.max()),
        spec_step=float(steps.mean()),
        spec_ramp=float(spearmanr(np.arange(n), dist).statistic) if n >= 3 else 0.0,
        aniso_step=float(np.abs(np.diff(ani)).max()),
        hf_trend=float(spearmanr(np.arange(n), rad[:, -3:].mean(1)).statistic) if n >= 3 else 0.0,
        contrast_drop=float(1.0 - sd[-1] / max(sd[0], 1e-9)),
    )


# -------------------------------------------------------------- scoring

def macro_f1(y, pred, mask):
    """Exactly the organisers' metric: 100 x macro-F1 over the masked cases."""
    f1 = []
    for o in ORIGINS:
        tp = sum(y[i] == o and pred[i] == o for i in range(len(y)) if mask[i])
        fp = sum(y[i] != o and pred[i] == o for i in range(len(y)) if mask[i])
        fn = sum(y[i] == o and pred[i] != o for i in range(len(y)) if mask[i])
        f1.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return 100.0 * float(np.mean(f1))


def loo_predict(X, y, spec, C=0.2):
    """Leave-one-out with the fair specimen constraint applied to the probabilities."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    pred = []
    for i in range(len(y)):
        tr = np.arange(len(y)) != i
        sc = StandardScaler().fit(X[tr])
        m = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(sc.transform(X[tr]), y[tr])
        p = m.predict_proba(sc.transform(X[i:i + 1]))[0]
        ok = [j for j, o in enumerate(m.classes_) if o in ALLOWED[spec[i]]]
        pred.append(m.classes_[ok[int(np.argmax(p[ok]))]])
    return np.array(pred)


# ----------------------------------------------------------------- main

def main():
    cases, labels = load_cases()
    sign = fit_sign(cases, labels)
    print(f"stage-log -> image-motion sign, calibrated on dev/sample: {sign:+.0f}\n")

    rows = []
    for case, lab in sorted(labels.items()):
        frames, stage = load_case(case)
        rows.append(dict(case=case, label=lab, specimen=cases[case]["specimen"],
                         **features(frames, stage, float(cases[case]["pixel_A"]), sign)))

    keys = [k for k in rows[0] if k not in ("case", "label", "specimen")]
    print(f"{'case':10s} {'label':11s} {'spec':5s}" + "".join(f"{k[:9]:>10s}" for k in keys))
    for r in rows:
        print(f"{r['case']:10s} {r['label']:11s} {r['specimen']:5s}"
              + "".join(f"{r[k]:10.2f}" for k in keys))

    print("\nper-class medians")
    print(f"{'feature':14s}" + "".join(f"{o:>11s}" for o in ORIGINS))
    for k in keys:
        print(f"{k:14s}" + "".join(
            f"{np.median([r[k] for r in rows if r['label'] == o]):11.2f}" for o in ORIGINS))

    y = np.array([r["label"] for r in rows])
    spec = np.array([r["specimen"] for r in rows])
    allm = np.ones(len(y), bool)
    hard = np.isin(spec, ("gr", "bio"))

    def score(pred):
        a, c = macro_f1(y, pred, allm), macro_f1(y, pred, hard)
        return a, c, (a + c) / 2

    # their baseline, same cases, same metric
    sys.path.insert(0, str(ROOT))
    import baseline as bl
    base = []
    for r in rows:
        frames, stage = load_case(r["case"])
        base.append(bl.classify(bl.features(frames, stage, float(cases[r["case"]]["pixel_A"]))))
    base = np.array(base)
    ba, bc, bf = score(base)

    print(f"\n{'feature set':14s} {'all':>6s} {'contested':>10s} {'final':>6s} {'misses':>7s}")
    print(f"{'their baseline':14s} {ba:6.1f} {bc:10.1f} {bf:6.1f} {sum(base != y):7d}")

    best, best_pred, best_score = None, None, -1.0
    for name, cols in SUBSETS.items():
        X = np.array([[r[k] for k in cols] for r in rows])
        pred = loo_predict(X, y, spec)
        a, c, s = score(pred)
        print(f"{name:14s} {a:6.1f} {c:10.1f} {s:6.1f} {sum(pred != y):7d}")
        if s > best_score:
            best, best_pred, best_score = name, pred, s

    # paired bootstrap: the correct test for "we beat the baseline"
    rng = np.random.default_rng(0)
    diffs = []
    for _ in range(2000):
        idx = rng.integers(0, len(y), len(y))
        ours = (macro_f1(y[idx], best_pred[idx], np.ones(len(idx), bool))
                + macro_f1(y[idx], best_pred[idx], np.isin(spec[idx], ("gr", "bio")))) / 2
        theirs = (macro_f1(y[idx], base[idx], np.ones(len(idx), bool))
                  + macro_f1(y[idx], base[idx], np.isin(spec[idx], ("gr", "bio")))) / 2
        diffs.append(ours - theirs)
    diffs = np.array(diffs)
    print(f"\nbest = {best} ({best_score:.1f}); paired difference vs their baseline:")
    print(f"  median {np.median(diffs):+.1f}  95% CI [{np.percentile(diffs, 2.5):+.1f}, "
          f"{np.percentile(diffs, 97.5):+.1f}]  P(ours better) = {100 * (diffs > 0).mean():.0f}%")

    print("\nhow many frames decide a case? (same model, first n frames)")
    for n in (5, 4, 3, 2):
        Xn = np.array([[features(*load_case(r["case"])[:1], float(cases[r["case"]]["pixel_A"]), sign)[k]
                        if False else 0.0 for k in SUBSETS[best]] for r in rows])
        preds = []
        for r in rows:
            frames, stage = load_case(r["case"])
            fx = features(frames[:n], stage[:n], float(cases[r["case"]]["pixel_A"]), sign)
            preds.append([fx[k] for k in SUBSETS[best]])
        a, c, s = score(loo_predict(np.array(preds), y, spec))
        note = "" if n >= 4 else "   (shape features ill-defined below 4 frames)"
        print(f"  {n} frames: all={a:5.1f} contested={c:5.1f} final={s:5.1f}{note}")

    print("\nper-case, best set:")
    for r, p in zip(rows, best_pred):
        mark = "ok  " if p == r["label"] else "MISS"
        print(f"  {r['case']}  truth={r['label']:11s} pred={p:11s} {mark} ({r['specimen']})")


if __name__ == "__main__":
    main()