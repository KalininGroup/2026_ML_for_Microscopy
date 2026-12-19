import sklearn.ensemble  # must precede torch: fixes the libomp clash
"""Detector v5, method A: dense random forest on a generic multi-scale filter bank
(Cao et al. 2019 approach) + 3 long-range air-fraction channels from v4.

Standalone, unattended. Also holds the helpers shared with detector_v5_unet.py
(criteria, post-processing, PRIMARY endpoint, figure 07, report writing).

  python detector_v5_rf.py            # full run (LOO on TRAIN, freeze, TEST once, report)
  python detector_v5_rf.py --smoke    # tiny budget, writes only to results/v5_smoke/, never opens TEST
"""
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.feature import multiscale_basic_features
from skimage.morphology import skeletonize
from skimage.transform import resize

import detector_v3 as d3
import separation as sep
from profile_all import CASES, load

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
SMOKE = "--smoke" in sys.argv
OUT = RES / "v5_smoke" if SMOKE else RES
OUT.mkdir(exist_ok=True)
FIG = RES / "figures_final"
TRAIN = ["TEM 11", "TEM 17", "TEM 26", "TEM 28", "TEM 38"]
TEST = ["TEM 39", "TEM 44", "TEM 46"]
DET_PX = 5.51
MIN_COMP_NM = 500
CAP_S = 60 * 60
N_PIX = 200_000
POS_SHARE = 0.25
RF_THR = [0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
FIG_IMAGE = "TEM 39"           # panel A/B image, fixed before any result
T0 = time.time()

CRITERIA = {
    "written_before_training": True,
    "primary": {"what": "median SEPARATION (rule b, native pixels) along the skeleton of the predicted mask "
                        "vs along the doctor's mask, same image",
                "pass": "|difference| <= 15 nm AND bootstrap 95% CIs overlap, on at least 2 of the 3 TEST images",
                "max_diff_nm": 15, "min_images": 2},
    "secondary": {"what": "Dice vs doctor's brush mask on TEST (mean over the 3 images)",
                  "pass": "Dice >= 0.40 AND Dice/ceiling >= 0.55", "dice_min": 0.40, "dice_frac_min": 0.55},
    "sanity_gate": {"pass": "predicted band area <= 10% of the image on every TEST image", "area_max": 0.10},
    "old_rule_v1_v4": "false detected length <= 30% and Dice >= 0.5 x ceiling (hand-made detectors; kept on record)",
    "split": {"train": TRAIN, "test": TEST, "excluded": ["TEM 05", "SEM 0031"]},
}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[RF]" if "unet" not in sys.argv[0] else "[UNET]", *a, flush=True)


def guarded(fn, *a, **k):
    try:
        return fn(*a, **k)
    except Exception:
        log("ERROR in", fn.__name__, "\n" + traceback.format_exc())
        return None


def write_criteria():
    fn = OUT / "detector_v5_criteria.json"
    if not fn.exists():
        CRITERIA["written_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
        json.dump(CRITERIA, open(fn, "w"), indent=1)
        log("criteria written:", fn.name)
    else:
        log("criteria already on disk, not changed:", fn.name)


# ------------------------------------------------------------------ data
def load_native(name):
    case = [c for c in CASES if c[0] == name][0]
    mask, img, _, px = load(case[1], case[2])
    return img, mask, px


def to5(img, mask, px):
    return d3.to_det(img, mask, px)


def clean(binm, px):
    """Drop connected components whose centre line is shorter than 500 nm."""
    lab, n = ndi.label(binm, structure=np.ones((3, 3)))
    if n == 0:
        return binm
    sk = skeletonize(binm)
    L = ndi.sum(sk, lab, np.arange(1, n + 1)) * px
    keep = np.r_[False, L >= MIN_COMP_NM]
    return keep[lab]


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


# ------------------------------------------------------------------ PRIMARY endpoint
_DOC = None


def doctor_sep(name):
    global _DOC
    if _DOC is None:
        d = pd.read_csv(RES / "separation_ruleb.csv")
        _DOC = d[d.readable]
    return _DOC[_DOC.image == name].sep.values


def primary(name, pred5, method, stage):
    """SEPARATION along the predicted mask at native pixels vs the doctor's mask."""
    img, mask, px = load_native(name)
    predN = resize(pred5.astype(float), img.shape, order=0, anti_aliasing=False) > 0.5
    sep.RULE = "b"
    out = {"pred_n": 0, "pred_median": np.nan, "pred_lo": np.nan, "pred_hi": np.nan}
    if predN.sum() > 0:
        rows, *_ = sep.analyse_arrays(name, img, predN, px)
        s = np.array([r["sep"] for r in rows if r["readable"]])
        pd.DataFrame([dict(method=method, stage=stage, image=name, source="prediction",
                           sep=r["sep"], readable=r["readable"], reason=r["reason"]) for r in rows]).to_csv(
            OUT / "detector_v5_separation.csv", mode="a", index=False,
            header=not (OUT / "detector_v5_separation.csv").exists())
        if len(s):
            lo, hi = sep.boot_ci(s)
            out = {"pred_n": len(s), "pred_points": len(rows), "pred_median": float(np.median(s)),
                   "pred_lo": lo, "pred_hi": hi}
    ds = doctor_sep(name)
    dlo, dhi = sep.boot_ci(ds)
    out.update(doc_n=len(ds), doc_median=float(np.median(ds)), doc_lo=dlo, doc_hi=dhi)
    diff = out["pred_median"] - out["doc_median"]
    overlap = not (out["pred_hi"] < dlo or out["pred_lo"] > dhi) if np.isfinite(diff) else False
    out.update(diff_nm=diff, ci_overlap=bool(overlap),
               agree=bool(np.isfinite(diff) and abs(diff) <= 15 and overlap))
    return out


def evaluate(name, pred5, mask5, px5, method, stage, thr):
    d3.init_sep() if d3.SEP_IMG is None else None
    ceil = d3.ceiling_for(name, mask5, px5)
    dc = dice(pred5, mask5)
    row = dict(method=method, stage=stage, image=name, threshold=thr, dice=dc, ceiling=ceil,
               dice_frac=dc / ceil, area=float(pred5.mean()),
               components=int(ndi.label(pred5, structure=np.ones((3, 3)))[1]))
    pr = guarded(primary, name, pred5, method, stage)
    if pr:
        row.update(pr)
    pd.DataFrame([row]).to_csv(OUT / "detector_v5_results.csv", mode="a", index=False,
                               header=not (OUT / "detector_v5_results.csv").exists())
    log(f"{method} {stage} {name}: Dice {dc:.3f} (ceiling {ceil:.2f}, frac {dc/ceil:.2f}), area {100*row['area']:.1f}%, "
        f"SEP pred {row.get('pred_median', np.nan):.1f} (n={row.get('pred_n', 0)}) vs doctor "
        f"{row.get('doc_median', np.nan):.1f} -> agree {row.get('agree')}")
    return row


def judge(rows):
    """Apply the pre-registered criteria to the TEST rows of one method."""
    R = pd.DataFrame(rows)
    n_agree = int(R.get("agree", pd.Series(False, index=R.index)).fillna(False).astype(bool).sum())
    res = dict(primary_images_agree=n_agree, primary_pass=n_agree >= 2,
               dice_mean=float(R.dice.mean()), dice_frac_mean=float(R.dice_frac.mean()),
               secondary_pass=bool(R.dice.mean() >= 0.40 and R.dice_frac.mean() >= 0.55),
               area_max=float(R.area.max()), sanity_pass=bool(R.area.max() <= 0.10))
    res["overall"] = "PASS" if (res["primary_pass"] and res["sanity_pass"]) else "FAIL"
    return res


def update_json(fn, key, val):
    p = OUT / fn
    d = json.load(open(p)) if p.exists() else {}
    d[key] = val
    json.dump(d, open(p, "w"), indent=1, default=float)


# ------------------------------------------------------------------ RF features
def features(name, img5, px5):
    t = time.time()
    F = multiscale_basic_features(img5.astype(np.float32), intensity=True, edges=True, texture=True,
                                  sigma_min=1, sigma_max=32, channel_axis=None).astype(np.float32)
    import detector_v4 as d4
    C, _ = d4.ctx_features(name, img5, px5)
    air = C[[d4.CTX.index(k) for k in ("air_frac_1um", "air_frac_2um", "air_frac_3um")]].astype(np.float32)
    F = np.concatenate([F, np.moveaxis(air, 0, -1)], axis=-1)
    log(f"features {name}: {F.shape[-1]} channels, {time.time()-t:.0f} s")
    return F


def sample(F, mask5, n, rng):
    pos = np.flatnonzero(mask5.ravel()); neg = np.flatnonzero(~mask5.ravel())
    npos = min(len(pos), int(n * POS_SHARE))
    ip = rng.choice(pos, npos, replace=False); ineg = rng.choice(neg, n - npos, replace=False)
    idx = np.r_[ip, ineg]
    X = F.reshape(-1, F.shape[-1])[idx]
    y = np.r_[np.ones(npos, bool), np.zeros(n - npos, bool)]
    return X, y


def predict(rf, F):
    X = F.reshape(-1, F.shape[-1])
    p = np.empty(len(X), np.float32)
    for s in range(0, len(X), 500_000):
        p[s:s + 500_000] = rf.predict_proba(X[s:s + 500_000])[:, 1]
    return p.reshape(F.shape[:2])


def time_left():
    return CAP_S - (time.time() - T0)


def main_rf():
    log("start; smoke" if SMOKE else "start; full run", "output dir", OUT)
    write_criteria()
    d3.init_sep()
    rng = np.random.default_rng(0)
    imgs = TRAIN[:2] if SMOKE else TRAIN
    n_pix = 5000 if SMOKE else N_PIX
    n_trees = 5 if SMOKE else 100
    data = {}
    for name in imgs:
        img, mask, px = load_native(name)
        img5, mask5, px5 = to5(img, mask, px)
        F = features(name, img5, px5)
        data[name] = (*sample(F, mask5, n_pix, rng), mask5, px5)
        del F
        if time_left() < 0:
            log("HIT TIME CAP"); return
    best_thr = []
    folds = imgs[:1] if SMOKE else imgs
    for held in folds:
        if time_left() < 15 * 60:
            log("HIT TIME CAP (not enough left for another fold; skipping remaining folds)"); break
        X = np.concatenate([data[n][0] for n in imgs if n != held])
        y = np.concatenate([data[n][1] for n in imgs if n != held])
        rf = sklearn.ensemble.RandomForestClassifier(n_estimators=n_trees, max_depth=12, class_weight="balanced",
                                                     n_jobs=-1, random_state=0).fit(X, y)
        img, mask, px = load_native(held)
        img5, mask5, px5 = to5(img, mask, px)
        p = predict(rf, features(held, img5, px5))
        scores = []
        for thr in RF_THR:
            pr = clean(p >= thr, px5)
            scores.append((dice(pr, mask5), thr, pr))
        dc, thr, pr = max(scores, key=lambda s: (np.nan_to_num(s[0]), -s[1]))
        best_thr.append(thr)
        log(f"LOO held {held}: best threshold {thr} (Dice by threshold: "
            + ", ".join(f"{t}:{d:.3f}" for d, t, _ in scores) + ")")
        evaluate(held, pr, mask5, px5, "RF", "loo_train", thr)
    if not best_thr:
        log("no fold finished; RF stops without freezing"); return
    thr = float(np.median(best_thr))
    if SMOKE:
        log("smoke run finished OK (TEST not opened)"); return
    if time_left() < 12 * 60:
        log("HIT TIME CAP before final fit; RF stops, TEST not opened"); return
    X = np.concatenate([data[n][0] for n in imgs]); y = np.concatenate([data[n][1] for n in imgs])
    rf = sklearn.ensemble.RandomForestClassifier(n_estimators=n_trees, max_depth=12, class_weight="balanced",
                                                 n_jobs=-1, random_state=0).fit(X, y)
    names = [f"ms_{i}" for i in range(X.shape[1] - 3)] + ["air_frac_1um", "air_frac_2um", "air_frac_3um"]
    imp = sorted(zip(names, rf.feature_importances_), key=lambda z: -z[1])
    update_json("detector_v5_frozen.json", "rf", dict(
        frozen_at=time.strftime("%Y-%m-%d %H:%M:%S"), threshold=thr, fold_thresholds=best_thr,
        trained_on=imgs, n_trees=n_trees, max_depth=12, pixels_per_image=n_pix, pos_share=POS_SHARE,
        top_importances=[(k, float(v)) for k, v in imp[:10]]))
    log(f"FROZEN rf: threshold {thr}; top importances " + ", ".join(f"{k} {v:.3f}" for k, v in imp[:4]))
    rows = []
    for name in TEST:
        if time_left() < 0:
            log("HIT TIME CAP during TEST; remaining TEST images not run"); break
        img, mask, px = load_native(name)
        img5, mask5, px5 = to5(img, mask, px)
        p = predict(rf, features(name, img5, px5))
        pr = clean(p >= thr, px5)
        np.save(OUT / f"v5_pred_rf_{name.replace(' ', '_')}.npy", pr)
        rows.append(evaluate(name, pr, mask5, px5, "RF", "test", thr))
    if rows:
        j = judge(rows); j["test_images_run"] = len(rows)
        update_json("detector_v5_outcome.json", "rf", j)
        log("RF TEST verdict:", json.dumps(j))


# ------------------------------------------------------------------ figure + reports
def finalize():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.measure import find_contours
    R = pd.read_csv(OUT / "detector_v5_results.csv") if (OUT / "detector_v5_results.csv").exists() else pd.DataFrame()
    S = pd.read_csv(OUT / "detector_v5_separation.csv") if (OUT / "detector_v5_separation.csv").exists() else pd.DataFrame()
    oc = json.load(open(OUT / "detector_v5_outcome.json")) if (OUT / "detector_v5_outcome.json").exists() else {}
    T = R[R.stage == "test"] if len(R) else R
    method = "U-Net" if len(T) and (T.method == "U-Net").any() else "RF"
    predf = OUT / f"v5_pred_{'unet' if method == 'U-Net' else 'rf'}_{FIG_IMAGE.replace(' ', '_')}.npy"
    fig, ax = plt.subplots(1, 3, figsize=(17, 5.6), gridspec_kw=dict(width_ratios=[1.1, 1, 1]))
    img, mask, px = load_native(FIG_IMAGE)
    img5, mask5, px5 = to5(img, mask, px)
    ax[0].imshow(img5, cmap="gray", vmin=0, vmax=255, interpolation="none")
    for c in find_contours(mask5.astype(float), 0.5):
        ax[0].plot(c[:, 1], c[:, 0], color="#00b894", lw=0.8)
    ax[0].plot([], [], color="#00b894", label="doctor's mask")
    if predf.exists():
        pr = np.load(predf)
        for c in find_contours(pr.astype(float), 0.5):
            ax[0].plot(c[:, 1], c[:, 0], color="#f47230", lw=0.8)
        ax[0].plot([], [], color="#f47230", label=f"{method} prediction")
    L = 1000 / px5; H, W = img5.shape
    ax[0].plot([W - 60 - L, W - 60], [H - 60, H - 60], color="white", lw=4)
    ax[0].text(W - 60 - L / 2, H - 80, "1 µm", color="white", ha="center")
    ax[0].legend(loc="upper right", fontsize=8); ax[0].set_axis_off()
    ax[0].set_title(f"A  {FIG_IMAGE} (TEST)", loc="left")
    bins = np.arange(40, 260, 10)
    doc = doctor_sep(FIG_IMAGE)
    ax[1].hist(doc, bins, density=True, alpha=0.6, color="#00b894", label=f"doctor's mask (n={len(doc)})")
    ax[1].axvline(np.median(doc), color="#00b894", ls="--")
    ax[1].text(np.median(doc), ax[1].get_ylim()[1] * 0.95, f" {np.median(doc):.0f} nm", color="#191919")
    if len(S):
        sp = S[(S.image == FIG_IMAGE) & (S.stage == "test") & (S.method == method) & S.readable.astype(bool)].sep
        if len(sp):
            ax[1].hist(sp, bins, density=True, alpha=0.6, color="#f47230", label=f"{method} prediction (n={len(sp)})")
            ax[1].axvline(np.median(sp), color="#f47230", ls="--")
            ax[1].text(np.median(sp), ax[1].get_ylim()[1] * 0.85, f" {np.median(sp):.0f} nm", color="#191919")
    ax[1].set_xlabel("distance between the two dark lines, nm"); ax[1].set_ylabel("share of measurements per nm")
    ax[1].legend(fontsize=8); ax[1].set_title("B  SEPARATION along each mask", loc="left")
    meths = [m for m in ("RF", "U-Net") if len(T) and (T.method == m).any()]
    vals = [T[T.method == m].dice.mean() for m in meths]
    ax[2].bar(meths, vals, color="#257de0", width=0.5)
    for i, v in enumerate(vals):
        ax[2].text(i, v + 0.01, f"{v:.2f}", ha="center")
    if len(T):
        ax[2].axhline(T.ceiling.mean(), color="#666666", ls="-", lw=1)
        ax[2].text(-0.45, T.ceiling.mean() + 0.01, f"ceiling vs brush mask {T.ceiling.mean():.2f}", fontsize=8)
    for yv, lab in ((0.693, "SOTA kidney, GPU (0.693)"), (0.712, "inter-expert (0.712)")):
        ax[2].axhline(yv, color="#191919", ls=":", lw=1)
        ax[2].text(len(meths) - 0.55 if meths else 0.5, yv + 0.008, lab, fontsize=8, ha="right")
    ax[2].set_ylim(0, 1); ax[2].set_ylabel("Dice vs doctor's mask (mean of 3 TEST images)")
    ax[2].set_title("C  Segmentation overlap", loc="left")
    fig.suptitle("Automatic membrane detection (v5): what a trained model reaches on 3 unseen images", x=0.01, ha="left")
    fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.12, wspace=0.28)
    target = (OUT if SMOKE else FIG) / "07_automatic.png"
    fig.savefig(target, dpi=130); plt.close(fig)
    log("figure written:", target)
    if SMOKE:
        return
    write_reports(R, oc, method)


def _replace_block(path, tag, text):
    s = path.read_text() if path.exists() else ""
    a, b = f"<!-- {tag}-start -->", f"<!-- {tag}-end -->"
    block = f"{a}\n{text}\n{b}"
    if a in s and b in s:
        s = s[:s.index(a)] + block + s[s.index(b) + len(b):]
    else:
        s = s.rstrip() + "\n\n" + block + "\n"
    path.write_text(s)


def write_reports(R, oc, method):
    T = R[R.stage == "test"]; L = R[R.stage == "loo_train"]
    lines = ["## 13. Detector v5: trained models (automatic, written by the scripts)", ""]
    for m in ("RF", "U-Net"):
        lt, tt = L[L.method == m], T[T.method == m]
        if not len(lt) and not len(tt):
            lines.append(f"**{m}:** no results (see `results/v5_overnight.log`).")
            continue
        if len(lt):
            lines.append(f"**{m}, development (held-out TRAIN):** " + "; ".join(
                f"{r.image[4:]} Dice {r.dice:.2f} (frac {r.dice_frac:.2f}), area {100*r.area:.1f}%, "
                f"SEP {r.get('pred_median', np.nan):.0f} vs {r.get('doc_median', np.nan):.0f} nm"
                for _, r in lt.iterrows()) + ".")
        if len(tt):
            o = oc.get("rf" if m == "RF" else "unet", {})
            lines.append(f"**{m}, TEST (opened once):** " + "; ".join(
                f"{r.image[4:]} Dice {r.dice:.2f} (frac {r.dice_frac:.2f}), area {100*r.area:.1f}%, "
                f"SEP {r.get('pred_median', np.nan):.0f} [{r.get('pred_lo', np.nan):.0f}-{r.get('pred_hi', np.nan):.0f}] "
                f"vs doctor {r.get('doc_median', np.nan):.0f} [{r.get('doc_lo', np.nan):.0f}-{r.get('doc_hi', np.nan):.0f}]"
                for _, r in tt.iterrows()) + ".")
            lines.append(f"Verdict {m}: PRIMARY {'PASS' if o.get('primary_pass') else 'FAIL'} "
                         f"({o.get('primary_images_agree')} of 3 images agree), SECONDARY "
                         f"{'PASS' if o.get('secondary_pass') else 'FAIL'} (mean Dice {o.get('dice_mean', np.nan):.2f}, "
                         f"Dice/ceiling {o.get('dice_frac_mean', np.nan):.2f}), SANITY "
                         f"{'PASS' if o.get('sanity_pass') else 'FAIL'} (max area {100*o.get('area_max', np.nan):.1f}%).")
    lines += ["", "Numbers: `results/detector_v5_results.csv`; verdicts: `results/detector_v5_outcome.json`; "
              "criteria (written before training): `results/detector_v5_criteria.json`."]
    _replace_block(ROOT / "1.11-membrane" / "REPORT.md", "v5-auto", "\n".join(lines))
    readme = """## 13. Detector v5: trained models

### figures_final/07_automatic.png
![](figures_final/07_automatic.png)
Panel A shows one unseen TEST image with the doctor's mask (green) and the model's prediction (orange); bar = 1 µm.
Panel B: x = distance between the two dark lines (nm), y = share of measurements; green = measured along the doctor's
mask, orange = along the prediction, dashed = medians. Panel C: Dice per method (blue bars) against the ceiling (grey)
and published kidney values (dotted). Read the verdict in REPORT.md section 13.

- `detector_v5_criteria.json`: pass criteria written before training. Written by `detector_v5_rf.py`.
- `detector_v5_frozen.json`: model settings frozen before TEST. Written by both v5 scripts.
- `detector_v5_results.csv`: one row per method x stage (loo_train / val / test) x image: Dice, ceiling, area,
  SEPARATION along prediction and doctor's mask with CIs, agree flag. Written by both v5 scripts.
- `detector_v5_separation.csv`: one row per profile measured along a predicted mask. Written by both v5 scripts.
- `detector_v5_outcome.json`: verdict per method against the criteria. Written by both v5 scripts.
- `v5_pred_*.npy`: predicted masks on TEST images (5.51 nm grid). `v5_unet_ckpt.pt`: U-Net checkpoint.
- `v5_overnight.log`: timestamped log of the overnight run."""
    _replace_block(RES / "README.md", "v5-auto", readme)
    T = R[R.stage == "test"]
    mtxt = ", ".join(f"{m} {T[T.method == m].dice.mean():.2f}" for m in ("RF", "U-Net") if (T.method == m).any())
    row = T[(T.image == FIG_IMAGE) & (T.method == method)]
    sp = f"{row.pred_median.iloc[0]:.0f} nm vs {row.doc_median.iloc[0]:.0f} nm" if len(row) else "not measured"
    legend = f"""## Figure 7

![](07_automatic.png)

**Figure 7. A model trained on five annotated images marks the lung membrane on unseen images; see REPORT for whether its thickness agrees with the doctor's.**
Two models were trained on TRAIN images 11, 17, 26, 28, 38 at 5.51 nm pixels: a random forest on a multi-scale filter bank plus air fraction at 1-3 µm (RF), and a small U-Net. They were then applied once to TEST images 39, 44, 46. **A)** {FIG_IMAGE}: green = doctor's mask outline, orange = {method} prediction outline; bar = 1 µm. **B)** SEPARATION (distance between the two dark lines, rule b, native pixels) measured along each mask on {FIG_IMAGE}: {sp} (medians, dashed). **C)** Mean Dice over the 3 TEST images ({mtxt}); grey line = ceiling (Dice of a band of the measured width along the doctor's own centre line); dotted = published kidney values, SwinUNETR on GPUs 0.693 and inter-expert 0.712 (different tissue and data). n = 3 TEST images, so no CI on Dice; SEPARATION CIs are bootstrap 95% in `detector_v5_results.csv`. Pass criteria were written before training (`detector_v5_criteria.json`)."""
    _replace_block(FIG / "FIGURES.md", "fig7", legend)
    log("REPORT.md, README.md, FIGURES.md updated")


if __name__ == "__main__":
    try:
        main_rf()
    except Exception:
        log("FATAL in RF main\n" + traceback.format_exc())
    guarded(finalize)
    log("RF script done")
