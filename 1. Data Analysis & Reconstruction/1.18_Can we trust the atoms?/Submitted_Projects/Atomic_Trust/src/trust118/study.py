"""Cached analysis tables, computed in parallel per image or per scene.

* `image_table`: one row per image x enhancer x detector: official metrics, agreement with raw,
  stability under perturbations, consensus between enhancers, regularity, crowding, SNR;
* `raw_desc_table`: raw-image descriptors used by the domain guard;
* `column_table`: one row per detection (selected enhancers): column features, truth, error;
* `attribution_table`: per-column error attribution (needs the level-0 variant of each scene);
* `pr_table`: threshold-free precision-recall of detector v2;
* `bias_variance`: re-noising study with the per-column Cramer-Rao bound.
"""

import numpy as np
import pandas as pd

from . import config, crlb, evaluate
from .confidence import column_features, raw_descriptors
from .data import manifest, read_image
from .enhance import normalize
from .lattice import nn_distances
from .pipeline import VARIANTS, load_det
from .store import Store

CONSENSUS_SOURCES = ("raw", "gauss", "median", "nlm", "bm3d", "unet_sbd")
COLUMN_METHODS = ("raw", "gauss", "bm3d", "unet_n2v", "unet_sbd")


def _pmap(fn, jobs, workers):
    if workers <= 1:
        return [fn(j) for j in jobs]
    with config.process_pool(workers) as ex:
        return list(ex.map(fn, jobs, chunksize=8))


def _cached(st, name, build):
    f = st.table(name)
    if f.exists():
        return pd.read_csv(f)
    df = build()
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_suffix(".tmp.csv")
    df.to_csv(tmp, index=False)
    tmp.replace(f)
    return df


# ---------- raw descriptors ----------
def _desc_job(job):
    ds_dir, row = job
    img, _ = read_image(ds_dir, row)
    return dict(image_id=row["image_id"], group_id=row["group_id"], **raw_descriptors(img))


def raw_desc_table(ds_name, ds_dir, subsplit, workers=8):
    rows = manifest(ds_dir, subsplit).to_dict("records")
    return _cached(Store(ds_name), f"raw_desc_{subsplit}",
                   lambda: pd.DataFrame(_pmap(_desc_job, [(str(ds_dir), r) for r in rows], workers)))


# ---------- per-image table ----------
def _image_job(job):
    ds_name, ds_dir, row, methods, det, labelled, a, s = job
    st = Store(ds_name)
    iid = row["image_id"]
    ref = read_image(ds_dir, row)[1] if labelled else None
    dets = {(m, v): load_det(st, det, m, v, iid) for m in methods for v in VARIANTS}
    raw_xy = dets[("raw", "main")]["xy"]
    out = []
    for m in methods:
        main = dets[(m, "main")]
        xy = main["xy"]
        rec = dict(image_id=iid, group_id=row["group_id"], subsplit=row["subsplit"],
                   level=row["level"], method=m, detector=det, n_det=len(xy))
        if labelled:
            rec.update(evaluate.metrics(xy, ref))
        partner = dets[("gauss", "main")]["xy"] if m == "raw" else raw_xy
        rec["agree_raw"] = evaluate.agreement_f1(xy, partner)
        for v in config.PERTURBATIONS:
            rec[f"stab_{v}"] = evaluate.agreement_f1(xy, dets[(m, v)]["xy"])
        others = [o for o in CONSENSUS_SOURCES if o in methods and o != m]
        rec["consensus"] = (float(np.mean([evaluate.agreement_f1(xy, dets[(o, "main")]["xy"])
                                           for o in others])) if others else np.nan)
        rec["log_count_ratio"] = float(np.log((len(xy) + 1) / (len(raw_xy) + 1)))
        nn = nn_distances(xy)
        rec["nn_cv"] = float(np.nanstd(nn) / np.nanmean(nn)) if len(xy) > 2 else 1.0
        rec["crowd"] = float(np.mean(nn < 0.6 * a)) if len(xy) > 2 else 0.0
        rec["score_median"] = float(np.median(main["score"])) if len(xy) else 0.0
        rec["snr"] = rec["score_median"] / max(s, 1e-6)
        rec["noise"] = s
        out.append(rec)
    return out


def image_table(ds_name, ds_dir, methods, det, subsplit, labelled=True, workers=8):
    def build():
        desc = raw_desc_table(ds_name, ds_dir, subsplit, workers).set_index("image_id")
        rows = manifest(ds_dir, subsplit).to_dict("records")
        jobs = [(ds_name, str(ds_dir), r, tuple(methods), det, labelled,
                 float(desc.loc[r["image_id"], "a_raw"]), float(desc.loc[r["image_id"], "noise"]))
                for r in rows]
        return pd.DataFrame([x for res in _pmap(_image_job, jobs, workers) for x in res])
    return _cached(Store(ds_name), f"images_{det}_{subsplit}", build)


# ---------- per-column table ----------
def _column_job(job):
    ds_name, ds_dir, row, methods, det, labelled, a, s = job
    st = Store(ds_name)
    iid = row["image_id"]
    img, ref = read_image(ds_dir, row)
    x = normalize(img)
    dets = {(m, v): load_det(st, det, m, v, iid)["xy"] for m in methods for v in VARIANTS}
    out = []
    for m in methods:
        d = load_det(st, det, m, "main", iid)
        others = ([dets[(o, "main")] for o in methods if o != m]
                  + [dets[(m, v)] for v in config.PERTURBATIONS])
        partner = dets[("gauss", "main")] if m == "raw" else dets[("raw", "main")]
        fe = column_features(d["xy"], d["score"], x, s, a, others, partner)
        if not len(fe):
            continue
        fe["image_id"], fe["group_id"], fe["subsplit"] = iid, row["group_id"], row["subsplit"]
        fe["level"], fe["method"] = row["level"], m
        fe["x"], fe["y"] = d["xy"][:, 0], d["xy"][:, 1]
        if labelled:
            _, p2r = evaluate.matched_index(d["xy"], ref)
            fe["is_true"] = (p2r >= 0).astype(int)
            err = np.full(len(p2r), np.nan)
            ok = p2r >= 0
            err[ok] = np.linalg.norm(d["xy"][ok] - ref[p2r[ok]], axis=1)
            fe["err"] = err
        out.append(fe)
    return pd.concat(out, ignore_index=True) if out else None


def column_table(ds_name, ds_dir, det, subsplit, methods=COLUMN_METHODS, labelled=True, workers=8):
    def build():
        desc = raw_desc_table(ds_name, ds_dir, subsplit, workers).set_index("image_id")
        rows = manifest(ds_dir, subsplit).to_dict("records")
        jobs = [(ds_name, str(ds_dir), r, tuple(methods), det, labelled,
                 float(desc.loc[r["image_id"], "a_raw"]), float(desc.loc[r["image_id"], "noise"]))
                for r in rows]
        parts = [p for p in _pmap(_column_job, jobs, workers) if p is not None]
        df = pd.concat(parts, ignore_index=True)
        float_cols = df.select_dtypes("float64").columns
        df[float_cols] = df[float_cols].astype("float32")
        return df
    return _cached(Store(ds_name), f"columns_{det}_{subsplit}", build)


# ---------- attribution ----------
def _attribution_job(job):
    ds_name, ds_dir, rows, methods, det = job
    st = Store(ds_name)
    sub = pd.DataFrame(rows)
    r0 = sub[sub.level == 0].iloc[0]
    det0 = load_det(st, det, "raw", "main", r0["image_id"])["xy"]
    out = []
    for _, r in sub.iterrows():
        ref = read_image(ds_dir, r)[1]
        raw = load_det(st, det, "raw", "main", r["image_id"])["xy"]
        for m in methods:
            if m == "raw":
                continue
            enh = load_det(st, det, m, "main", r["image_id"])["xy"]
            out.append(dict(image_id=r["image_id"], group_id=r["group_id"], subsplit=r["subsplit"],
                            level=r["level"], method=m, detector=det, n_ref=len(ref),
                            **evaluate.attribution(ref, det0, raw, enh)))
    return out


def attribution_table(ds_name, ds_dir, methods, det, subsplit="eval", workers=8):
    def build():
        df = manifest(ds_dir, subsplit)
        jobs = [(ds_name, str(ds_dir), sub.to_dict("records"), tuple(methods), det)
                for _, sub in df.groupby("group_id")]
        return pd.DataFrame([x for res in _pmap(_attribution_job, jobs, workers) for x in res])
    return _cached(Store(ds_name), f"attribution_{det}_{subsplit}", build)


# ---------- threshold-free precision-recall (detector v2) ----------
def pr_table(ds_name, ds_dir, methods, subsplit="eval", thresholds=None):
    """Sweep the v2 height threshold (prominence fixed at its tuned value) for every enhancer."""
    from . import tuning
    st = Store(ds_name)

    def build():
        df = manifest(ds_dir, subsplit)
        thr = np.linspace(0.10, 0.85, 16) if thresholds is None else thresholds
        pt = tuning.current()["v2"]["prom_threshold"]
        refs = {r.image_id: read_image(ds_dir, r)[1] for r in df.itertuples()}
        out = []
        for m in methods:
            items = []
            for iid in df.image_id:
                d = load_det(st, "v2", m, "main", iid, keep_only=False)
                ok = d["score"] >= pt
                items.append((d["xy"][ok], d["height"][ok], refs[iid]))
            pr = evaluate.pr_curve(items, thr)
            pr["method"] = m
            out.append(pr)
        return pd.concat(out, ignore_index=True)
    return _cached(st, f"pr_v2_{subsplit}", build)


# ---------- bias / variance by re-noising ----------
def _bias_job(job):
    import torch
    torch.set_num_threads(1)
    from . import detect, nets
    from .enhance import enhance
    from .pipeline import keep_mask
    ds_dir, rows, methods, levels, reps, seed = job
    nets_d = {m: nets.denoiser(m.split("_")[1], config.MODELS) for m in methods
              if m in config.LEARNED_ENHANCERS}
    sub = pd.DataFrame(rows).set_index("level")
    lvl0, ref = read_image(ds_dir, sub.loc[0.0])
    lo, hi = np.percentile(lvl0, [1, 99])
    x0 = (lvl0 - lo) / (hi - lo)
    fits = [crlb.fit_column(x0, cx, cy) for cx, cy in ref]
    rng = np.random.default_rng(seed)
    out, check = [], []
    nn = nn_distances(ref)

    def v2_xy(y):
        d = detect.v2(y)
        return d["xy"][keep_mask("v2", d)]

    for k in levels:
        imgk, _ = read_image(ds_dir, sub.loc[float(k)])
        xk = (imgk - lo) / (hi - lo)
        alpha, beta_ = crlb.noise_model(x0, xk)
        bound = np.array([crlb.crlb_rms(a, s, b, alpha, beta_) if a > 1e-3 else np.nan
                          for a, s, b, _, _ in fits])
        real = evaluate.metrics(v2_xy(xk), ref)["f1"]
        pos = {m: [] for m in methods}
        f_syn = []
        for _ in range(reps):
            xn = normalize(crlb.renoise(rng, x0, alpha, beta_))
            for m in methods:
                xy = v2_xy(enhance(m, xn, nets_d))
                r2p, _ = evaluate.matched_index(xy, ref)
                p = np.full((len(ref), 2), np.nan)
                p[r2p >= 0] = xy[r2p[r2p >= 0]]
                pos[m].append(p)
                if m == "raw":
                    f_syn.append(evaluate.metrics(xy, ref)["f1"])
        check.append(dict(group_id=rows[0]["group_id"], level=k, f1_real=real,
                          f1_renoised=float(np.mean(f_syn))))
        for m in methods:
            p = np.stack(pos[m])  # reps x columns x 2
            found = np.isfinite(p[..., 0])
            with np.errstate(invalid="ignore"):
                mean = np.nanmean(p, 0)
                var = np.nanmean(np.sum((p - mean[None]) ** 2, -1), 0)
            bias = mean - ref
            for i in np.where(found.sum(0) >= 3)[0]:
                b = float(np.hypot(*bias[i]))
                out.append(dict(group_id=rows[0]["group_id"], level=k, method=m, col=int(i),
                                detect_rate=float(found[:, i].mean()), bias=b, sd=float(np.sqrt(var[i])),
                                rmse=float(np.sqrt(b ** 2 + var[i])), crlb=bound[i], nn=nn[i],
                                amp=float(fits[i][0])))
    return out, check


def bias_variance(ds_name, ds_dir, methods, n_scenes=12, levels=(3, 6, 9), reps=20, workers=8):
    """Re-noise level 0 with the noise model estimated from level k, `reps` times, on evaluation
    scenes (measurement only, nothing is tuned): per-column bias, spread and Cramer-Rao bound.
    The fidelity check compares the real raw F1 with the re-noised raw F1 at each level."""
    st = Store(ds_name)
    f1, f2 = st.table("bias_variance"), st.table("bias_variance_check")
    if f1.exists() and f2.exists():
        return pd.read_csv(f1), pd.read_csv(f2)
    df = manifest(ds_dir, "eval")
    scenes = sorted(df.group_id.unique())
    pick = np.random.default_rng(config.SEED).choice(scenes, min(n_scenes, len(scenes)), replace=False)
    jobs = [(str(ds_dir), df[df.group_id == g].to_dict("records"), tuple(methods), tuple(levels),
             reps, config.SEED + i) for i, g in enumerate(sorted(pick))]
    res = _pmap(_bias_job, jobs, workers)
    bv = pd.DataFrame([x for r, _ in res for x in r])
    ck = pd.DataFrame([x for _, c in res for x in c])
    f1.parent.mkdir(parents=True, exist_ok=True)
    bv.to_csv(f1, index=False)
    ck.to_csv(f2, index=False)
    return bv, ck
