import sklearn.ensemble  # noqa: F401  (must precede torch: libomp clash)
"""P3d: consistent training target (V1 thin line, V2 distance-dependent negative weights, V3 distance
regression) against the v6 band target (V0). TRAIN images only; TEST 39/44/46 stay closed.

  python detector_p3d.py --stage targets                       # build + prune targets, write target_stats.csv
  python detector_p3d.py --stage run --variant V2 --w 0.3 --fold 38 --seed 1 [--smoke]
  python detector_p3d.py --stage collate                       # runs/*.csv -> p3d.csv
  python detector_p3d.py --stage analyse | fig

Criteria (written before anything ran): results/p3d_target/p3d_criteria.json.
Every score is on the 5.51 nm grid (metric_v2.py, tolerance 50 nm). Thresholds are fitted leave-one-out
(on the fold's 4 training images, applied to the held-out one), per checkpoint, identically for every variant.
"""
import argparse
import json
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from skimage.morphology import skeletonize
from skimage.transform import resize

import detector_v5_rf as C            # load_native, to5, clean, log helpers, TRAIN list
import detector_v5_unet as U          # UNet, infer, PATCH, BATCH, LR, DEV
import metric_v2 as M
from separation import noise_px
import torch
import torch.nn as nn
import torch.nn.functional as Fn

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["targets", "run", "collate", "analyse", "fig", "sens"])
ap.add_argument("--variant", choices=["V0", "V1", "V2", "V3"])
ap.add_argument("--w", type=float, default=None)
ap.add_argument("--fold", default="38", help="number of the held-out TRAIN image")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--smoke", action="store_true")
ARGS = ap.parse_args()
SMOKE = ARGS.smoke
RES = C.RES
P = RES / ("p3d_smoke" if SMOKE else "p3d_target")
FIGDIR = RES / "figures_final"
for d in (P, P / "runs", P / "models", P / "maps", P / "targets"):
    d.mkdir(parents=True, exist_ok=True)
TRAIN = C.TRAIN                                  # TEM 11, 17, 26, 28, 38
ITERS = 5 if SMOKE else 3500
CKPTS = [3, 4, 5] if SMOKE else [2500, 3000, 3500]
PRUNE_NM = 150            # spur length limit (see criteria)
HALF_NM = 20              # V1 half-width
NEAR_NM = 200             # V2 boundary: negatives farther than this from any annotated pixel get weight w
DCLIP_NM = 150
DSTORE_NM = 220           # stored distance clip (>= 150/0.7) so scale augmentation can rescale before the 150 clip
PROB_GRID = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99]
DIST_GRID = [10, 15, 20, 25, 30, 40, 50, 60, 75]
WRITTEN = []


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[P3D]", "[smoke]" if SMOKE else "", *a, flush=True)


def idn(n):
    return n.replace(" ", "_")


def group_of(px):
    return "3.38" if px < 4.5 else "5.51"


# ---------------------------------------------------------------- data
_NAT, _GRID = {}, {}


def native(name):
    if name not in _NAT:
        _NAT[name] = C.load_native(name)
    return _NAT[name]


def grid(name):
    """(image, expert mask, px_nm) on the 5.51 nm detection grid."""
    if name not in _GRID:
        img, mask, px = native(name)
        i5, m5, p5 = C.to5(img, mask, px)
        _GRID[name] = (np.asarray(i5, np.float32), np.asarray(m5).astype(bool), float(p5))
    return _GRID[name]


def prep_z(img):
    return ((img - np.median(img)) / noise_px(img)).astype(np.float32)


# ---------------------------------------------------------------- target construction
K8 = np.ones((3, 3), np.uint8)


def prune_spurs(sk, px_nm, min_nm, max_pass=10):
    """Remove skeleton segments that have a free end, touch a junction and are shorter than min_nm
    (length = pixel count x px_nm). Re-skeletonise after every pass. Returns (skeleton, n_spurs_removed)."""
    sk = sk.copy(); n_removed = 0
    for _ in range(max_pass):
        nb = ndi.convolve(sk.astype(np.uint8), K8, mode="constant") - 1
        junc = sk & (nb >= 3); endp = sk & (nb == 1)
        jd = ndi.binary_dilation(junc, structure=K8)
        seg = sk & ~jd
        lab, nl = ndi.label(seg, structure=K8)
        if nl == 0:
            break
        idx = np.arange(1, nl + 1)
        length = ndi.sum(seg, lab, idx) * px_nm
        has_end = ndi.maximum(endp, lab, idx) > 0
        touches = ndi.maximum(ndi.binary_dilation(jd, structure=K8) & seg, lab, idx) > 0
        spur = has_end & touches & (length < min_nm)
        if not spur.any():
            break
        sk[np.isin(lab, idx[spur])] = False
        n_removed += int(spur.sum())
        sk = skeletonize(sk)
    return sk, n_removed


def band_width_nm(pred, p5):
    """predicted area / pixel count of its skeleton x grid pixel size (nm)."""
    sk = M.skel(pred, p5); n = int(sk.sum())
    return float(pred.sum() / n * p5) if n else float("nan")


def targets(name):
    f = P / "targets" / f"{idn(name)}.npz"
    if f.exists():
        z = np.load(f)
        return {k: z[k] for k in z.files}
    img, mask, px = native(name)
    _, m5, p5 = grid(name)
    sk = skeletonize(mask)
    skp, nsp = prune_spurs(sk, px, PRUNE_NM)
    e = ndi.distance_transform_edt(~skp)
    band = e * px <= HALF_NM
    dist = np.minimum(e * px, DSTORE_NM).astype(np.float32)
    sh = m5.shape
    if band.shape != sh:
        band5 = resize(band.astype(np.float32), sh, order=1, anti_aliasing=True) > 0.5
        dist5 = resize(dist, sh, order=1, anti_aliasing=True).astype(np.float32)
        skp5 = resize(skp.astype(np.float32), sh, order=1, anti_aliasing=True) > 0.2
        sk5 = resize(sk.astype(np.float32), sh, order=1, anti_aliasing=True) > 0.2
    else:
        band5, dist5, skp5, sk5 = band, dist, skp, sk
    de = (ndi.distance_transform_edt(~m5) * p5).astype(np.float32)           # nm to the nearest annotated pixel
    stats = dict(image=name, px_nm_native=px, skel_len_before_nm=float(sk.sum() * px), skel_len_after_nm=float(skp.sum() * px),
                 spurs_removed=nsp, expert_width_nm_grid=band_width_nm(C.clean(m5, p5), p5),
                 v1_width_nm_grid=band_width_nm(C.clean(band5, p5), p5), expert_share=float(m5.mean()),
                 v1_share=float(band5.mean()), far_share_gt200nm=float((de > NEAR_NM).mean()))
    stats["removed_frac"] = 1 - stats["skel_len_after_nm"] / stats["skel_len_before_nm"]
    np.savez_compressed(f, band5=band5, dist5=dist5, skp5=skp5, sk5=sk5, de=de, stats=json.dumps(stats))
    z = np.load(f)
    return {k: z[k] for k in z.files}


def stage_targets():
    rows = []
    for n in TRAIN:
        T = targets(n)
        rows.append(json.loads(str(T["stats"])))
        r = rows[-1]
        log(f"{n}: skeleton {r['skel_len_before_nm']:.0f} -> {r['skel_len_after_nm']:.0f} nm "
            f"(-{100 * r['removed_frac']:.1f}%, {r['spurs_removed']} spurs); expert width {r['expert_width_nm_grid']:.0f} nm, "
            f"V1 width {r['v1_width_nm_grid']:.0f} nm; share expert {100 * r['expert_share']:.2f}% V1 {100 * r['v1_share']:.2f}%; "
            f"pixels > 200 nm from annotation {100 * r['far_share_gt200nm']:.0f}%")
    fn = P / "target_stats.csv"; pd.DataFrame(rows).to_csv(fn, index=False); WRITTEN.append(str(fn))


# ---------------------------------------------------------------- training
def make_data(fit, variant, w):
    data = []
    for n in fit:
        i5, m5, p5 = grid(n); T = targets(n)
        y = {"V0": m5.astype(np.float32), "V1": T["band5"].astype(np.float32), "V2": T["band5"].astype(np.float32),
             "V3": T["dist5"]}[variant]
        wt = np.where(T["de"] > NEAR_NM, np.float32(w), np.float32(1.0)) if variant == "V2" else None
        data.append(dict(z=prep_z(i5), y=y, wt=wt, pos=np.argwhere(m5)))      # positions: EXPERT annotation for every variant
    return data


def make_batch(data, rng, variant):
    Pp = U.PATCH
    X, Y, W = [], [], []
    for _ in range(U.BATCH):
        d = data[rng.integers(len(data))]
        z = d["z"]; H, Wd = z.shape
        f = rng.uniform(0.7, 1.3)                                    # scale augmentation (as v6)
        s = int(min(round(Pp / f), H, Wd))
        if rng.random() < 0.5:
            r, c = d["pos"][rng.integers(len(d["pos"]))]
            r0 = int(np.clip(r - s // 2, 0, H - s)); c0 = int(np.clip(c - s // 2, 0, Wd - s))
        else:
            r0, c0 = rng.integers(0, H - s + 1), rng.integers(0, Wd - s + 1)
        sl = (slice(r0, r0 + s), slice(c0, c0 + s))
        x = d["z"][sl]; y = d["y"][sl].astype(np.float32)
        wt = d["wt"][sl] if d["wt"] is not None else np.ones((s, s), np.float32)
        if s != Pp:
            x = resize(x, (Pp, Pp), order=1, anti_aliasing=s > Pp, preserve_range=True).astype(np.float32)
            if variant == "V3":
                y = resize(y, (Pp, Pp), order=1, anti_aliasing=s > Pp, preserve_range=True).astype(np.float32)
            else:
                y = (resize(y, (Pp, Pp), order=1, anti_aliasing=False) > 0.5).astype(np.float32)
            wt = resize(wt, (Pp, Pp), order=1, anti_aliasing=False).astype(np.float32)
        if variant == "V3":                                          # distance label follows the patch scale (pixel units)
            y = np.minimum(y * (Pp / s), DCLIP_NM) / DCLIP_NM
        k = rng.integers(4); x, y, wt = np.rot90(x, k), np.rot90(y, k), np.rot90(wt, k)
        if rng.random() < 0.5:
            x, y, wt = x[:, ::-1], y[:, ::-1], wt[:, ::-1]
        x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.2, 0.2) + rng.normal(0, rng.uniform(0, 0.3), x.shape)
        X.append(x.copy()); Y.append(y.copy()); W.append(wt.copy())
    t = lambda a: torch.from_numpy(np.stack(a)[:, None].astype(np.float32)).to(U.DEV)
    return t(X), t(Y), t(W)


def loss_fn(lo, y, wt, variant, pw, has_wt):
    p = torch.sigmoid(lo)
    if variant == "V3":
        near = (y * DCLIP_NM < 80).float()
        return ((1 + (pw - 1) * near) * (p - y).abs()).mean()
    bce = Fn.binary_cross_entropy_with_logits(lo, y, pos_weight=torch.tensor(pw, device=lo.device), reduction="none")
    den = (wt * p).sum() if has_wt else p.sum()
    return (bce * wt).mean() + 1 - (2 * (p * y).sum() + 1) / (den + y.sum() + 1)


def run_id(variant, w, fold, seed):
    ws = "" if w is None else f"_w{w:g}"
    return f"{variant}{ws}_f{fold}_s{seed}"


def train(variant, w, fit, seed, rid):
    data = make_data(fit, variant, w)
    has_wt = variant == "V2"
    fr = np.mean([(make_batch(data, np.random.default_rng(99), variant)[1] * DCLIP_NM < 80).float().mean().item()
                  if variant == "V3" else make_batch(data, np.random.default_rng(99), variant)[1].mean().item() for _ in range(25)])
    pw = float((1 - fr) / max(fr, 1e-6))
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    net = U.UNet().to(U.DEV)
    opt = torch.optim.Adam(net.parameters(), lr=U.LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=ITERS)
    ck = P / "models" / f"{rid}_resume.pt"
    it0 = 0
    if ck.exists():
        s = torch.load(ck, map_location=U.DEV, weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
        rng.bit_generator.state = s["rng"]; it0 = s["it"]; log(f"{rid}: resumed at iteration {it0}")
    log(f"{rid}: train on {[n[4:] for n in fit]}, {ITERS} iterations, share {fr:.4f} -> weight {pw:.1f}, seed {seed}")
    t = time.time()
    for it in range(it0 + 1, ITERS + 1):
        x, y, wt = make_batch(data, rng, variant)
        loss = loss_fn(net(x), y, wt, variant, pw, has_wt)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 100 == 0 or SMOKE:
            log(f"{rid}: iter {it} loss {loss.item():.4f} ({(time.time() - t) / max(it - it0, 1):.2f} s/iter)")
        if it in CKPTS:
            f = P / "models" / f"{rid}_it{it}.pt"; torch.save(net.state_dict(), f); WRITTEN.append(str(f))
        if it % 500 == 0 and it < ITERS:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it,
                            rng=rng.bit_generator.state), ck)
    if ck.exists():
        ck.unlink()
    return pw


# ---------------------------------------------------------------- threshold protocol and scoring
def to_mask(m, variant, t):
    return (m * DCLIP_NM <= t) if variant == "V3" else (m >= t)


_GT = {}


def gt_cache(name):
    """expert skeleton and EDT of its complement (cached): the scoring reference, as in metric_v2."""
    if name not in _GT:
        _, m5, p5 = grid(name)
        sg = M.skel(m5, p5)
        _GT[name] = (m5, sg, ndi.distance_transform_edt(~sg), p5)
    return _GT[name]


def score_mask(name, mask, full=False):
    """Same numbers as C.clean + metric_v2.centreline_f1 / cl_dice (checked in the smoke run), with one skeletonisation."""
    m5, sg, d_gt, p5 = gt_cache(name)
    r = 50 / p5
    if mask.any():
        skf = skeletonize(mask)
        lab, n = ndi.label(mask, structure=np.ones((3, 3)))
        keep = np.r_[False, ndi.sum(skf, lab, np.arange(1, n + 1)) * p5 >= C.MIN_COMP_NM][lab]
    else:
        skf, keep = mask, np.zeros_like(mask)
    pred, sp = keep, skf & keep
    if sp.sum() == 0:
        prec, rec, f1 = float("nan"), 0.0, 0.0
    else:
        prec = float((d_gt[sp] <= r).mean())
        rec = float((ndi.distance_transform_edt(~sp)[sg] <= r).mean())
        f1 = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0.0
    out = dict(f1=f1, precision=prec, recall=rec, pred=pred)
    if full:
        tp = float((sp & m5).sum() / sp.sum()) if sp.sum() else float("nan")
        ts = float((sg & pred).sum() / sg.sum()) if sg.sum() else float("nan")
        out["cldice"] = 2 * tp * ts / (tp + ts) if np.isfinite(tp) and np.isfinite(ts) and tp + ts > 0 else (0.0 if np.isfinite(tp) and np.isfinite(ts) else float("nan"))
        out["width"] = float(pred.sum() / sp.sum() * p5) if sp.sum() else float("nan")
        out["area_frac"] = float(pred.mean())
    return out


def f1_at(name, m, variant, t):
    return score_mask(name, to_mask(m, variant, t))["f1"]


def full_row(name, m, variant, t):
    o = score_mask(name, to_mask(m, variant, t), full=True)
    m5, _, _, p5 = gt_cache(name)
    return dict(image=name, px_nm_native=native(name)[2], f1_50=o["f1"], precision=o["precision"], recall=o["recall"],
                cldice=o["cldice"], band_width_nm=o["width"], expert_width_nm=band_width_nm(C.clean(m5, p5), p5),
                pred_area_frac=o["area_frac"])


def check_against_metric_v2(name, m, variant, t):
    """smoke-only: the fast scorer must equal C.clean + metric_v2 exactly."""
    m5, _, _, p5 = gt_cache(name)
    pred = C.clean(to_mask(m, variant, t), p5)
    f = M.centreline_f1(pred, m5, p5, 50); o = score_mask(name, to_mask(m, variant, t), full=True)
    ok = (np.array_equal(pred, o["pred"]) and abs(np.nan_to_num(f["recall"]) - np.nan_to_num(o["recall"])) < 1e-12
          and abs(np.nan_to_num(f["precision"]) - np.nan_to_num(o["precision"])) < 1e-12
          and abs(np.nan_to_num(M.cl_dice(pred, m5, p5)) - np.nan_to_num(o["cldice"])) < 1e-12)
    return ok


def stage_run():
    v = ARGS.variant; w = ARGS.w
    if v == "V1":
        w = 1.0                                                    # V1 is V2 at w = 1.0
    if v in ("V0", "V3"):
        w = None
    if v == "V2" and w is None:
        raise SystemExit("V2 needs --w")
    held = f"TEM {ARGS.fold}"
    assert held in TRAIN, "only TRAIN images may be held out (TEST stays closed)"
    fit = [n for n in TRAIN if n != held]
    rid = run_id(v, w, ARGS.fold, ARGS.seed)
    log("start", rid, "args", sys.argv[1:], "seed", ARGS.seed, "device", U.DEV, "output", P)
    for n in TRAIN:
        targets(n)
    pw = train(v, w, fit, ARGS.seed, rid)
    grid_t = DIST_GRID if v == "V3" else PROB_GRID
    rows = []
    for it in CKPTS:
        net = U.UNet().to(U.DEV); net.load_state_dict(torch.load(P / "models" / f"{rid}_it{it}.pt", map_location=U.DEV)); net.eval()
        maps = {n: U.infer(net, prep_z(grid(n)[0])) for n in TRAIN}
        np.save(P / "maps" / f"{rid}_it{it}_{idn(held)}.npy", maps[held].astype(np.float32))
        t0 = time.time()
        fits = [np.mean([f1_at(n, maps[n], v, t) for n in fit]) for t in grid_t]       # fitted on the 4 training images only
        thr = grid_t[int(np.argmax(fits))]
        if SMOKE:
            log('fast scorer == metric_v2:', all(check_against_metric_v2(held, maps[held], v, tt) for tt in (grid_t[0], grid_t[len(grid_t) // 2], grid_t[-1])))
        for n in TRAIN:
            r = full_row(n, maps[n], v, thr)
            r.update(variant=v, w=w, fold=held, checkpoint=it, seed=ARGS.seed, threshold=thr,
                     role="heldout" if n == held else "insample", fit_curve=json.dumps([round(float(x), 4) for x in fits]),
                     pos_weight=pw)
            rows.append(r)
        h = [r for r in rows if r["checkpoint"] == it and r["role"] == "heldout"][0]
        log(f"{rid} ckpt {it}: fitted threshold {thr} (fit F1 {max(fits):.3f}); held-out {held[4:]} F1@50 {h['f1_50']:.3f} "
            f"R {h['recall']:.3f} P {h['precision']:.3f} clDice {h['cldice']:.3f} width {h['band_width_nm']:.0f} nm "
            f"(expert {h['expert_width_nm']:.0f}); {time.time() - t0:.0f} s scoring")
    D = pd.DataFrame(rows)
    fn = P / "runs" / f"{rid}.csv"; D.to_csv(fn, index=False); WRITTEN.append(str(fn))
    log("end", rid, "files written:", WRITTEN)


def stage_collate():
    fs = sorted((P / "runs").glob("*.csv"))
    D = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    D = D.rename(columns={"threshold": "fitted_threshold", "f1_50": "F1_50", "cldice": "clDice", "band_width_nm": "predicted_band_width_nm"})
    cols = ["variant", "w", "fold", "checkpoint", "seed", "fitted_threshold", "F1_50", "clDice", "recall", "precision",
            "predicted_band_width_nm", "px_nm_native", "image", "role", "expert_width_nm", "pred_area_frac", "pos_weight"]
    fn = P / "p3d.csv"; D[cols].to_csv(fn, index=False)
    log(f"collated {len(fs)} runs, {len(D)} rows -> {fn}")


# ---------------------------------------------------------------- analysis (pre-registered rules applied mechanically)
ORDER = ["V1", "V2 w=0.3", "V2 w=0.1", "V2 w=0.03", "V3"]          # simplicity order for ties
BASELINE_PUBLISHED = 0.427                                          # v6 stage B, single checkpoint, 5 folds, pooled
REJECT_NM = 300


def cfg_name(v, w):
    return v if v in ("V0", "V1", "V3") else f"V2 w={w:g}"


def load_all():
    D = pd.read_csv(P / "p3d.csv")
    D["cfg"] = [cfg_name(v, w) for v, w in zip(D.variant, D.w)]
    D["group"] = D.px_nm_native.map(group_of)
    return D


def spread(vals):
    v = np.asarray(vals, float)
    return dict(mean=float(v.mean()), min=float(v.min()), max=float(v.max()), range=float(v.max() - v.min()), std=float(v.std(ddof=0)))


def stage1_table(D):
    S = D[(D.fold == "TEM 38") & (D.seed == 1)]
    rows = {}
    for c, g in S.groupby("cfg"):
        h = g[g.role == "heldout"].sort_values("checkpoint")
        if len(h) != 3:
            continue
        f = spread(h.F1_50)
        rows[c] = dict(f1=f, recall=spread(h.recall), precision=spread(h.precision.fillna(0)), clDice=spread(h.clDice.fillna(0)),
                       width_heldout=spread(h.predicted_band_width_nm.fillna(0)), thresholds=[float(x) for x in h.fitted_threshold],
                       f1_per_ckpt=[float(x) for x in h.F1_50], max_width_any_image_any_ckpt=float(g.predicted_band_width_nm.max()),
                       widths_by_image={i: float(x) for i, x in g.groupby("image").predicted_band_width_nm.max().items()},
                       rejected=bool(g.predicted_band_width_nm.max() > REJECT_NM))
    return rows


def pick_winner(T):
    cand = {c: T[c] for c in ORDER if c in T and not T[c]["rejected"]}
    if not cand:
        return None, None
    best = max(cand, key=lambda c: cand[c]["f1"]["mean"])
    tol = cand[best]["f1"]["range"]
    close = [c for c in ORDER if c in cand and cand[c]["f1"]["mean"] >= cand[best]["f1"]["mean"] - tol]
    return close[0], dict(best_by_mean=best, tie_tolerance=tol, tied_within_range=close)


def stage2_table(D, cfg, seed=1):
    S = D[(D.cfg == cfg) & (D.seed == seed) & (D.role == "heldout")]
    if S.fold.nunique() < 5:
        return None
    per_ck = {}
    for ck in (2500, 3000, 3500):
        per_ck[ck] = S[S.checkpoint == ck].set_index("image").F1_50
    imgs = sorted(S.image.unique())
    mean3 = S.groupby("image").F1_50.mean()
    pooled = [float(per_ck[k].mean()) for k in per_ck]
    ex38 = [float(per_ck[k].drop("TEM 38").mean()) for k in per_ck]
    out = dict(per_image_mean3={i: float(mean3[i]) for i in imgs}, pooled5=spread(pooled), pooled4_without_38=spread(ex38),
               recall5=float(S.groupby("image").recall.mean().mean()), precision5=float(S.assign(precision=S.precision.fillna(0)).groupby("image").precision.mean().mean()),
               width_by_image={i: float(x) for i, x in S.groupby("image").predicted_band_width_nm.mean().items()},
               thresholds={i: [float(x) for x in g.sort_values("checkpoint").fitted_threshold] for i, g in S.groupby("image")})
    for gname in ("5.51", "3.38"):
        ims = [i for i in imgs if S[S.image == i].group.iloc[0] == gname]
        out[f"group_{gname}"] = dict(images=ims, mean3=float(np.mean([mean3[i] for i in ims])),
                                     recall=float(np.mean([S[S.image == i].recall.mean() for i in ims])),
                                     precision=float(np.mean([S[S.image == i].precision.fillna(0).mean() for i in ims])))
    rej = D[(D.cfg == cfg) & (D.seed == seed)].predicted_band_width_nm.max()
    out["max_width_any_image_any_ckpt"] = float(rej); out["rejected"] = bool(rej > REJECT_NM)
    return out


def stage_analyse():
    D = load_all()
    T = stage1_table(D)
    out = {"stage1": T}
    log("STAGE 1 (held-out TEM 38, native 5.51 nm; mean of 3 checkpoints [range]):")
    for c, r in T.items():
        log(f"  {c:10s} F1 {r['f1']['mean']:.3f} [{r['f1']['min']:.3f}-{r['f1']['max']:.3f}] R {r['recall']['mean']:.3f} P {r['precision']['mean']:.3f} "
            f"clDice {r['clDice']['mean']:.3f} width {r['width_heldout']['mean']:.0f} nm thr {r['thresholds']} "
            f"maxwidth(any image/ckpt) {r['max_width_any_image_any_ckpt']:.0f} {'REJECTED' if r['rejected'] else ''}")
    win, info = pick_winner(T)
    out["winner"] = win; out["winner_info"] = info
    if "V0" in T and win:
        margin = T[win]["f1"]["mean"] - T["V0"]["f1"]["mean"]
        out["stage1_margin_over_V0"] = float(margin)
        out["V0_baseline_spread"] = T["V0"]["f1"]["range"]; out["winner_spread"] = T[win]["f1"]["range"]
        out["margin_exceeds_spread"] = bool(margin > max(T["V0"]["f1"]["range"], T[win]["f1"]["range"]))
        out["stage2_V0_rerun_needed"] = bool(margin < 0.10)
        log(f"WINNER {win} ({info}); margin over V0 {margin:+.3f}; spreads V0 {T['V0']['f1']['range']:.3f}, winner {T[win]['f1']['range']:.3f}; "
            f"V0 re-run on 5 folds needed: {margin < 0.10}")
    # predictions
    pr = {}
    if "V0" in T and "V1" in T:
        d = T["V1"]["f1"]["mean"] - T["V0"]["f1"]["mean"]
        pr["P1"] = dict(value=float(d), held=bool(0.10 <= d <= 0.25), text="V1 - V0 mean F1@50, stage 1")
        w_ok = {}
        for c in ("V2 w=0.3", "V2 w=0.1", "V2 w=0.03"):
            if c in T:
                w_ok[c] = dict(recall_change=float(T[c]["recall"]["mean"] - T["V1"]["recall"]["mean"]),
                               precision_change=float(T[c]["precision"]["mean"] - T["V1"]["precision"]["mean"]))
        pr["P2"] = dict(per_w=w_ok, held=bool(w_ok and all(v["recall_change"] > 0 and v["precision_change"] < 0 for v in w_ok.values())),
                        text="V2 raises recall and lowers precision relative to V1 at every w < 1")
        if "V2 w=0.03" in T:
            pr["P3"] = dict(value=T["V2 w=0.03"]["max_width_any_image_any_ckpt"], held=bool(T["V2 w=0.03"]["max_width_any_image_any_ckpt"] > 300),
                            widths_by_image=T["V2 w=0.03"]["widths_by_image"], text="w=0.03 predicted band width > 300 nm on at least one image (any ckpt)")
        if "V3" in T:
            d = T["V1"]["f1"]["mean"] - T["V3"]["f1"]["mean"]
            pr["P4"] = dict(value=float(d), held=bool(abs(d) <= 0.05), text="|V1 - V3| <= 0.05 mean F1@50, stage 1")
        gains = {c: T[c]["f1"]["mean"] - T["V0"]["f1"]["mean"] for c in ORDER if c in T}
        pr["P5"] = dict(gains=gains, held=bool(any(g > 0.05 for g in gains.values())),
                        held_among_non_rejected=bool(any(g > 0.05 for c, g in gains.items() if not T[c]["rejected"])),
                        text="at least one variant beats V0 by more than 0.05")
    out["predictions"] = pr
    for k, v in pr.items():
        log(f"  {k}: {'HELD' if v['held'] else 'FAILED'}  {json.dumps({a: b for a, b in v.items() if a not in ('text', 'held')}, default=float)[:300]}")
    # G4: V2 weight sweep
    sweep = {c: T[c] for c in ("V1", "V2 w=0.3", "V2 w=0.1", "V2 w=0.03") if c in T}
    out["G4_sweep"] = {c: dict(w=(1.0 if c == "V1" else float(c.split("=")[1])), f1=r["f1"]["mean"], recall=r["recall"]["mean"],
                               precision=r["precision"]["mean"], width=r["width_heldout"]["mean"]) for c, r in sweep.items()}
    # stage 2
    S2 = {}
    for c in D.cfg.unique():
        t = stage2_table(D, c)
        if t:
            S2[c] = t
    out["stage2"] = S2
    for c, t in S2.items():
        log(f"STAGE 2 {c}: 5-image F1 {t['pooled5']['mean']:.3f} [{t['pooled5']['min']:.3f}-{t['pooled5']['max']:.3f}] (gate pooling), "
            f"without 38: {t['pooled4_without_38']['mean']:.3f}; 5.51 group {t['group_5.51']['mean3']:.3f} (n={len(t['group_5.51']['images'])}), "
            f"3.38 group {t['group_3.38']['mean3']:.3f} (n={len(t['group_3.38']['images'])}); R {t['recall5']:.3f} P {t['precision5']:.3f}; "
            f"widths {t['width_by_image']}; rejected {t['rejected']}")
    # seed-2 repeat
    if win and "seed2" not in out:
        S = D[(D.cfg == win) & (D.fold == "TEM 38") & (D.seed == 2) & (D.role == "heldout")]
        if len(S) == 3:
            out["seed2_winner_f1"] = spread(S.F1_50); log(f"seed 2 repeat of {win} on 38: {out['seed2_winner_f1']} vs seed 1 {T[win]['f1']}")
    fn = P / "p3d_outcome.json"; json.dump(out, open(fn, "w"), indent=1, default=float); log("written", fn)
    return out


def stage_sens():
    """Sensitivity (not a pre-registered gate): threshold for held-out image k fitted on the OUT-OF-FOLD maps of the other
    4 images (each from its own fold model, same checkpoint) instead of the in-sample maps. Mild leak: those models saw k."""
    rows = []
    for cfg, (v, w) in {"V0": ("V0", None), "V1": ("V1", 1.0), "V2 w=0.3": ("V2", 0.3)}.items():
        for it in CKPTS:
            maps = {n: np.load(P / "maps" / f"{run_id(v, w, n[4:], 1)}_it{it}_{idn(n)}.npy") for n in TRAIN}
            F = {(n, t): f1_at(n, maps[n], v, t) for n in TRAIN for t in PROB_GRID}
            for k in TRAIN:
                fit = [float(np.mean([F[(n, t)] for n in TRAIN if n != k])) for t in PROB_GRID]
                thr = PROB_GRID[int(np.argmax(fit))]
                rows.append(dict(cfg=cfg, checkpoint=it, image=k, group=group_of(native(k)[2]), threshold_oof=thr, f1_50=F[(k, thr)],
                                 f1_50_oracle_best_thr_on_heldout=max(F[(k, t)] for t in PROB_GRID)))
        log("sens", cfg, "done")
    D = pd.DataFrame(rows); fn = P / "p3d_sensitivity_oof_threshold.csv"; D.to_csv(fn, index=False)
    out = {}
    for c, g in D.groupby("cfg"):
        per_ck = g.groupby("checkpoint").f1_50.mean()
        out[c] = dict(pooled5=spread(per_ck.values), per_group={gg: float(x.f1_50.mean()) for gg, x in g.groupby("group")},
                      thresholds={i: [float(t) for t in x.sort_values("checkpoint").threshold_oof] for i, x in g.groupby("image")})
        log(f"SENS {c}: 5-image F1 with OOF-fitted threshold {out[c]['pooled5']['mean']:.3f} [{out[c]['pooled5']['min']:.3f}-{out[c]['pooled5']['max']:.3f}]; "
            f"groups {out[c]['per_group']}")
    j = json.load(open(P / "p3d_outcome.json")); j["sensitivity_oof_threshold"] = out
    json.dump(j, open(P / "p3d_outcome.json", "w"), indent=1, default=float)


# ---------------------------------------------------------------- figure 15
def stage_fig():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.measure import find_contours
    BLUE, ORANGE, GREEN, GREY = "#257de0", "#f47230", "#00b894", "#7f8c8d"
    out = json.load(open(P / "p3d_outcome.json")); T = out["stage1"]
    S2 = out.get("stage2", {})
    fig = plt.figure(figsize=(20, 11.5))
    gs = fig.add_gridspec(2, 14, hspace=0.35, wspace=2.6)
    # -- targets on one TRAIN image (crop with most expert-mask pixels, chosen without looking at any prediction)
    name = "TEM 38"; i5, m5, p5 = grid(name); Tg = targets(name)
    Wn = 300; best = (-1, 0, 0)
    for r0 in range(0, m5.shape[0] - Wn + 1, 30):
        for c0 in range(0, m5.shape[1] - Wn + 1, 30):
            n = m5[r0:r0 + Wn, c0:c0 + Wn].sum()
            if n > best[0]:
                best = (n, r0, c0)
    sl = (slice(best[1], best[1] + Wn), slice(best[2], best[2] + Wn))
    vmin, vmax = np.percentile(i5, 1), np.percentile(i5, 99)
    titles = ["V0  expert band (v6 target)", "V1 / V2  pruned centreline, 40 nm wide", "V3  distance to centreline (clipped 150 nm)"]
    for k in range(3):
        a = fig.add_subplot(gs[0, 5 * k:5 * k + 4]); a.imshow(i5[sl], cmap="gray", vmin=vmin, vmax=vmax, interpolation="none"); a.set_axis_off()
        a.set_title(f"{'ABC'[k]}  {titles[k]}  ({name}, train)", loc="left", fontsize=9)
        if k == 0:
            for c in find_contours(m5[sl].astype(float), .5): a.plot(c[:, 1], c[:, 0], color=GREEN, lw=1.2)
        if k == 1:
            far = Tg["de"][sl] > NEAR_NM
            a.imshow(np.ma.masked_where(~far, far), cmap="Blues", alpha=0.25, interpolation="none")
            for c in find_contours(Tg["band5"][sl].astype(float), .5): a.plot(c[:, 1], c[:, 0], color=ORANGE, lw=1.2)
            a.plot([], [], color=ORANGE, label="V1 target band"); a.add_patch(plt.Rectangle((0, 0), 0, 0, color="#9ecae1", alpha=0.5, label="V2: negatives > 200 nm from annotation get weight w"))
            a.legend(fontsize=7, loc="lower left")
        if k == 2:
            im = a.imshow(np.minimum(Tg["dist5"][sl], DCLIP_NM), cmap="viridis_r", alpha=0.65, interpolation="none")
            plt.colorbar(im, ax=a, fraction=0.04, pad=0.01).set_label("nm", fontsize=8)
        if k == 0:
            L = 1000 / p5; a.plot([15, 15 + L], [Wn - 15, Wn - 15], color="white", lw=4); a.text(15 + L / 2, Wn - 27, "1 µm", color="white", ha="center", fontsize=8)
    # -- stage 1 bars with checkpoint spreads
    a = fig.add_subplot(gs[1, 0:4])
    names = [c for c in ["V0", "V1", "V2 w=0.3", "V2 w=0.1", "V2 w=0.03", "V3"] if c in T]
    for i, c in enumerate(names):
        r = T[c]; col = GREY if c == "V0" else BLUE
        a.bar(i, r["f1"]["mean"], 0.6, color=col, alpha=0.5 if r["rejected"] else 1.0, hatch="//" if r["rejected"] else None)
        a.vlines(i, r["f1"]["min"], r["f1"]["max"], color="#191919", lw=2)
        a.scatter([i] * 3, r["f1_per_ckpt"], color="#191919", s=14, zorder=3)
        a.text(i, r["f1"]["max"] + 0.02, f"{r['f1']['mean']:.2f}", ha="center", fontsize=8)
    a.axhline(T["V0"]["f1"]["mean"], color=GREY, ls=":", lw=1)
    a.set_xticks(range(len(names))); a.set_xticklabels([n.replace(" w=", "\nw=") for n in names], fontsize=8)
    a.set_ylim(0, 1.0); a.set_ylabel("centreline F1 within 50 nm, held-out TEM 38\n(bar = mean of 3 checkpoints, line/dots = checkpoint spread)", fontsize=8)
    a.set_title("D  Stage 1, one held-out image (native 5.51 nm); hatched = rejected (band > 300 nm)", loc="left", fontsize=9)
    # -- V2 weight sweep
    a = fig.add_subplot(gs[1, 5:9])
    sw = out["G4_sweep"]; ws = [sw[c]["w"] for c in sw]
    for key, col, lab in (("f1", BLUE, "F1 within 50 nm"), ("recall", GREEN, "recall"), ("precision", ORANGE, "precision")):
        a.plot(ws, [sw[c][key] for c in sw], "o-", color=col, label=lab)
    a.set_xscale("log"); a.invert_xaxis(); a.set_ylim(0, 1.0); a.set_xlabel("weight w on negatives > 200 nm from any annotation (w = 1: V1)")
    a.set_ylabel("held-out TEM 38 (mean of 3 checkpoints)", fontsize=8); a.legend(fontsize=8, loc="lower left")
    a2 = a.twinx(); a2.plot(ws, [sw[c]["width"] for c in sw], "s--", color="#191919", label="predicted band width (nm)")
    a2.set_ylim(0, 330); a2.axhline(REJECT_NM, color="#c0392b", ls=":", lw=1); a2.text(max(ws), REJECT_NM - 22, "300 nm: run rejected", color="#c0392b", fontsize=8)
    a2.set_ylabel("predicted band width, nm", fontsize=8); a2.legend(fontsize=8, loc="center right")
    a.set_title("E  V2 weight sweep", loc="left", fontsize=9)
    # -- stage 2
    a = fig.add_subplot(gs[1, 10:14])
    if S2:
        cfgs = list(S2); xs = {}
        groups = [("5.51", ["TEM 11", "TEM 28", "TEM 38"]), ("3.38", ["TEM 17", "TEM 26"])]
        i = 0; xt, xl, gl = [], [], []
        cols = {"V0": GREY, "V1": BLUE, "V2 w=0.3": ORANGE}
        for g, ims in groups:
            st = i
            for im in ims:
                for j, c in enumerate(cfgs):
                    a.bar(i + (j - (len(cfgs) - 1) / 2) * 0.28, S2[c]["per_image_mean3"][im], 0.26, color=cols.get(c, BLUE), label=c if i == 0 else None)
                xt.append(i); xl.append(im[4:]); i += 1
            gl.append(((st + i - 1) / 2, f"native {g} nm")); i += 1
        a.set_xticks(xt); a.set_xticklabels(xl, fontsize=8)
        for gx, lab in gl:
            a.text(gx, -0.17, lab, ha="center", fontsize=8, fontweight="bold", transform=a.get_xaxis_transform())
        a.set_ylim(0, 1.0); a.legend(fontsize=8, loc="upper right"); a.set_ylabel("F1 within 50 nm (mean of 3 checkpoints)", fontsize=8)
        a.set_title("F  Stage 2, all 5 out-of-fold images", loc="left", fontsize=9)
    else:
        a.text(0.5, 0.5, "stage 2 not run", ha="center", va="center", transform=a.transAxes); a.set_axis_off()
    fig.suptitle("P3d: which training target? (all scores out-of-fold on TRAIN images, 5.51 nm grid, tolerance 50 nm; TEST closed)", x=0.01, ha="left")
    fn = (FIGDIR if not SMOKE else P) / "15_target.png"
    fig.savefig(fn, dpi=110, bbox_inches="tight"); plt.close(fig); log("figure written:", fn)


STAGES = dict(targets=stage_targets, run=stage_run, collate=stage_collate, analyse=stage_analyse, fig=stage_fig, sens=stage_sens)

if __name__ == "__main__" and ARGS.stage in STAGES:
    log("start; args", sys.argv[1:]) if ARGS.stage != "run" else None
    try:
        STAGES[ARGS.stage]()
    except SystemExit:
        raise
    except Exception:
        log("FATAL\n" + traceback.format_exc()); sys.exit(1)
