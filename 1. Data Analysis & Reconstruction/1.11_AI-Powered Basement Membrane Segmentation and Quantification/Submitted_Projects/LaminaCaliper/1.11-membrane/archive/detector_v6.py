"""Detector v6 (P3): detection-grid study (T0), leave-one-image-out U-Net ensemble (A, B),
frozen DINOv2 features (C), small head (D), threshold rules + gates (E), TEST once (F).

  python detector_v6.py --stage init|T0|A|B|C|D|E|F|fig  [--smoke]

--smoke: 5 iterations per training, writes only to results/v6_smoke/, never opens TEST
(stage F then runs its code path on TRAIN image 38 instead).
Criteria: results/p3_v6/v6_criteria.json (written before stage T0).

Scoring convention for the whole stage: every F1 / Dice / clDice / area_ratio is computed on the
5.51 nm grid (metric_v2.py, tolerance 50 nm), whatever grid the detector ran on; a probability map
from another grid is resampled to 5.51 nm before it is thresholded and scored.
"""
import os
import sys
from pathlib import Path

# ---------------------------------------------------------------- DINOv2 worker (separate process)
# Building DINOv2 in a process that already imported sklearn segfaults (two OpenMP runtimes), so the
# features are made by a child process of this same script that never imports sklearn.
if "--dino-worker" in sys.argv:
    os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
    import torch                 # torch BEFORE numpy: the other order segfaults in the OpenMP runtime
    import numpy as np
    i = sys.argv.index("--dino-worker")
    inp, outp, wpath = sys.argv[i + 1:i + 4]
    sys.path.insert(0, str(Path.home() / ".cache/torch/hub/facebookresearch_dinov2_main"))
    from dinov2.models import vision_transformer as vits
    net = vits.vit_small(patch_size=14, img_size=518, init_values=1.0, block_chunks=0)
    net.load_state_dict(torch.load(wpath, map_location="cpu", weights_only=True), strict=True)
    dev = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    net = net.eval().to(dev)
    img = np.load(inp).astype(np.float32)
    lo, hi = np.percentile(img, (1, 99))
    x = np.clip((img - lo) / max(hi - lo, 1e-6), 0, 1)
    T, S, P = 518, 252, 14                       # tile, stride (18 tokens), patch
    H, W = x.shape
    nH, nW = max(1, int(np.ceil((H - T) / S)) + 1), max(1, int(np.ceil((W - T) / S)) + 1)
    padH, padW = T + S * (nH - 1), T + S * (nW - 1)
    xp = np.pad(x, ((0, padH - H), (0, padW - W)), mode="reflect")
    acc = np.zeros((padH // P, padW // P, 384), np.float32); wsum = np.zeros((padH // P, padW // P), np.float32)
    w1 = np.sin(np.pi * (np.arange(T // P) + 0.5) / (T // P)) ** 2 + 1e-3
    w2 = np.outer(w1, w1).astype(np.float32)
    mean, std = np.array([0.485, 0.456, 0.406], np.float32), np.array([0.229, 0.224, 0.225], np.float32)
    for r in range(nH):
        for c in range(nW):
            t = xp[r * S:r * S + T, c * S:c * S + T]
            inp_t = ((t[None] - mean[:, None, None]) / std[:, None, None]).astype(np.float32)
            with torch.no_grad():
                o = net.forward_features(torch.from_numpy(inp_t[None]).to(dev))["x_norm_patchtokens"][0]
            o = o.float().cpu().numpy().reshape(T // P, T // P, 384)
            a, b = r * S // P, c * S // P
            acc[a:a + T // P, b:b + T // P] += o * w2[..., None]; wsum[a:a + T // P, b:b + T // P] += w2
    tok = acc / wsum[..., None]
    np.save(outp, tok[:int(np.ceil(H / P)), :int(np.ceil(W / P))].astype(np.float16))
    sys.exit(0)

import sklearn.ensemble  # noqa: E402  (must precede torch: libomp clash)
import argparse
import json
import subprocess
import time
import traceback

import numpy as np
import pandas as pd
from skimage.transform import resize

import detector_v5_rf as C            # load_native, to5, clean, dice, log, paths, TRAIN/TEST, primary
import detector_v5_unet as U          # UNet, infer, PATCH, BATCH, LR, DEV
import metric_v2 as M
from separation import noise_px
import torch
import torch.nn as nn

ap = argparse.ArgumentParser()
ap.add_argument("--stage", required=True, choices=["init", "T0", "A", "B", "C", "D", "E", "F", "fig"])
ap.add_argument("--smoke", action="store_true")
ARGS = ap.parse_args()
SMOKE = ARGS.smoke
RES = C.RES
REAL = RES / "p3_v6"
P3 = RES / "v6_smoke" if SMOKE else REAL
FIGDIR = RES / "figures_final"
P3.mkdir(exist_ok=True); REAL.mkdir(exist_ok=True)
SEED = 1                                   # same as the v5 U-Net
T_START = time.time()
CAP_A_S = 3 * 3600
ITERS_T0 = 5 if SMOKE else 1500
ITERS_A = 5 if SMOKE else 3000
TRAIN, TEST = C.TRAIN, C.TEST
TOL = 50
FIXED_THR = 0.9
WEIGHTS = REAL / "weights" / "dinov2_vits14_pretrain.pth"
WRITTEN = []
VARIANTS = {"baseline": "oof_plain", "v6a": "oof_tta", "v6b_logreg": "head_logreg", "v6b_mlp": "head_mlp"}


def log(*a):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), "[V6]", "[smoke]" if SMOKE else "", *a, flush=True)


def idn(name):
    return name.replace(" ", "_")


def wrote(p):
    if str(p) not in WRITTEN:
        WRITTEN.append(str(p))


# ---------------------------------------------------------------- data on a chosen detection grid
_NAT, _GD = {}, {}
PX338 = C.load_native("TEM 17")[2]         # native pixel of the 3.38 nm images


def native(name):
    if name not in _NAT:
        _NAT[name] = C.load_native(name)
    return _NAT[name]


def grid_data(name, grid):
    """(image float32, mask bool, px_nm) on the detection grid (5.51 -> C.to5, 3.38 -> native or resampled)."""
    k = (name, grid)
    if k not in _GD:
        img, mask, px = native(name)
        if grid == 5.51:
            i, m, p = C.to5(img, mask, px)
        elif abs(px - PX338) < 0.01:
            i, m, p = img, mask, px
        else:                              # 5.51 nm image brought to the 3.38 nm grid (interpolation, no new information)
            shp = (int(round(img.shape[0] * px / PX338)), int(round(img.shape[1] * px / PX338)))
            i = resize(img, shp, order=1, anti_aliasing=False, preserve_range=True)
            m = resize(mask.astype(np.float32), shp, order=1, anti_aliasing=False) > 0.5
            p = px * img.shape[0] / shp[0]
        _GD[k] = (np.asarray(i, np.float32), np.asarray(m).astype(bool), float(p))
    return _GD[k]


def prep_z(img):
    return ((img - np.median(img)) / noise_px(img)).astype(np.float32)


# ---------------------------------------------------------------- criteria (pre-registration)
def crit_path():
    return P3 / "v6_criteria.json"


def coverage_c():
    per = {n: float(grid_data(n, 5.51)[1].mean()) for n in TRAIN}
    return float(np.median(list(per.values()))), per


def write_criteria():
    fn = crit_path()
    if fn.exists():
        log("criteria already on disk, not changed:", fn); return
    c, per = coverage_c()
    d = {
        "written_before_training": True,
        "written_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "scoring": "every F1/Dice/clDice/area_ratio on the 5.51 nm grid, tolerance 50 nm (metric_v2.py); SEPARATION at native pixel size; 3.38 and 5.51 nm groups never pooled in a plot or a reported group number",
        "coverage_rule": {"c": c, "c_definition": "median over the 5 TRAIN images of doctor's mask area / image area, 5.51 nm grid, computed once, never changes",
                          "c_per_image": per, "threshold_on_image": "the (1 - c) quantile of that image's probability map (5.51 nm grid)",
                          "assumption": "each image holds a similar amount of membrane; an image with truly more or less is forced to the wrong area"},
        "fixed_rule": {"threshold": FIXED_THR},
        "T0_grid_study": {"folds": "H38 (native 5.51 nm) and H17 (native 3.38 nm), 1500 iterations each, detection grid 5.51 and 3.38 nm, TRAIN images only",
                          "decision_metric": "mean centreline F1@50 per grid over the 2 held-out images and the 2 threshold rules (fixed 0.9, coverage); plain single-pass inference",
                          "rule": "3.38 nm wins only if its mean exceeds the 5.51 nm mean by >= 0.03; otherwise 5.51 nm (2.6x cheaper)",
                          "training_recipe": "same as stage A (incl. scale augmentation 0.7-1.3)",
                          "winner_grid_nm": None, "filled_at": None, "numbers": None},
        "stageA": "5 leave-one-image-out U-Nets, v5 architecture/settings/seed 1, 3000 iterations, scale augmentation 0.7-1.3 (new vs v5), final iteration kept (no checkpoint selection on the held-out image); cap 3 h wall clock, unfinished folds are dropped",
        "variants": {"baseline": "out-of-fold map, single pass (no TTA), fixed threshold 0.9 (v5-style)",
                     "v6a": "out-of-fold map with 8-fold TTA (4 rotations x 2 flips)",
                     "v6b": "v6a probability + frozen DINOv2 ViT-S/14 features -> head (logistic regression or MLP 2x64), leave-one-image-out over TRAIN; balanced sampling, output prior-corrected to natural prevalence c"},
        "gates_TRAIN_leave_one_out_only": {
            "T1": "v6b mean F1@50 over the TRAIN images (at the locked rule) >= baseline (fixed 0.9) + 0.05; else DINOv2 added nothing and TEST is not opened with v6b",
            "T2": "the rule (fixed vs coverage) with the higher mean F1@50 averaged over v6a and v6b wins and is locked in",
            "T3": "v6a (locked rule) >= baseline + 0.05 -> v6a is a result on its own; if T1 fails and T3 passes, v6a goes to TEST",
            "both_fail": "TEST is not opened; P5 atlas uses v5",
            "head_choice": "logistic vs MLP: higher mean F1@50 over TRAIN images, averaged over both rules",
            "added_parsimony_condition": "v6b goes to TEST only if T1 passes AND v6b mean F1@50 >= v6a mean F1@50 + 0.02 (otherwise the gain is not DINOv2's and v6a, if T3 passes, goes instead). This is stricter than the task text and cannot send a weaker model to TEST.",
            "note": "gate means pool the 3.38 and 5.51 nm TRAIN images because the task fixes them that way; they are used for the decision only, group means are reported next to them"},
        "TEST_endpoints_unchanged": {"PRIMARY": "median SEPARATION along the predicted mask within 15 nm of the doctor's AND bootstrap CIs overlap, on >= 2 of 3 images",
                                     "SECONDARY_v2": "mean F1@50 over the 3 TEST images >= 0.50 AND area_ratio <= 3 on every TEST image",
                                     "SANITY": "predicted band area <= 10% of the image on every TEST image"},
        "TEST_rule": "TEST images 39, 44, 46 choose nothing: no grid, no threshold, no head, no model, no feature is selected with them. TEST opened once, one configuration.",
        "chosen_configuration": {"variant": None, "head": None, "rule": None, "filled_at": None, "train_numbers": None},
    }
    json.dump(d, open(fn, "w"), indent=1)
    wrote(fn); log("criteria written:", fn, f"coverage c = {c:.4f}")


def crit():
    return json.load(open(crit_path()))


def fill(key, sub, val):
    d = crit()
    d[key][sub] = val
    d[key]["filled_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
    json.dump(d, open(crit_path(), "w"), indent=1, default=float)


def get_grid():
    g = crit()["T0_grid_study"]["winner_grid_nm"]
    if g is None:
        raise SystemExit("T0 has not filled the detection grid yet: run --stage T0 first")
    return float(g)


# ---------------------------------------------------------------- training (v5 recipe + scale augmentation)
def make_batch(data, rng):
    P = U.PATCH
    X, Y = [], []
    for _ in range(U.BATCH):
        z, m, pos = data[rng.integers(len(data))]
        H, W = z.shape
        f = rng.uniform(0.7, 1.3)          # scale augmentation: new relative to v5
        s = int(min(round(P / f), H, W))
        if rng.random() < 0.5:
            r, c = pos[rng.integers(len(pos))]
            r0 = int(np.clip(r - s // 2, 0, H - s)); c0 = int(np.clip(c - s // 2, 0, W - s))
        else:
            r0, c0 = rng.integers(0, H - s + 1), rng.integers(0, W - s + 1)
        x = z[r0:r0 + s, c0:c0 + s]; y = m[r0:r0 + s, c0:c0 + s].astype(np.float32)
        if s != P:
            x = resize(x, (P, P), order=1, anti_aliasing=s > P, preserve_range=True).astype(np.float32)
            y = (resize(y, (P, P), order=1, anti_aliasing=False) > 0.5).astype(np.float32)
        k = rng.integers(4); x, y = np.rot90(x, k), np.rot90(y, k)
        if rng.random() < 0.5:
            x, y = x[:, ::-1], y[:, ::-1]
        x = x * rng.uniform(0.9, 1.1) + rng.uniform(-0.2, 0.2) + rng.normal(0, rng.uniform(0, 0.3), x.shape)
        X.append(x.copy()); Y.append(y.copy())
    return (torch.from_numpy(np.stack(X)[:, None].astype(np.float32)).to(U.DEV),
            torch.from_numpy(np.stack(Y)[:, None].astype(np.float32)).to(U.DEV))


def train_fold(fit, grid, iters, out_pt, deadline=None):
    """Train one U-Net on the images in `fit`; returns True if finished, False if the deadline hit."""
    data = []
    for n in fit:
        i, m, _ = grid_data(n, grid)
        data.append((prep_z(i), m, np.argwhere(m)))
    fr = np.mean([make_batch(data, np.random.default_rng(99))[1].mean().item() for _ in range(25)])
    pos_w = (1 - fr) / max(fr, 1e-6)
    torch.manual_seed(SEED)
    rng = np.random.default_rng(SEED)
    net = U.UNet().to(U.DEV)
    opt = torch.optim.Adam(net.parameters(), lr=U.LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=iters)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(float(pos_w), dtype=torch.float32, device=U.DEV))
    ck = out_pt.with_name(out_pt.stem + "_ckpt.pt")
    it0 = 0
    if ck.exists():
        s = torch.load(ck, map_location=U.DEV, weights_only=False)
        net.load_state_dict(s["net"]); opt.load_state_dict(s["opt"]); sch.load_state_dict(s["sch"])
        rng.bit_generator.state = s["rng"]; it0 = s["it"]
        log(f"{out_pt.name}: resumed at iteration {it0}")
    log(f"{out_pt.name}: train on {[n[4:] for n in fit]}, grid {grid} nm, {iters} iterations, pos_weight {pos_w:.1f}")
    t = time.time()
    for it in range(it0 + 1, iters + 1):
        x, y = make_batch(data, rng)
        lo = net(x); p = torch.sigmoid(lo)
        loss = bce(lo, y) + 1 - (2 * (p * y).sum() + 1) / (p.sum() + y.sum() + 1)
        opt.zero_grad(); loss.backward(); opt.step(); sch.step()
        if it % 100 == 0 or SMOKE:
            log(f"{out_pt.name}: iter {it} loss {loss.item():.4f} ({(time.time() - t) / max(it - it0, 1):.2f} s/iter)")
        if it % 500 == 0 and it < iters:
            torch.save(dict(net=net.state_dict(), opt=opt.state_dict(), sch=sch.state_dict(), it=it,
                            rng=rng.bit_generator.state), ck)
        if deadline and time.time() > deadline:
            log(f"{out_pt.name}: HIT TIME CAP at iteration {it}; fold dropped"); return False
    torch.save(net.state_dict(), out_pt)
    if ck.exists():
        ck.unlink()
    wrote(out_pt)
    return True


def load_net(pt):
    net = U.UNet().to(U.DEV)
    net.load_state_dict(torch.load(pt, map_location=U.DEV))
    return net.eval()


def infer_tta(nets, z):
    """Mean probability over the nets and 8 transforms (4 rotations x 2 flips), each undone before averaging."""
    acc = 0.0; n = 0
    for k in range(4):
        for fl in (False, True):
            zz = np.rot90(z, k)
            if fl:
                zz = zz[:, ::-1]
            zz = np.ascontiguousarray(zz)
            p = np.mean([U.infer(net, zz) for net in nets], axis=0)
            if fl:
                p = p[:, ::-1]
            acc = acc + np.rot90(p, -k); n += 1
    return np.ascontiguousarray(acc / n).astype(np.float32)


# ---------------------------------------------------------------- scoring on the 5.51 nm grid
def to_scoring_grid(prob, name):
    _, m5, p5 = grid_data(name, 5.51)
    if prob.shape != m5.shape:
        prob = resize(prob, m5.shape, order=1, anti_aliasing=True)
    return prob.astype(np.float32), m5, p5


def score(name, prob, rule, c, det_grid, variant, keep_pred=False):
    prob5, m5, p5 = to_scoring_grid(prob, name)
    thr = FIXED_THR if rule == "fixed" else float(np.quantile(prob5, 1 - c))
    pred = C.clean(prob5 >= thr, p5)
    f = M.centreline_f1(pred, m5, p5, TOL)
    if not np.isfinite(f["f1"]):             # empty prediction: nothing found = F1 0 (a NaN would be skipped by mean())
        f["f1"] = 0.0
    r = dict(image=name, px_nm_native=native(name)[2], detection_grid_nm=det_grid, variant=variant, rule=rule,
             threshold_used=thr, dice=C.dice(pred, m5), f1_50=f["f1"], precision_50=f["precision"], recall_50=f["recall"],
             cldice=M.cl_dice(pred, m5, p5), area_ratio=M.area_ratio(pred, m5),
             pred_area_frac=float(pred.mean()), mask_area_frac=float(m5.mean()))
    return (r, pred) if keep_pred else r


def group_of(px):
    return "3.38" if px < 4.5 else "5.51"


# ---------------------------------------------------------------- stage T0
def stage_T0():
    write_criteria()
    c = crit()["coverage_rule"]["c"]
    rows = []
    for grid in (5.51, 3.38):
        for held in ("TEM 38", "TEM 17"):
            pt = P3 / f"t0_unet_g{grid}_{held[4:]}.pt"
            if not pt.exists():
                train_fold([n for n in TRAIN if n != held], grid, ITERS_T0, pt)
            img, _, _ = grid_data(held, grid)
            p = U.infer(load_net(pt), prep_z(img))
            for rule in ("fixed", "coverage"):
                r = score(held, p, rule, c, grid, "T0_plain")
                r["iterations"] = ITERS_T0
                rows.append(r)
                log(f"T0 grid {grid} held {held[4:]} {rule}: F1@50 {r['f1_50']:.3f} Dice {r['dice']:.3f} "
                    f"thr {r['threshold_used']:.3f} area_ratio {r['area_ratio']:.2f}")
    D = pd.DataFrame(rows)
    fn = P3 / "v6_grid_study.csv"; D.to_csv(fn, index=False); wrote(fn)
    m = D.groupby("detection_grid_nm").f1_50.mean()
    win = 3.38 if m[3.38] >= m[5.51] + 0.03 else 5.51
    num = {"mean_f1_50_5.51": float(m[5.51]), "mean_f1_50_3.38": float(m[3.38]), "difference_3.38_minus_5.51": float(m[3.38] - m[5.51]),
           "per_rule": {f"{g}_{r}": float(D[(D.detection_grid_nm == g) & (D.rule == r)].f1_50.mean())
                        for g in (5.51, 3.38) for r in ("fixed", "coverage")},
           "per_image": {f"{g}_{h}": float(D[(D.detection_grid_nm == g) & (D.image == h)].f1_50.mean())
                         for g in (5.51, 3.38) for h in ("TEM 38", "TEM 17")}}
    fill("T0_grid_study", "winner_grid_nm", win); fill("T0_grid_study", "numbers", num)
    log(f"T0 RESULT: mean F1@50 5.51 nm {m[5.51]:.3f}, 3.38 nm {m[3.38]:.3f}; winner {win} nm; per image {num['per_image']}")


# ---------------------------------------------------------------- stage A
def fold_files():
    return {held: P3 / f"v6_unet_fold{k}.pt" for k, held in enumerate(TRAIN, 1)}


def available():
    return {h: p for h, p in fold_files().items() if p.exists()}


def stage_A():
    grid = get_grid()
    for k, (held, pt) in enumerate(fold_files().items(), 1):
        if pt.exists():
            log(f"fold {k} ({held}) already finished"); continue
        if time.time() - T_START > CAP_A_S:
            log(f"STAGE A CAP (3 h) reached before fold {k}; folds finished so far: {sorted(available())}"); break
        ok = train_fold([n for n in TRAIN if n != held], grid, ITERS_A, pt, deadline=T_START + CAP_A_S)
        if not ok:
            break
    log("stage A done; folds on disk:", sorted(available()))


# ---------------------------------------------------------------- stage B
def stage_B():
    grid = get_grid(); c = crit()["coverage_rule"]["c"]
    rows = []
    for held, pt in available().items():
        net = load_net(pt)
        z = prep_z(grid_data(held, grid)[0])
        p1 = U.infer(net, z)
        p8 = infer_tta([net], z)
        np.save(P3 / f"oof_plain_{idn(held)}.npy", p1); np.save(P3 / f"oof_tta_{idn(held)}.npy", p8)
        wrote(P3 / f"oof_tta_{idn(held)}.npy")
        for rule in ("fixed", "coverage"):
            rows.append(score(held, p1, rule, c, grid, "baseline"))
        log(f"B {held}: baseline(fixed 0.9) F1@50 {rows[-2]['f1_50']:.3f}, area_ratio {rows[-2]['area_ratio']:.2f}; "
            f"TTA fixed F1@50 {score(held, p8, 'fixed', c, grid, 'v6a')['f1_50']:.3f}")
    D = pd.DataFrame(rows)
    fn = P3 / "v6_train_loo.csv"; D.to_csv(fn, index=False); wrote(fn)
    log(f"B baseline mean F1@50 over {len(D) // 2} TRAIN images, fixed 0.9: {D[D.rule == 'fixed'].f1_50.mean():.3f}")


# ---------------------------------------------------------------- stage C: DINOv2 tokens (cached)
def tokens(name, grid):
    out = P3 / f"feat_{idn(name)}.npy"
    if out.exists():
        return np.load(out)
    tmp = P3 / f"_in_{idn(name)}.npy"
    np.save(tmp, grid_data(name, grid)[0])
    t = time.time()
    r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--dino-worker", str(tmp), str(out), str(WEIGHTS)],
                       capture_output=True, text=True)
    tmp.unlink(missing_ok=True)
    if r.returncode != 0 or not out.exists():
        raise RuntimeError("DINOv2 worker failed: " + r.stderr[-800:])
    wrote(out); log(f"DINOv2 tokens {name}: {np.load(out, mmap_mode='r').shape}, {time.time() - t:.0f} s")
    return np.load(out)


def stage_C():
    grid = get_grid(); px = grid_data("TEM 38", grid)[2] if grid == 5.51 else PX338
    log(f"DINOv2 ViT-S/14 frozen; effective feature stride 14 px = {14 * px:.0f} nm on the {grid} nm grid "
        f"(the whole 117-135 nm structure spans ~{117 / (14 * px):.1f}-{135 / (14 * px):.1f} patches); context, not fine position")
    for n in TRAIN:
        tokens(n, grid)


def tok_at(tok, ys, xs):
    """Bilinear sample of the token map at pixel coordinates (token centre = 14*i + 6.5)."""
    Ht, Wt, _ = tok.shape
    ti = np.clip((ys - 6.5) / 14, 0, Ht - 1); tj = np.clip((xs - 6.5) / 14, 0, Wt - 1)
    i0, j0 = np.floor(ti).astype(int), np.floor(tj).astype(int)
    i1, j1 = np.minimum(i0 + 1, Ht - 1), np.minimum(j0 + 1, Wt - 1)
    di, dj = (ti - i0)[:, None], (tj - j0)[:, None]
    g = lambda a, b: tok[a, b].astype(np.float32)
    return (g(i0, j0) * (1 - di) * (1 - dj) + g(i0, j1) * (1 - di) * dj + g(i1, j0) * di * (1 - dj) + g(i1, j1) * di * dj)


def feats(p, t):
    p = np.clip(p, 1e-4, 1 - 1e-4).astype(np.float32)
    return np.c_[np.log(p / (1 - p)), p, t]


# ---------------------------------------------------------------- stage D: heads
class Head:
    def __init__(self, kind):
        self.kind = kind

    def fit(self, X, y):
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-6
        Z = (X - self.mu) / self.sd
        if self.kind == "logreg":
            from sklearn.linear_model import LogisticRegression
            self.m = LogisticRegression(C=0.1, max_iter=300).fit(Z, y)
        else:
            torch.manual_seed(SEED)           # MLP runs on the Apple GPU: CPU torch ops hang after sklearn (OpenMP clash)
            self.m = nn.Sequential(nn.Linear(Z.shape[1], 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 1)).to(U.DEV)
            opt = torch.optim.Adam(self.m.parameters(), lr=1e-3, weight_decay=1e-4)
            Zt, yt = torch.from_numpy(Z.astype(np.float32)).to(U.DEV), torch.from_numpy(y.astype(np.float32)).to(U.DEV)
            g = np.random.default_rng(SEED)          # numpy permutation: CPU torch.randperm hangs here (OpenMP clash)
            for _ in range(2 if SMOKE else 15):
                perm = torch.from_numpy(g.permutation(len(Zt))).to(U.DEV)
                for s in range(0, len(Zt), 1024):
                    b = perm[s:s + 1024]
                    loss = nn.functional.binary_cross_entropy_with_logits(self.m(Zt[b])[:, 0], yt[b])
                    opt.zero_grad(); loss.backward(); opt.step()
        return self

    def logit(self, X):
        Z = (X - self.mu) / self.sd
        if self.kind == "logreg":
            return self.m.decision_function(Z)
        with torch.no_grad():
            return self.m(torch.from_numpy(Z.astype(np.float32)).to(U.DEV))[:, 0].float().cpu().numpy()


def head_sample(prob, mask, tok, rng, n_each):
    pos, neg = np.flatnonzero(mask.ravel()), np.flatnonzero(~mask.ravel())
    ip = rng.choice(pos, min(n_each, len(pos)), replace=False); ineg = rng.choice(neg, n_each, replace=False)
    idx = np.r_[ip, ineg]
    ys, xs = np.unravel_index(idx, mask.shape)
    return feats(prob[ys, xs], tok_at(tok, ys.astype(np.float32), xs.astype(np.float32))), np.r_[np.ones(len(ip)), np.zeros(len(ineg))]


def head_dense(head, prob, tok, c):
    """Whole-image head probability, prior-corrected from the balanced sample (prior 0.5) to natural prevalence c."""
    H, W = prob.shape
    Ht, Wt, _ = tok.shape
    xs = np.arange(W, dtype=np.float32)
    tj = np.clip((xs - 6.5) / 14, 0, Wt - 1); j0 = np.floor(tj).astype(int); j1 = np.minimum(j0 + 1, Wt - 1); dj = (tj - j0)[:, None]
    out = np.empty((H, W), np.float32); shift = np.log(c / (1 - c))
    for r0 in range(0, H, 32):
        rows = range(r0, min(r0 + 32, H))
        T = []
        for y in rows:
            ti = float(np.clip((y - 6.5) / 14, 0, Ht - 1)); i0 = int(np.floor(ti)); i1 = min(i0 + 1, Ht - 1); di = ti - i0
            a = tok[i0][j0].astype(np.float32) * (1 - dj) + tok[i0][j1].astype(np.float32) * dj
            b = tok[i1][j0].astype(np.float32) * (1 - dj) + tok[i1][j1].astype(np.float32) * dj
            T.append(a * (1 - di) + b * di)
        X = feats(prob[rows.start:rows.stop].reshape(-1), np.concatenate(T))
        out[rows.start:rows.stop] = (1 / (1 + np.exp(-(head.logit(X) + shift)))).reshape(len(rows), W)
    return out


def stage_D():
    grid = get_grid(); c = crit()["coverage_rule"]["c"]
    n_each = 500 if SMOKE else 20000
    folds = sorted(available())
    cache = {n: (np.load(P3 / f"oof_tta_{idn(n)}.npy"), grid_data(n, grid)[1], tokens(n, grid)) for n in folds}
    for kind in ("logreg", "mlp"):
        for held in folds:
            rng = np.random.default_rng(SEED)
            XY = [head_sample(cache[n][0], cache[n][1], cache[n][2], rng, n_each) for n in folds if n != held]
            X, y = np.concatenate([a for a, _ in XY]), np.concatenate([b for _, b in XY])
            t = time.time()
            h = Head(kind).fit(X, y)
            p = head_dense(h, cache[held][0], cache[held][2], c)
            np.save(P3 / f"head_{kind}_{idn(held)}.npy", p); wrote(P3 / f"head_{kind}_{idn(held)}.npy")
            log(f"D {kind} held {held}: trained on {len(y)} samples, {time.time() - t:.0f} s")


# ---------------------------------------------------------------- stage E: rules and gates
def stage_E():
    grid = get_grid(); cr = crit(); c = cr["coverage_rule"]["c"]
    folds = sorted(available())
    rows = []
    for n in folds:
        for var, stem in VARIANTS.items():
            f = P3 / f"{stem}_{idn(n)}.npy"
            if not f.exists():
                continue
            p = np.load(f)
            for rule in ("fixed", "coverage"):
                rows.append(score(n, p, rule, c, grid, var))
    D = pd.DataFrame(rows)
    fn = P3 / "v6_train_loo.csv"; D.to_csv(fn, index=False); wrote(fn)
    mean = lambda v, r: float(D[(D.variant == v) & (D.rule == r)].f1_50.mean())
    grp = lambda v, r, g: float(D[(D.variant == v) & (D.rule == r) & (D.px_nm_native.map(group_of) == g)].f1_50.mean())
    heads = {h: np.mean([mean(h, "fixed"), mean(h, "coverage")]) for h in ("v6b_logreg", "v6b_mlp") if (D.variant == h).any()}
    head = max(heads, key=heads.get) if heads else None
    rule_score = {r: np.mean([mean("v6a", r)] + ([mean(head, r)] if head else [])) for r in ("fixed", "coverage")}
    rule = max(rule_score, key=rule_score.get)                      # T2
    base = mean("baseline", "fixed")
    v6a, v6b = mean("v6a", rule), (mean(head, rule) if head else float("nan"))
    T1 = bool(head and v6b >= base + 0.05); T3 = bool(v6a >= base + 0.05)
    dino_gain = (v6b - v6a) if head else float("nan")
    if T1 and dino_gain >= 0.02:
        variant = "v6b"
    elif T3:
        variant = "v6a"
    else:
        variant = None
    nums = dict(n_train_images=len(folds), baseline_fixed=base, baseline_coverage=mean("baseline", "coverage"),
                v6a_fixed=mean("v6a", "fixed"), v6a_coverage=mean("v6a", "coverage"),
                heads_mean_over_rules=heads, head_chosen=head, rule_scores_T2=rule_score, rule_locked=rule,
                v6b_at_locked_rule=v6b, v6a_at_locked_rule=v6a, dino_gain_v6b_minus_v6a=dino_gain,
                T1=T1, T2_rule=rule, T3=T3,
                group_means={f"{v}_{r}_{g}": grp(v, r, g) for v in ("baseline", "v6a", head or "v6a") for r in ("fixed", "coverage")
                             for g in ("5.51", "3.38") if ((D.px_nm_native.map(group_of) == g).any())},
                threshold_coverage_per_image={n: float(D[(D.image == n) & (D.rule == "coverage") & (D.variant == "v6a")].threshold_used.iloc[0]) for n in folds},
                outcome=("TEST not opened: T1 and T3 both fail; P5 atlas will use v5" if variant is None else f"{variant} goes to TEST"))
    fill("chosen_configuration", "variant", variant); fill("chosen_configuration", "head", head if variant == "v6b" else None)
    fill("chosen_configuration", "rule", rule); fill("chosen_configuration", "train_numbers", nums)
    log("E per-image F1@50 (rule fixed | coverage):")
    for var in VARIANTS:
        if (D.variant == var).any():
            log(f"   {var:11s} mean fixed {mean(var, 'fixed'):.3f} | coverage {mean(var, 'coverage'):.3f}")
    log(f"E gates: baseline {base:.3f}; rule locked {rule} {rule_score}; head {head} {heads}; v6a {v6a:.3f}; v6b {v6b:.3f}; "
        f"T1 {T1}; T3 {T3}; DINOv2 gain {dino_gain:.3f}; coverage thresholds {nums['threshold_coverage_per_image']}")
    log("E OUTCOME:", nums["outcome"])


# ---------------------------------------------------------------- stage F
def stage_F():
    cr = crit(); cfg = cr["chosen_configuration"]; c = cr["coverage_rule"]["c"]; grid = get_grid()
    variant, rule = cfg["variant"], cfg["rule"]
    head_kind = (cfg["head"] or "").replace("v6b_", "") or None
    if variant is None:
        if not SMOKE:
            log("stage E chose no configuration: TEST stays closed; P5 atlas will use v5"); return
        variant, head_kind = "v6b", "logreg"        # smoke only: exercise the code path
        log("smoke: no configuration chosen, exercising v6b/logreg on a TRAIN image")
    names = ["TEM 38"] if SMOKE else TEST
    log(f"F: {'SMOKE on TRAIN' if SMOKE else 'TEST (opened once)'}: variant {variant}, head {head_kind}, rule {rule}, grid {grid}, images {names}")
    folds = available()
    nets = [load_net(p) for p in folds.values()]
    head = None
    if variant == "v6b":
        n_each = 500 if SMOKE else 20000
        rng = np.random.default_rng(SEED)
        XY = [head_sample(np.load(P3 / f"oof_tta_{idn(n)}.npy"), grid_data(n, grid)[1], tokens(n, grid), rng, n_each) for n in folds]
        head = Head(head_kind).fit(np.concatenate([a for a, _ in XY]), np.concatenate([b for _, b in XY]))
    C.OUT = P3 / "_sep_tmp"; C.OUT.mkdir(exist_ok=True)       # keep PRIMARY's per-profile csv out of the v5 files
    rows = []
    for name in names:
        z = prep_z(grid_data(name, grid)[0])
        p = infer_tta(nets, z)
        if head is not None:
            p = head_dense(head, p, tokens(name, grid), c)
        r, pred = score(name, p, rule or "coverage", c, grid, variant, keep_pred=True)
        np.save(P3 / f"v6_pred_{idn(name)}.npy", pred); wrote(P3 / f"v6_pred_{idn(name)}.npy")
        pr = C.guarded(C.primary, name, pred, "v6", "smoke" if SMOKE else "test") or {}
        r.update(pr); r["stage"] = "smoke_train" if SMOKE else "test"; r["n_fold_models"] = len(nets)
        rows.append(r)
        log(f"F {name} (native {r['px_nm_native']:.2f} nm): thr {r['threshold_used']:.3f} Dice {r['dice']:.3f} F1@50 {r['f1_50']:.3f} "
            f"(P {r['precision_50']:.3f} R {r['recall_50']:.3f}) clDice {r['cldice']:.3f} area_ratio {r['area_ratio']:.2f} "
            f"area {100 * r['pred_area_frac']:.2f}% | SEP pred {r.get('pred_median', np.nan):.1f} vs doc {r.get('doc_median', np.nan):.1f} "
            f"agree {r.get('agree')}")
    sepf = C.OUT / "detector_v5_separation.csv"
    if sepf.exists():
        sepf.replace(P3 / "v6_test_separation.csv" if not SMOKE else P3 / "v6_smoke_separation.csv"); wrote(P3 / "v6_test_separation.csv")
    try:
        C.OUT.rmdir()
    except OSError:
        pass
    D = pd.DataFrame(rows)
    fn = P3 / ("v6_test_results.csv" if not SMOKE else "v6_smoke_results.csv"); D.to_csv(fn, index=False); wrote(fn)
    if not SMOKE:
        n_ag = int(D.agree.fillna(False).astype(bool).sum())
        out = dict(PRIMARY=dict(images_agree=n_ag, passed=n_ag >= 2),
                   SECONDARY_v2=dict(mean_f1_50=float(D.f1_50.mean()), max_area_ratio=float(D.area_ratio.max()),
                                     passed=bool(D.f1_50.mean() >= 0.5 and D.area_ratio.max() <= 3)),
                   SANITY=dict(max_area_frac=float(D.pred_area_frac.max()), passed=bool(D.pred_area_frac.max() <= 0.10)),
                   per_group={g: dict(n=int(len(s)), mean_dice=float(s.dice.mean()), mean_f1_50=float(s.f1_50.mean()))
                              for g, s in D.groupby(D.px_nm_native.map(group_of))},
                   configuration=dict(variant=variant, head=head_kind, rule=rule, grid_nm=grid, n_fold_models=len(nets)),
                   test_informed_changes="none")
        json.dump(out, open(P3 / "v6_test_outcome.json", "w"), indent=1, default=float); wrote(P3 / "v6_test_outcome.json")
        log("F OUTCOME:", json.dumps(out, default=float))
    make_fig11()


# ---------------------------------------------------------------- figure 11
def make_fig11():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from skimage.measure import find_contours
    BLUE, ORANGE, GREEN = "#257de0", "#f47230", "#00b894"
    cr = crit(); cfgv = cr["chosen_configuration"]
    D = pd.read_csv(P3 / "v6_train_loo.csv")
    G = pd.read_csv(P3 / "v6_grid_study.csv")
    fig = plt.figure(figsize=(16, 10.5))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 1], hspace=0.5, wspace=0.9)
    # a) ablation, per pixel-size group (never pooled)
    ax = fig.add_subplot(gs[0, 0:4])
    hc = (cfgv.get("train_numbers") or {}).get("head_chosen") or ("v6b_logreg" if (D.variant == "v6b_logreg").any() else None)
    vars_ = ["baseline", "v6a"] + ([hc] if hc else [])
    x0 = 0; ticks, tl, glab = [], [], []
    for g in ("5.51", "3.38"):
        sub = D[D.px_nm_native.map(group_of) == g]
        if not len(sub):
            continue
        start = x0
        for v in vars_:
            for j, (rule, col) in enumerate((("fixed", BLUE), ("coverage", ORANGE))):
                s = sub[(sub.variant == v) & (sub.rule == rule)]
                if not len(s):
                    continue
                ax.bar(x0 + (j - 0.5) * 0.4, s.f1_50.mean(), 0.38, color=col, label=("threshold 0.9 (fixed)" if rule == "fixed" else "coverage-matched") if (g == "5.51" and v == vars_[0]) else None)
                ax.scatter(np.full(len(s), x0 + (j - 0.5) * 0.4), s.f1_50, color="#191919", s=10, zorder=3)
            ticks.append(x0); tl.append(v.replace("_", " ")); x0 += 1
        glab.append(((start + x0 - 1) / 2, f"native pixel {g} nm (n={sub.image.nunique()} images)")); x0 += 0.8
    ax.set_xticks(ticks); ax.set_xticklabels(tl, fontsize=9)
    for gx, lab in glab:
        ax.text(gx, -0.17, lab, ha="center", fontsize=9, fontweight="bold", transform=ax.get_xaxis_transform())
    ax.set_ylim(0, 1.0); ax.set_ylabel("centreline F1 within 50 nm (mean of the group;\ndots = single held-out images)")
    ax.legend(fontsize=8, loc="upper right"); ax.set_title("A  TRAIN leave-one-image-out ablation (held-out images only)", loc="left", fontsize=10)
    # a') T0 grid study
    ax2 = fig.add_subplot(gs[0, 4:6])
    for i, (h, lab) in enumerate((("TEM 38", "38 (native 5.51 nm)"), ("TEM 17", "17 (native 3.38 nm)"))):
        for j, (g, col) in enumerate(((5.51, "#7f8c8d"), (3.38, "#6c5ce7"))):
            s = G[(G.image == h) & (G.detection_grid_nm == g)]
            ax2.bar(i + (j - 0.5) * 0.4, s.f1_50.mean(), 0.38, color=col, label=f"detection grid {g} nm" if i == 0 else None)
            ax2.scatter(np.full(len(s), i + (j - 0.5) * 0.4), s.f1_50, color="#191919", s=10, zorder=3)
    ax2.set_xticks([0, 1]); ax2.set_xticklabels(["held-out 38\n(native 5.51 nm)", "held-out 17\n(native 3.38 nm)"], fontsize=9)
    w = cr["T0_grid_study"]["winner_grid_nm"]
    ax2.set_ylabel("centreline F1 within 50 nm\n(bar = mean of 2 rules, dots = rules)"); ax2.legend(fontsize=8, loc="upper right")
    ax2.set_title(f"A'  Detection-grid study (T0); winner {w} nm", loc="left", fontsize=10); ax2.set_ylim(0, 1.0)
    # b) TEST per image
    axb = fig.add_subplot(gs[1, 0:3])
    tf = P3 / "v6_test_results.csv"
    if tf.exists() and not SMOKE:
        T = pd.read_csv(tf)
        v5 = pd.read_csv(RES / "p2_metric" / "p2_v5_rescore.csv").set_index("image")
        i = 0; xt, xl, gl = [], [], []
        for g in ("3.38", "5.51"):
            sub = T[T.px_nm_native.map(group_of) == g].sort_values("image")
            if not len(sub):
                continue
            st = i
            for _, r in sub.iterrows():
                axb.bar(i - 0.2, r.dice, 0.38, color=BLUE, label="Dice" if i == 0 else None)
                axb.bar(i + 0.2, r.f1_50, 0.38, color=ORANGE, label="centreline F1 within 50 nm" if i == 0 else None)
                axb.scatter([i + 0.2], [v5.loc[r.image, "f1_50"]], marker="_", s=300, color="#191919", zorder=4,
                            label="v5 F1 within 50 nm (P2)" if i == 0 else None)
                axb.text(i - 0.2, r.dice + 0.01, f"{r.dice:.2f}", ha="center", fontsize=8); axb.text(i + 0.2, r.f1_50 + 0.01, f"{r.f1_50:.2f}", ha="center", fontsize=8)
                xt.append(i); xl.append(f"{r.image[4:]} TEST\narea x{r.area_ratio:.1f}"); i += 1
            gl.append(((st + i - 1) / 2, f"native pixel {g} nm")); i += 1
        axb.set_xticks(xt); axb.set_xticklabels(xl, fontsize=9)
        for gx, lab in gl:
            axb.text(gx, -0.2, lab, ha="center", fontsize=9, fontweight="bold", transform=axb.get_xaxis_transform())
        axb.set_ylim(0, 1.05); axb.legend(fontsize=8, loc="upper right"); axb.set_ylabel("score vs doctor's mask")
        axb.set_title(f"B  TEST (opened once): v6 = {cfgv['variant']}, {cfgv['rule']} rule; area x = predicted / doctor's area", loc="left", fontsize=10)
    else:
        axb.text(0.5, 0.5, "TEST not opened: gates T1 and T3 failed on TRAIN", ha="center", va="center", transform=axb.transAxes); axb.set_axis_off()
        axb.set_title("B  TEST", loc="left", fontsize=10)
    # c) crop from 46
    axc = fig.add_subplot(gs[1, 3:6])
    pf = P3 / "v6_pred_TEM_46.npy"
    if pf.exists() and not SMOKE:
        i5, m5, p5 = grid_data("TEM 46", 5.51); pr = np.load(pf)
        Wn = 400; best = (-1, 0, 0)                        # window with the most doctor's-mask pixels (rule fixed before looking at the prediction)
        for r0 in range(0, i5.shape[0] - Wn + 1, 50):
            for c0 in range(0, i5.shape[1] - Wn + 1, 50):
                n = m5[r0:r0 + Wn, c0:c0 + Wn].sum()
                if n > best[0]:
                    best = (n, r0, c0)
        _, r0, c0 = best
        axc.imshow(i5[r0:r0 + Wn, c0:c0 + Wn], cmap="gray", vmin=np.percentile(i5, 1), vmax=np.percentile(i5, 99), interpolation="none")
        for cc in find_contours(m5[r0:r0 + Wn, c0:c0 + Wn].astype(float), 0.5):
            axc.plot(cc[:, 1], cc[:, 0], color=GREEN, lw=1.2)
        for cc in find_contours(pr[r0:r0 + Wn, c0:c0 + Wn].astype(float), 0.5):
            axc.plot(cc[:, 1], cc[:, 0], color=ORANGE, lw=1.2)
        axc.plot([], [], color=GREEN, label="doctor's mask"); axc.plot([], [], color=ORANGE, label="v6 prediction")
        L = 1000 / p5; axc.plot([20, 20 + L], [Wn - 20, Wn - 20], color="white", lw=4); axc.text(20 + L / 2, Wn - 32, "1 µm", color="white", ha="center")
        axc.legend(fontsize=8, loc="upper right"); axc.set_axis_off()
        axc.set_title("C  TEST image 46 (the v5 failure): the 2.2 µm window with most doctor's mask", loc="left", fontsize=10)
    else:
        axc.text(0.5, 0.5, "TEST not opened: gates T1 and T3 failed on TRAIN", ha="center", va="center", transform=axc.transAxes); axc.set_axis_off()
    fig.suptitle("Detector v6: what fixes the under-detection of v5 (chosen on TRAIN only)", x=0.01, ha="left")
    fn = (P3 if SMOKE else FIGDIR) / "11_detector_v6.png"
    fig.savefig(fn, dpi=120, bbox_inches="tight"); plt.close(fig); wrote(fn); log("figure written:", fn)


STAGES = dict(init=write_criteria, T0=stage_T0, A=stage_A, B=stage_B, C=stage_C, D=stage_D, E=stage_E, F=stage_F, fig=make_fig11)

if __name__ == "__main__":
    log("start; args", sys.argv[1:], "seed", SEED, "device", U.DEV, "output dir", P3)
    np.random.seed(SEED)
    try:
        write_criteria() if ARGS.stage != "init" and not crit_path().exists() else None
        STAGES[ARGS.stage]()
    except SystemExit:
        raise
    except Exception:
        log("FATAL\n" + traceback.format_exc())
        sys.exit(1)
    log("end; stage", ARGS.stage, "files written:", WRITTEN)
