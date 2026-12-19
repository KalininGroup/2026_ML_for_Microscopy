# -*- coding: utf-8 -*-
"""Train the 5-class synthseq MLP (RowFeatures + causal Memory) on simulator strips +
real train scans; 5-fold scan-grouped OOF on real train; full model for val/holdout.

Outputs:
  models/synthseq_mlp.npz, models/synthseq_fold{k}.npz
  out/synthseq_{train,val,holdout}.npz  (scan_ids, p, cls)  train = OOF
  out/synthseq_results.json, out/synthseq_train_log.txt
"""
import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Extracted Challenge 3.10 participant package and the training workspace (raw-row caches).
PKG = Path(os.environ.get("CHALLENGE_PKG", str(HERE.parents[1] / "participant_package"))).resolve()
WS = Path(os.environ.get("CHALLENGE_WS", str(HERE.parents[1] / "work_cache"))).resolve()
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(PKG / "code"))
import features as F  # noqa: E402
import model_numpy as MN  # noqa: E402
import eval_utils  # noqa: E402
from evaluation import metrics  # noqa: E402

CACHE = Path(os.environ.get("CHALLENGE_CACHE", str(HERE / "cache")))
MODELS = HERE / "models"      # synthseq_mlp.npz is written here (copy it to submission_v7/synthseq/models/)
OUT = HERE / "out"
MIN_ONSET = 103
NEAR_AGE = 16
MID_AGE = 60
W = dict(w_clean=1.5, w_near=1.7, w_mid=1.0, w_far=0.5, w_prenear=1.3, w_prefar=0.6,
         w_unobs=0.8, w_real=2.5, w_nonanalytic=2.2)
W_UNOBS = W["w_unobs"]


EXTRA_FAC = 1.0

def extra_w(y, cls, onset, fol, unobs, n_lines):
    """Extra supervision on late/tail rows (last-line class rule) and far-aged rows."""
    y = np.asarray(y, np.int64)
    cls = np.asarray(cls, np.int64); onset = np.asarray(onset, np.int64)
    fol = np.asarray(fol, np.int64); unobs = np.asarray(unobs, bool)
    nl = np.asarray(n_lines, np.int64)
    m = np.ones(len(y), np.float32)
    tail = y >= (nl - 16)
    deg = (cls > 0) & (~unobs)
    clean_scan = cls == 0
    m[tail & deg] *= 2.5
    m[tail & clean_scan] *= 1.5
    ton = np.where(fol >= 0, fol, onset)
    age = y - ton
    m[(age > MID_AGE) & deg & (~tail)] *= 1.3
    if EXTRA_FAC != 1.0:
        m = (1.0 + EXTRA_FAC * (m - 1.0)).astype(np.float32)
    return m


def strip_weights(tr):
    return (tr["weight"].astype(np.float32) *
            extra_w(tr["y"], tr["cls"], tr["onset"], tr["fol"], tr["unobs"], tr["n_lines"]))


# ---------------- compact row sampling / weights (identical to generator) ----------------
def row_weights(y, cls, onset, fol, unobs):
    y = np.asarray(y, np.int64)
    w = np.empty(len(y), np.float32)
    if cls == 0:
        w[:] = W["w_clean"]
        return w
    if unobs:
        w[:] = W["w_unobs"]
        return w
    ton = fol if fol >= 0 else onset
    age = y - ton
    w[:] = W["w_prefar"]
    w[(age >= -NEAR_AGE) & (age < 0)] = W["w_prenear"]
    w[(age >= 0) & (age < NEAR_AGE)] = W["w_near"]
    w[(age >= NEAR_AGE) & (age <= MID_AGE)] = W["w_mid"]
    w[age > MID_AGE] = W["w_far"]
    return w


def sample_rows(rng, cls, onset, fol, n, unobs, n_pre=30, n_post=30, tail=4, n_clean=100,
                scheme="obs"):
    if cls == 0:
        rows = set(rng.choice(np.arange(MIN_ONSET, n - tail), size=min(n_clean, n - tail - MIN_ONSET),
                              replace=False).tolist())
        rows.update(range(n - tail, n))
        return np.array(sorted(rows), np.int64)
    ton = (fol if (scheme == "obs" and fol >= 0) else onset)
    rows = set(range(max(MIN_ONSET, ton - NEAR_AGE), min(n, ton + NEAR_AGE)))
    mid = np.arange(ton + NEAR_AGE, min(n, ton + MID_AGE))
    rows.update(mid[::2].tolist())
    pre_pool = np.arange(MIN_ONSET, max(MIN_ONSET, ton - NEAR_AGE))
    if pre_pool.size:
        rows.update(rng.choice(pre_pool, size=min(n_pre, pre_pool.size), replace=False).tolist())
    post_pool = np.arange(ton + MID_AGE, n - tail)
    if post_pool.size:
        rows.update(rng.choice(post_pool, size=min(n_post, post_pool.size), replace=False).tolist())
    rows.update(range(n - tail, n))
    return np.array(sorted(rows), np.int64)


# ---------------- MLP ----------------
def make_model(Fdim, hidden=(96, 48), dropout=0.05):
    import torch.nn as nn
    layers = [nn.Dropout(dropout), nn.Linear(Fdim, hidden[0]), nn.ReLU(),
              nn.Linear(hidden[0], hidden[1]), nn.ReLU(), nn.Linear(hidden[1], 5)]
    return nn.Sequential(*layers)


def torch_layers(model):
    import torch.nn as nn
    lin = [m for m in model.modules() if isinstance(m, nn.Linear)]
    return [(l.weight.detach().numpy().T.astype(np.float32), l.bias.detach().numpy().astype(np.float32))
            for l in lin]


def eval_hold_strips(probs, ho, tau_mode="own"):
    """probs (N,5) for holdout strip rows aligned with ho arrays -> score dict."""
    X = ho
    scan_i = X["scan_i"]
    uniq = np.unique(scan_i)
    scans = []
    clean_peaks = []
    for si in uniq:
        m = scan_i == si
        cls = int(X["cls"][m][0]); onset = int(X["onset"][m][0]); n_lines = int(X["n_lines"][m][0])
        yy = X["y"][m]
        p = np.zeros(1024, np.float64)
        p[yy] = 1.0 - probs[m][:, 0]
        p[:MIN_ONSET] = 0.0
        cls_last = probs[m][-1]
        scans.append(dict(scan_id=f"strip_{int(si)}", degradation_class=cls,
                          onset_line=(onset if cls > 0 else -1), n_lines=n_lines,
                          p_deg=p[:n_lines], final_class_probs=cls_last))
        if cls == 0:
            clean_peaks.append(float(p[:n_lines].max()))
    if tau_mode == "own":
        tau = metrics.calibrate_threshold(clean_peaks, 0.05)
    else:
        tau = float(tau_mode)
    return metrics.score_scans(scans, tau, 0.05)


def fmt_res(res):
    o = res["trigger_outcomes_degraded"]
    lat = res["latency_lines"]
    vd = res["latency_lines_valid_triggers_only"]
    out = (f"tau={res['tau']:.6f} FAR={res['false_alarm_rate_clean']:.3f} "
           f"v/p/m={o['valid']}/{o['premature']}/{o['missed']} "
           f"lat mean/med={lat['mean']:.1f}/{lat['median']:.1f} "
           f"valid mean/med={vd['mean'] if vd['n'] else float('nan'):.1f}/{vd['median'] if vd['n'] else float('nan'):.1f} "
           f"F1={res['macro_f1']:.4f}")
    return out


def detailed_metrics(res):
    o = res["trigger_outcomes_degraded"]
    lat = res["latency_lines"]
    vd = res["latency_lines_valid_triggers_only"]
    per = []
    for c in range(1, 5):
        rr = [r for r in res["per_scan"] if r["degradation_class"] == c]
        out = {k: sum(1 for r in rr if r["outcome"] == k) for k in ("valid", "premature", "missed")}
        latc = [r["latency_lines"] for r in rr]
        valc = [r["latency_lines"] for r in rr if r["outcome"] == "valid"]
        per.append(dict(cls=c, n=len(rr), **out,
                        mean_lat=float(np.mean(latc)) if latc else None,
                        median_lat=float(np.median(latc)) if latc else None,
                        valid_median=float(np.median(valc)) if valc else None,
                        le1=int(sum(1 for x in valc if x <= 1)),
                        le3=int(sum(1 for x in valc if x <= 3)),
                        le5=int(sum(1 for x in valc if x <= 5))))
    deg = [r["latency_lines"] for r in res["per_scan"] if r["degradation_class"] > 0]
    deg = np.asarray(deg, np.float64)
    val_trig = [r for r in res["per_scan"] if r["degradation_class"] > 0 and r["outcome"] == "valid"]
    return dict(tau=res["tau"], far=res["false_alarm_rate_clean"],
                outcomes=o, mean_lat=lat["mean"], median_lat=lat["median"],
                valid_mean=vd["mean"], valid_median=vd["median"],
                le1=int((deg <= 1).sum()), le3=int((deg <= 3).sum()), le5=int((deg <= 5).sum()),
                valid_le1=int(sum(1 for r in val_trig if r["latency_lines"] <= 1)),
                valid_le3=int(sum(1 for r in val_trig if r["latency_lines"] <= 3)),
                valid_le5=int(sum(1 for r in val_trig if r["latency_lines"] <= 5)),
                macro_f1=res["macro_f1"], f1_by_class=res["f1_by_class"],
                confusion=res["confusion_true_by_predicted"], per_class=per,
                clean_peaks_sorted=[float(max(r2["p_deg"])) for r2 in []],
                per_scan=[{k: r.get(k) for k in ("scan_id", "degradation_class", "onset_line",
                                                 "predicted_onset", "predicted_class", "latency_lines", "outcome")}
                          for r in res["per_scan"]])


def load_strips():
    files = sorted(glob.glob(str(CACHE / "strips_train_*.npz")))
    parts = [np.load(f) for f in files]
    keys = ["X", "y", "target", "weight", "scan_i", "cls", "onset", "fol", "unobs", "n_lines", "pitch", "proc"]
    tr = {k: np.concatenate([np.asarray(p[k]) for p in parts if np.asarray(p["X"]).size > 0]) for k in keys}
    hfiles = sorted(glob.glob(str(CACHE / "strips_hold_*.npz")))
    hparts = [np.load(f) for f in hfiles]
    hparts = [p for p in hparts if np.asarray(p["X"]).size > 0]
    ho = {k: np.concatenate([np.asarray(p[k]) for p in hparts]) for k in keys}
    return tr, ho, files, hfiles


def build_real_compact(Xmm, rec, scheme="obs", seed_base=4242, idx=0):
    rng = np.random.Generator(np.random.PCG64([seed_base, int(idx)]))
    cls = int(rec["cls"]); onset = int(rec["onset"]); fol = int(rec["fol"]); unobs = bool(rec["unobs"])
    n = 1024
    ys = sample_rows(rng, cls, onset, fol, n, unobs, scheme=scheme)
    X = np.asarray(Xmm[idx][ys], np.float32)
    ton = onset if scheme == "onset" else (fol if fol >= 0 else onset)
    target = np.where((cls > 0) & (not unobs) & (ys >= ton), cls, 0).astype(np.int64)
    w = row_weights(ys, cls, onset, fol, unobs) * W["w_real"]
    if rec.get("source", "analytic") != "analytic":
        w = w * W["w_nonanalytic"]
    w = w * extra_w(ys, np.full(len(ys), cls), np.full(len(ys), onset),
                    np.full(len(ys), fol), np.full(len(ys), unobs), np.full(len(ys), n))
    return X, target, w.astype(np.float32)


def train_one(Xtr, ytr, wtr, Xho, who, mean, std, hidden=(96, 48), epochs=14, batch=4096,
              lr=2e-3, wd=1e-2, dropout=0.05, seed=0, ho_pack=None, tag="", select="ce", noise=0.0):
    import torch
    import torch.nn as nn
    import torch.nn.functional as Fn
    torch.set_num_threads(2)
    torch.manual_seed(seed)
    rng = np.random.Generator(np.random.PCG64(seed + 11))
    Z = MN.prep_mlp(Xtr, mean, std)
    Zh = MN.prep_mlp(Xho, mean, std)
    Zt = torch.from_numpy(Z); yt = torch.from_numpy(ytr.astype(np.int64)); wt = torch.from_numpy(wtr)
    Zht = torch.from_numpy(Zh); wht = torch.from_numpy(who)
    model = make_model(Z.shape[1], hidden, dropout)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd, betas=(0.9, 0.999))
    n = Z.shape[0]
    steps = max(1, (n + batch - 1) // batch)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps, eta_min=lr * 0.02)
    best = dict(ce=1e9, epoch=-1, state=None, det=None, score=1e9, ce_epoch=-1, ce_state=None)
    hist = []
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(n)
        tot = 0.0
        for s in range(0, n, batch):
            ii = perm[s:s + batch]
            xb = Zt[ii]
            if noise > 0:
                xb = xb + noise * torch.randn_like(xb)
            logits = model(xb)
            ce = Fn.cross_entropy(logits, yt[ii], reduction="none")
            ww = wt[ii]
            loss = (ce * ww).sum() / ww.sum().clamp_min(1e-6)
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += float(loss.item()) * len(ii)
        # holdout evaluation
        model.eval()
        with torch.no_grad():
            lh = model(Zht)
            ceh = Fn.cross_entropy(lh, torch.from_numpy(ho_pack["target"].astype(np.int64)), reduction="none")
            hce = float((ceh * wht).sum() / wht.sum().clamp_min(1e-6))
            ph = torch.softmax(lh, dim=1).numpy()
        det = None
        score = 1e9
        if ho_pack is not None and (ep >= 3):
            det = eval_hold_strips(ph, ho_pack)
            latm = float(det["latency_lines"]["mean"])
            f1 = float(det["macro_f1"])
            score = latm - 100.0 * f1
            det = {k: v for k, v in dict(vpj=det["trigger_outcomes_degraded"],
                                         lat=latm, med=det["latency_lines"]["median"],
                                         f1=f1, far=det["false_alarm_rate_clean"]).items()}
        hist.append(dict(epoch=ep, loss=tot / n, hold_ce=hce, det=det, score=(None if det is None else score)))
        if hce < best["ce"]:
            best["ce"] = hce; best["ce_epoch"] = ep
            best["ce_state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
        if (det is not None) and score < best["score"]:
            best["score"] = score; best["epoch"] = ep; best["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best["det"] = det
        elif select == "ce" and hce < best["ce"] and best["epoch"] < 0:
            best["epoch"] = ep
            best["state"] = {k: v.detach().clone() for k, v in model.state_dict().items()}
            best["det"] = det
        if ep in (1, 4, 8, 11, epochs):
            print(f"  [{tag}] ep {ep:2d}/{epochs} loss {tot/n:.4f} hold_ce {hce:.4f} det {det} score {score:.1f}", flush=True)
    if select == "ce":
        best["epoch"] = best["ce_epoch"]
        best["state"] = best["ce_state"]
        best["ce"] = best["ce"]
    model.load_state_dict(best["state"])
    model.eval()
    return model, best, hist


def predict_torch(model, X, mean, std, batch=32768):
    import torch
    torch.set_num_threads(2)
    Z = MN.prep_mlp(X, mean, std)
    outs = []
    model.eval()
    with torch.no_grad():
        for s in range(0, len(Z), batch):
            outs.append(torch.softmax(model(torch.from_numpy(Z[s:s + batch])), dim=1).numpy())
    return np.concatenate(outs, axis=0).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=14)
    ap.add_argument("--hidden", default="96,48")
    ap.add_argument("--scheme", default="obs", choices=["obs", "onset"])
    ap.add_argument("--folds", default="0,1,2,3,4")
    ap.add_argument("--tag", default="")
    ap.add_argument("--skip-full", action="store_true")
    ap.add_argument("--select", default="comp", choices=["ce", "comp"])
    ap.add_argument("--dropout", type=float, default=0.10)
    ap.add_argument("--wd", type=float, default=0.03)
    ap.add_argument("--noise", type=float, default=0.05)
    ap.add_argument("--extra-w", type=float, default=1.0)
    args = ap.parse_args()
    global EXTRA_FAC
    EXTRA_FAC = float(args.extra_w)
    hidden = tuple(int(x) for x in args.hidden.split(","))
    MODELS.mkdir(parents=True, exist_ok=True)
    OUT.mkdir(parents=True, exist_ok=True)
    log_path = OUT / f"synthseq_train_log{args.tag}.txt"
    lf = open(log_path, "w", encoding="utf-8")

    def P(*a):
        s = " ".join(str(x) for x in a)
        print(s, flush=True)
        lf.write(s + "\n"); lf.flush()

    t0 = time.time()
    floors = np.load(CACHE / "floors.npz")["floors"]
    real_meta = json.load(open(CACHE / "real_meta.json", encoding="utf-8"))
    tr, ho, tr_files, ho_files = load_strips()
    P("strips train:", tr["X"].shape, "from", [Path(f).name for f in tr_files],
      "hold:", ho["X"].shape, "from", [Path(f).name for f in ho_files])
    P("real train scans", len(real_meta["train"]), "val", len(real_meta["val"]), "holdout", len(real_meta["holdout"]))

    # global standardisation from strip rows (clipped raw)
    Xs = tr["X"]
    Xc = np.clip(Xs, -MN.CLIP_RAW, MN.CLIP_RAW)
    mean = Xc.mean(axis=0, dtype=np.float64).astype(np.float32)
    std = np.maximum(Xc.std(axis=0, dtype=np.float64).astype(np.float32), 1e-3)

    # real compact training rows (deterministic per scan)
    Xtr_real = np.load(CACHE / "train_X.npy", mmap_mode="r")
    Xval_real = np.load(CACHE / "val_X.npy", mmap_mode="r")
    Xhold_real = np.load(CACHE / "holdout_X.npy", mmap_mode="r")
    real_rows = []
    for i, rec in enumerate(real_meta["train"]):
        real_rows.append(build_real_compact(Xtr_real, rec, scheme=args.scheme, idx=i))
    P("real compact rows:", sum(len(r[0]) for r in real_rows))

    # folds (stratified by class, scan grouped)
    n_tr = len(real_meta["train"])
    folds = np.zeros(n_tr, np.int64)
    rng_f = np.random.Generator(np.random.PCG64(42))
    for c in range(5):
        ii = [i for i in range(n_tr) if real_meta["train"][i]["cls"] == c]
        perm = rng_f.permutation(len(ii))
        for k, j in enumerate(perm):
            folds[ii[j]] = k % 5
    P("fold counts:", np.bincount(folds).tolist())

    # holdout strips pack (for early stopping)
    ho_pack = dict(ho)
    who = ho["weight"].astype(np.float32)
    w_strip = strip_weights(tr)
    P(f"strip weights: base sum {tr['weight'].sum():.0f} -> adjusted {w_strip.sum():.0f}")

    n_scan = n_tr
    p_train = np.zeros((n_scan, 1024), np.float32)
    cls_train = np.zeros((n_scan, 5), np.float32)
    fold_models = {}
    done_folds = []
    hist_all = {}
    for k in [int(x) for x in args.folds.split(",")]:
        done_folds.append(k)
        t1 = time.time()
        keep = folds != k
        Xr = np.concatenate([real_rows[i][0] for i in range(n_tr) if keep[i]], axis=0)
        yr = np.concatenate([real_rows[i][1] for i in range(n_tr) if keep[i]], axis=0)
        wr = np.concatenate([real_rows[i][2] for i in range(n_tr) if keep[i]], axis=0)
        Xtr = np.concatenate([tr["X"], Xr], axis=0)
        ytr = np.concatenate([tr["target"].astype(np.int64), yr], axis=0)
        wtr = np.concatenate([w_strip, wr], axis=0)
        P(f"fold {k}: rows {Xtr.shape} (real {len(Xr)}), effective weight strip {w_strip.sum():.0f} real {wr.sum():.0f}")
        model, best, hist = train_one(Xtr, ytr, wtr, ho["X"], who, mean, std, hidden=hidden,
                                      epochs=args.epochs, seed=0, ho_pack=ho_pack, tag=f"fold{k}{args.tag}",
                                      select=args.select, dropout=args.dropout, wd=args.wd, noise=args.noise)
        hist_all[f"fold{k}"] = hist
        layers = torch_layers(model)
        MN.save_npz(MODELS / f"synthseq{args.tag}_fold{k}.npz", layers, mean, std,
                    extra=dict(floors=floors, best_epoch=np.array([best["epoch"]], np.int32)))
        fold_models[k] = True
        # OOF predictions on held-out real train scans (full 1024 rows)
        for i in range(n_tr):
            if folds[i] != k:
                continue
            probs = predict_torch(model, np.asarray(Xtr_real[i], np.float32), mean, std)
            p = 1.0 - probs[:, 0]
            p[:MIN_ONSET] = 0.0
            p_train[i] = p.astype(np.float32)
            cls_train[i] = probs[-1]
        P(f"fold {k} done in {time.time()-t1:.1f}s; best ep {best['epoch']} hold_ce {best['ce']:.4f} det {best['det']}")
        # free memory
        del model, Xtr, ytr, wtr

    # ---------------- full model ----------------
    val_p = val_c = None
    hold_p = hold_c = None
    ho_strip_probs = None
    full_train_p = full_train_c = None
    if not args.skip_full:
        t1 = time.time()
        Xr = np.concatenate([real_rows[i][0] for i in range(n_tr)], axis=0)
        yr = np.concatenate([real_rows[i][1] for i in range(n_tr)], axis=0)
        wr = np.concatenate([real_rows[i][2] for i in range(n_tr)], axis=0)
        Xtr = np.concatenate([tr["X"], Xr], axis=0)
        ytr = np.concatenate([tr["target"].astype(np.int64), yr], axis=0)
        wtr = np.concatenate([w_strip, wr], axis=0)
        P(f"full model rows {Xtr.shape} (real {len(Xr)}) eff weights strip {w_strip.sum():.0f} real {wr.sum():.0f}")
        model, best, hist = train_one(Xtr, ytr, wtr, ho["X"], who, mean, std, hidden=hidden,
                                      epochs=args.epochs, seed=0, ho_pack=ho_pack, tag=f"full{args.tag}",
                                      select=args.select, dropout=args.dropout, wd=args.wd, noise=args.noise)
        hist_all["full"] = hist
        layers = torch_layers(model)
        MN.save_npz(MODELS / f"synthseq{args.tag}_mlp.npz", layers, mean, std,
                    extra=dict(floors=floors, best_epoch=np.array([best["epoch"]], np.int32)))
        P(f"full done in {time.time()-t1:.1f}s; best ep {best['epoch']} hold_ce {best['ce']:.4f} det {best['det']}")
        # predictions
        def scan_preds(Xmm, n):
            Pn = np.zeros((n, 1024), np.float32); Cn = np.zeros((n, 5), np.float32)
            for i in range(n):
                probs = predict_torch(model, np.asarray(Xmm[i], np.float32), mean, std)
                p = 1.0 - probs[:, 0]; p[:MIN_ONSET] = 0.0
                Pn[i] = p.astype(np.float32); Cn[i] = probs[-1]
            return Pn, Cn
        val_p, val_c = scan_preds(Xval_real, len(real_meta["val"]))
        hold_p, hold_c = scan_preds(Xhold_real, len(real_meta["holdout"]))
        full_train_p, full_train_c = scan_preds(Xtr_real, n_tr)
        # strips hold full row probabilities
        ho_strip_probs = predict_torch(model, ho["X"], mean, std)
        np.save(CACHE / f"ho_strip_probs{args.tag}.npy", ho_strip_probs)
        np.save(CACHE / f"full_train_p{args.tag}.npy", full_train_p)
        del model, Xtr, ytr, wtr, Xr, yr, wr
        import torch; torch.cuda.empty_cache() if torch.cuda.is_available() else None

    # ---------------- save out arrays ----------------
    train_ids = np.array([e["scan_id"] for e in real_meta["train"]])
    val_ids = np.array([e["scan_id"] for e in real_meta["val"]])
    hold_ids = np.array([e["scan_id"] for e in real_meta["holdout"]])
    if len(fold_models) < 5:
        np.savez_compressed(OUT / f"synthseq{args.tag}_partial_oof.npz",
                            scan_ids=train_ids, p=p_train, cls=cls_train, folds=folds,
                            done_folds=np.array(done_folds, np.int64))
    if len(fold_models) == 5:
        np.savez_compressed(OUT / f"synthseq{args.tag}_train.npz", scan_ids=train_ids,
                            p=p_train, cls=cls_train)
    if val_p is not None:
        np.savez_compressed(OUT / f"synthseq{args.tag}_val.npz", scan_ids=val_ids, p=val_p, cls=val_c)
        np.savez_compressed(OUT / f"synthseq{args.tag}_holdout.npz", scan_ids=hold_ids, p=hold_p, cls=hold_c)

    # ---------------- evaluation ----------------
    results = dict(scheme=args.scheme, epochs=args.epochs, hidden=list(hidden),
                   select=args.select, dropout=args.dropout, wd=args.wd, noise=args.noise,
                   strips_rows=int(len(tr["X"])), strips_files=[Path(f).name for f in tr_files],
                   fold_counts=np.bincount(folds).tolist(), folds=folds.tolist(),
                   hist={k: [{kk: (vv if kk not in ("hold_det", "det") else vv) for kk, vv in h.items()} for h in v]
                         for k, v in hist_all.items()})
    if len(fold_models) == 5 and val_p is not None:
        # tau per official pooled rule: train OOF clean (30) + val clean (10)
        p_by_id = {}
        for split, Pn in (("train", p_train), ("val", val_p)):
            man = eval_utils.manifest(split)
            p_by_id[split] = {e["scan_id"]: Pn[i].astype(np.float64) for i, e in enumerate(man)}
        tau, peaks = eval_utils.calibrate_pooled(p_by_id, 0.05)
        P(f"pooled clean peaks n={len(peaks)} tau={tau:.8f} top6={np.round(sorted(peaks)[-6:],4)}")
        c_by_id = {}
        for split, Cn in (("train", cls_train), ("val", val_c)):
            man = eval_utils.manifest(split)
            c_by_id[split] = {e["scan_id"]: Cn[i].astype(np.float64) for i, e in enumerate(man)}
        res_tr = eval_utils.score_split("train", p_by_id["train"], c_by_id["train"], tau=tau)
        res_va = eval_utils.score_split("val", p_by_id["val"], c_by_id["val"], tau=tau)
        P("TRAIN OOF:", fmt_res(res_tr))
        P("  per-class:", eval_utils.per_class_table(res_tr))
        P("  f1_by_class:", np.round(res_tr["f1_by_class"], 4).tolist())
        P("  conf:\n", np.asarray(res_tr["confusion_true_by_predicted"]))
        P("VAL:", fmt_res(res_va))
        P("  per-class:", eval_utils.per_class_table(res_va))
        P("  f1_by_class:", np.round(res_va["f1_by_class"], 4).tolist())
        P("  conf:\n", np.asarray(res_va["confusion_true_by_predicted"]))
        results["tau_pooled"] = tau
        results["clean_peaks_pooled"] = sorted([float(x) for x in peaks])
        results["train_oof"] = detailed_metrics(res_tr)
        results["val"] = detailed_metrics(res_va)
        # synth_holdout (80 analytic); official tau transferred
        ph_by = {e["scan_id"]: hold_p[i].astype(np.float64) for i, e in enumerate(eval_utils.manifest("holdout"))}
        ch_by = {e["scan_id"]: hold_c[i].astype(np.float64) for i, e in enumerate(eval_utils.manifest("holdout"))}
        res_ho = eval_utils.score_split("holdout", ph_by, ch_by, tau=tau)
        P("SYNTH_HOLDOUT(80, onset labels, tau pooled):", fmt_res(res_ho))
        P("  per-class:", eval_utils.per_class_table(res_ho))
        P("  f1_by_class:", np.round(res_ho["f1_by_class"], 4).tolist())
        results["synth_holdout"] = detailed_metrics(res_ho)
        # internal strips holdout: tau own (16 clean strips) + tau pooled
        if ho_strip_probs is not None:
            res_str_own = eval_hold_strips(ho_strip_probs, ho, tau_mode="own")
            res_str_pool = eval_hold_strips(ho_strip_probs, ho, tau_mode=tau)
            P("STRIPS_HOLDOUT(80 strips, own tau):", fmt_res(res_str_own))
            P("  per-class:", eval_utils.per_class_table(res_str_own))
            P("STRIPS_HOLDOUT(80 strips, pooled tau):", fmt_res(res_str_pool))
            results["strips_holdout_own_tau"] = detailed_metrics(res_str_own)
            results["strips_holdout_pooled_tau"] = detailed_metrics(res_str_pool)
        # in-sample full-model train (diagnostic only)
        if full_train_p is not None:
            pf_by = {e["scan_id"]: full_train_p[i].astype(np.float64) for i, e in enumerate(eval_utils.manifest("train"))}
            res_in = eval_utils.score_split("train", pf_by, c_by_id["train"], tau=tau)
            P("TRAIN in-sample (diagnostic):", fmt_res(res_in))
            results["train_insample"] = detailed_metrics(res_in)
        json.dump(results, open(OUT / f"synthseq_results{args.tag}.json", "w"), indent=1)
        P(f"saved results; total {time.time()-t0:.0f}s")
    else:
        # partial run (e.g. onset-vs-observable comparison): score processed folds at fixed taus
        done_mask = np.isin(folds, done_folds)
        subset = []
        for i in np.flatnonzero(done_mask):
            rec = real_meta["train"][i]
            subset.append(dict(scan_id=rec["scan_id"], degradation_class=int(rec["cls"]),
                               onset_line=(int(rec["onset"]) if rec["cls"] > 0 else -1), n_lines=1024,
                               p_deg=p_train[i].astype(np.float64), final_class_probs=cls_train[i].astype(np.float64)))
        taus = [0.90, 0.95, 0.97, 0.98, 0.99]
        own_peaks = [float(s["p_deg"].max()) for s in subset if s["degradation_class"] == 0]
        t_own = metrics.calibrate_threshold(own_peaks, 0.05) if own_peaks else 0.99
        P(f"PARTIAL OOF ({args.scheme}, folds {done_folds}, n={len(subset)}): own_clean_tau={t_own:.6f} peaks={np.round(sorted(own_peaks),4)}")
        part = {}
        for tt in taus + [t_own]:
            rr = metrics.score_scans(subset, tt, 0.05)
            P(f"  tau={tt:.5f} " + fmt_res(rr))
            part[f"{tt:.5f}"] = detailed_metrics(rr)
        results["partial_oof"] = part
        json.dump(results, open(OUT / f"synthseq_results{args.tag}.json", "w"), indent=1)
        P(f"partial run done; total {time.time()-t0:.0f}s")
    lf.close()


if __name__ == "__main__":
    main()
