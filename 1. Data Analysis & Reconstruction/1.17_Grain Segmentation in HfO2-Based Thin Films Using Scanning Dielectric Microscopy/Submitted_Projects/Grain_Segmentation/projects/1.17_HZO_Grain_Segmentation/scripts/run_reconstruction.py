"""Reconstruction track (R0-R5): training and evaluation. Reconstructions are written ONLY under results/phase5/ and every manifest
carries the label "Reconstructed, not measured data." Source TIFFs are read-only.
  train-syn            R4 (ensemble of 1) and R3 trained on synthetic DEVELOPMENT seeds only
  train-real           per fold: R4 (ensemble of 1) and R3 trained on the fold's development fields only (leakage guard enforced)
  train-t6             data-sufficiency test (fold 3): R4 trained on 4 / 8 / 12 development pairs
  eval-syn BLOCK       R0-R5 against the known clean reference; saves reconstructions for the hybrid segmentation
  eval-real            held-out fields of each fold: unfused prediction loss, SDM/PFM consistency, invented-feature check, gate fraction
Usage: python scripts/run_reconstruction.py COMMAND [BLOCK] [--iters N]"""
import argparse, json, resource, sys, time
from pathlib import Path
import numpy as np, pandas as pd, torch
from scipy.ndimage import distance_transform_edt, gaussian_filter
from skimage.morphology import remove_small_objects, skeletonize
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import crossfit as CF  # noqa: E402
from src.label_free import metrics as M, nets as N, recon_basic as R, segmenters as S, realdata as D  # noqa: E402

SYN = ROOT / "results" / "phase4_synthetic"
OUT = ROOT / "results" / "phase5"
MOD = OUT / "models"
LABEL = "Reconstructed, not measured data."
import os
torch.set_num_threads(int(os.environ.get('TORCH_THREADS', 6)))


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def syn_entries(block):
    return json.loads((SYN / block / "manifest.json").read_text())["entries"]


def syn_pair(block, e):
    z = np.load(SYN / block / e["file"])
    return z["forward"].astype(float), z["backward"].astype(float), z


def save(nets, name):
    MOD.mkdir(parents=True, exist_ok=True)
    for i, n in enumerate(nets):
        torch.save(n, MOD / f"{name}_{i}.pt")


def load(name):
    fs = sorted(MOD.glob(f"{name}_*.pt"))
    nets = [torch.load(f, weights_only=False) for f in fs]
    for n in nets:
        n.eval()
    return nets


def train_set(pairs, singles, name, iters, ens=1):   # ensemble 1 (CPU budget; documented deviation from 2)
    hist = {}
    if not (MOD / f"r4_{name}_{ens - 1}.pt").exists():
        nets = []
        for s in range(ens):
            n, h = N.train_n2n(pairs, iters=iters, batch=16, seed=s, log=log); nets.append(n); hist[f"r4_seed{s}"] = h
        save(nets, f"r4_{name}")
    if not (MOD / f"r3_{name}_0.pt").exists():
        n, h = N.train_structn2v(singles, iters=iters, batch=16, seed=0, log=log); save([n], f"r3_{name}"); hist["r3"] = h
    (MOD / f"history_{name}.json").write_text(json.dumps(hist))


def real_pair(m, p, mod):
    f, b = D.load(m, p, mod, "Z", "Forward"), D.load(m, p, mod, "Z", "Backward")
    fc, bc, c, sh, gx = R.lag_corrected_pair(f, b)
    return f, b, fc, bc, c, gx


def ridges(img):
    """Gradient-magnitude ridges of the v0 relief: skeleton of the top 15 % relief, components of >= 2 px."""
    smooth, _, _ = S.v0_parts(img)
    from skimage.filters import sobel
    rel = sobel(smooth)
    sk = skeletonize(rel > np.percentile(rel, 85))
    return remove_small_objects(sk, max_size=1)


def invented_fraction(rec, f, b):
    rr = ridges(rec)
    ref = ridges(f) | ridges(b)
    if rr.sum() == 0:
        return 0.0
    return float((distance_transform_edt(~ref)[rr] > 2).mean())


def recon_all(f, b, nets4, nets3, sigma_hat):
    """Returns dict of reconstructions and timings. R0 = Forward (measured). R3 = single-scan (Forward)."""
    out, t = {}, {}
    t0 = time.time(); out["R0"] = f.copy(); t["R0"] = 0.0
    t0 = time.time(); out["R1"] = R.r1_row_median(f); t["R1"] = time.time() - t0
    t0 = time.time(); fc, bc, c, sh, gx = R.lag_corrected_pair(f, b); out["R2"] = (fc + bc) / 2; t["R2"] = time.time() - t0
    t0 = time.time(); out["R3"] = N.predict(nets3, f); t["R3"] = time.time() - t0
    t0 = time.time(); out["R4"] = N.r4_reconstruct(nets4, fc, bc); t["R4"] = time.time() - t0 + t["R2"]
    t0 = time.time(); z = R.reliability_z(fc, bc, sigma_hat); gate = z > 3
    out["R5"] = np.where(gate, out["R2"], out["R4"]); t["R5"] = time.time() - t0 + t["R4"]
    return out, t, dict(lag_c_px=c, gate_fraction=float(gate.mean()), fc=fc, bc=bc)


def cmd_train_syn(iters):
    E = syn_entries("development")
    pairs, singles = [], []
    for e in E:
        f, b, _ = syn_pair("development", e)
        fc, bc, *_ = R.lag_corrected_pair(f, b)
        pairs.append((fc, bc)); singles += [f, b]
    sig = float(np.median([R.noise_sigma(p[0], p[1]) for p in pairs]))
    (MOD / "sigma_hat_synthetic_development.json").parent.mkdir(parents=True, exist_ok=True)
    (MOD / "sigma_hat_synthetic_development.json").write_text(json.dumps({"sigma_hat_nm": sig, "source": "synthetic development seeds 0-19"}))
    train_set(pairs, singles, "syn", iters)


def fold_dev_data(fold):
    used = []
    pairs, singles, sig = [], [], {"SDM": [], "PFM": []}
    for m, p in fold.development:
        for mod in ("SDM", "PFM"):
            used += [D.path(m, p, mod, "Z", d) for d in ("Forward", "Backward")]
            f, b, fc, bc, c, gx = real_pair(m, p, mod)
            pairs.append((fc, bc)); singles += [f, b]; sig[mod].append(R.noise_sigma(fc, bc))
    CF.assert_no_leakage(fold, used)            # every training file belongs to a development field of this fold
    return pairs, singles, {k: float(np.median(v)) for k, v in sig.items()}, [str(u) for u in used]


def cmd_train_real(iters, only=None):
    for fold in CF.folds():
        if only and fold.index != only:
            continue
        pairs, singles, sig, used = fold_dev_data(fold)
        (MOD / f"fold{fold.index}_dev.json").write_text(json.dumps({"sigma_hat_nm": sig, "training_files": used}, indent=1))
        log(f"fold {fold.index}: {len(pairs)} pairs, sigma_hat {sig}")
        train_set(pairs, singles, f"fold{fold.index}", iters)


def cmd_train_t6(iters):
    fold = CF.folds()[2]
    pairs, singles, sig, used = fold_dev_data(fold)
    rows = []
    for n in (4, 8):
        name = f"t6_n{n}"
        if not (MOD / f"r4_{name}_0.pt").exists():
            net, h = N.train_n2n(pairs[:n], iters=iters, batch=16, seed=0, log=log); save([net], f"r4_{name}")
    for n, nets in ((4, load("r4_t6_n4")), (8, load("r4_t6_n8")), (12, load("r4_fold3")[:1])):
        losses = []
        for m, p in fold.held_out:
            for mod in ("SDM", "PFM"):
                f, b, fc, bc, c, gx = real_pair(m, p, mod)
                losses.append(float(np.mean((N.predict(nets, fc) - bc)[8:-8, 8:-8] ** 2)))
        rows.append(dict(n_training_pairs=n, heldout_n2n_mse_nm2=float(np.mean(losses))))
    pd.DataFrame(rows).to_csv(OUT / "recon_real" / "t6_data_sufficiency_fold3.csv", index=False)
    print(pd.DataFrame(rows))


def cmd_eval_syn(block):
    nets4, nets3 = load("r4_syn"), load("r3_syn")
    sig = json.loads((MOD / "sigma_hat_synthetic_development.json").read_text())["sigma_hat_nm"]
    rows = []; d = OUT / "recon_syn" / block; d.mkdir(parents=True, exist_ok=True)
    for e in syn_entries(block):
        f, b, z = syn_pair(block, e)
        ref, gt = z["reference"].astype(float), z["labels"]
        out, t, info = recon_all(f, b, nets4, nets3, sig)
        np.savez_compressed(d / Path(e["file"]).name, **{k: v.astype(np.float32) for k, v in out.items() if k != "R0"})
        for k, rec in out.items():
            s = M.reconstruction_scores(rec[8:-8, 8:-8], ref[8:-8, 8:-8])
            s["boundary_recovery_f_tol2"] = M.boundary_f(S.s0_v0(rec), gt, 2)["f"]
            rows.append(dict(block=block, file=e["file"], seed=e["seed"], level=e["level"], method=k, runtime_s=t[k],
                             gate_fraction=info["gate_fraction"] if k == "R5" else np.nan, **s))
    (d / "MANIFEST.json").write_text(json.dumps({"label": LABEL, "source_block": block, "methods": ["R1", "R2", "R3", "R4", "R5"],
                                                 "models": ["r4_syn_0 (synthetic development seeds)", "r3_syn_0"], "sigma_hat_nm": sig}, indent=1))
    df = pd.DataFrame(rows); df.to_csv(OUT / "recon_syn" / f"scores_{block}.csv", index=False)
    print(df.groupby("method")[["psnr_db", "ssim", "spectral_band_power_ratio", "gradient_magnitude_correlation", "boundary_recovery_f_tol2"]].mean().round(3))


def corr_reg(a, b_, sh):
    """Correlation of SDM vs PFM reconstructions after the integer PFM->SDM shift, on the non-wrapped overlap (sigma 1 smoothing)."""
    sy, sx = sh
    bb = np.roll(b_, (sy, sx), axis=(0, 1))
    ys = slice(12 + max(sy, 0), 256 - 12 + min(sy, 0)); xs = slice(12 + max(sx, 0), 256 - 12 + min(sx, 0))
    return float(np.corrcoef(gaussian_filter(a, 1)[ys, xs].ravel(), gaussian_filter(bb, 1)[ys, xs].ravel())[0, 1]), (ys, xs)


def cmd_eval_real():
    cross = pd.read_csv(ROOT / "docs" / "phase4_diagnostics_r2" / "p4_cross_acquisition_registration.csv")
    rows, cons = [], []
    base = OUT / "recon_real"
    for fold in CF.folds():
        nets4, nets3 = load(f"r4_fold{fold.index}"), load(f"r3_fold{fold.index}")
        sig = json.loads((MOD / f"fold{fold.index}_dev.json").read_text())["sigma_hat_nm"]
        trained_on = set(map(tuple, [CF.field_of(u) for u in json.loads((MOD / f"fold{fold.index}_dev.json").read_text())["training_files"]]))
        assert not trained_on & set(fold.held_out), "leakage"
        for m, p in fold.held_out:
            recs = {}
            for mod in ("SDM", "PFM"):
                f, b, fc, bc, c, gx = real_pair(m, p, mod)
                out, t, info = recon_all(f, b, nets4, nets3, sig[mod])
                recs[mod] = out
                d = base / f"fold{fold.index}" / f"{m}_{p.replace(' ', '')}_{mod}"; d.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(d / "reconstructions_nm.npz", **{k: v.astype(np.float32) for k, v in out.items() if k != "R0"})
                (d / "MANIFEST.json").write_text(json.dumps({"label": LABEL, "fold": fold.index, "field": [m, p], "modality": mod,
                    "source_sha256": {dd: __import__("hashlib").sha256(D.path(m, p, mod, "Z", dd).read_bytes()).hexdigest() for dd in ("Forward", "Backward")},
                    "models": [f"r4_fold{fold.index}_0", f"r3_fold{fold.index}_0"], "sigma_hat_nm": sig[mod], "R0": "Forward measured (not stored)"}, indent=1))
                v0_r0 = S.s0_v0(out["R0"])
                # unfused predictors of the held-out Backward scan from Forward only
                pred = {"R0": fc, "R1": R.r1_row_median(fc), "R3": N.predict(nets3, fc), "R4": N.predict(nets4, fc)}
                n2n = {k: float(np.mean((v - bc)[8:-8, 8:-8] ** 2)) for k, v in pred.items()}
                for k, rec in out.items():
                    lab = S.s0_v0(rec)
                    rows.append(dict(fold=fold.index, material=m, position=p, modality=mod, method=k, runtime_s=t[k],
                                     n2n_mse_pred_backward_nm2=n2n.get(k, np.nan),
                                     invented_ridge_fraction=invented_fraction(rec, f, b),
                                     feature_change_boundary_iou_v0=M.boundary_iou(v0_r0, lab),
                                     band_power_ratio_vs_R0=M.band_power(rec) / M.band_power(out["R0"]),
                                     gate_fraction=info["gate_fraction"] if k == "R5" else np.nan, lag_c_px=info["lag_c_px"]))
                if True:   # R3 single-scan FB consistency
                    r3b = N.predict(nets3, b)
                    rows[-3]["fb_corr_single_scan"] = float(np.corrcoef(gaussian_filter(out["R3"], 1).ravel(), gaussian_filter(r3b, 1).ravel())[0, 1])
            row = cross[(cross.material == m) & (cross.position == p)].iloc[0]
            sh = (int(round(row.shift_mean_dy)), int(round(row.shift_mean_dx)))
            for k in recs["SDM"]:
                c_, (ys, xs) = corr_reg(recs["SDM"][k], recs["PFM"][k], sh)
                ls, lp = S.s0_v0(recs["SDM"][k]), np.roll(S.s0_v0(recs["PFM"][k]), sh, axis=(0, 1))
                dlt, raw, ref = M.iou_minus_chance(M.boundaries(ls)[ys, xs], M.boundaries(lp)[ys, xs])
                cons.append(dict(fold=fold.index, material=m, position=p, method=k, sdm_pfm_corr_sigma1=c_, v0_boundary_iou_minus_chance=dlt))
            log(f"fold {fold.index} {m} {p} done")
    pd.DataFrame(rows).to_csv(base / "scores_real_heldout.csv", index=False)
    pd.DataFrame(cons).to_csv(base / "sdm_pfm_consistency_heldout.csv", index=False)
    (base / "MANIFEST.json").write_text(json.dumps({"label": LABEL, "note": "per-field folders; each produced by models trained without that field"}, indent=1))
    print(pd.DataFrame(rows).groupby("method").mean(numeric_only=True).round(4).T)
    print(pd.DataFrame(cons).groupby("method").mean(numeric_only=True).round(4))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("block", nargs="?"); ap.add_argument("--iters", type=int, default=800); ap.add_argument("--fold", type=int)
    a = ap.parse_args()
    {"train-syn": lambda: cmd_train_syn(a.iters), "train-real": lambda: cmd_train_real(a.iters, a.fold), "train-t6": lambda: cmd_train_t6(a.iters),
     "eval-syn": lambda: cmd_eval_syn(a.block), "eval-real": cmd_eval_real}[a.cmd]()
    print("peak RSS MB", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss // 1024)
