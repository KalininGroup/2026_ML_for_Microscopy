"""Phase 4 real-scan diagnostics (descriptive only; no segmentation method is scored; no parameter is tuned from them).
Read-only on the data. Writes NEW CSVs into the output folder (refuses to overwrite).
Per field (material, position) and modality: Forward/Backward registration and lag, T1 zero-mean, T2 gradient correlations,
T5 neighbour correlations along the fast (x) and slow (y) axes, row streaks, signal repeatability, other-channel noise ratios.
Cross-acquisition (T3): SDM-vs-PFM topography agreement vs within-acquisition Forward-Backward agreement, and registration-shift uncertainty.
Per fold: sigma_hat from DEVELOPMENT fields only, reliability gated fraction (z>3) in development and held-out fields.
Usage: python scripts/real_scan_diagnostics.py <new_output_dir>
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter, shift as nd_shift
from skimage.registration import phase_cross_correlation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation import crossfit as CF  # noqa: E402
from src.smartscan_io import read_smartscan  # noqa: E402

DATA = ROOT.parents[1] / "2026_SKKU_Hackathon" / "organizer_upload_f4c949c"
CH = {"SDM": ["Z Height", "Aux4 In", "Aux5 In"], "PFM": ["Z Height", "Aux2 In", "Aux3 In"]}
Z = "Z Height"
C = slice(4, -4)
corr = lambda u, v: float(np.corrcoef(np.ravel(u), np.ravel(v))[0, 1])


def load(m, p, mod, ch, d):
    return read_smartscan(next((DATA / m / p / mod).glob(f"*{ch}_{d}_*.tiff"))).values


def register(a, b):
    sh, _, _ = phase_cross_correlation(a - a.mean(), b - b.mean(), upsample_factor=20)
    return sh


def fb_pair(m, p, mod, ch):
    a, b = load(m, p, mod, ch, "Forward"), load(m, p, mod, ch, "Backward")
    sh = register(a, b)
    return a, nd_shift(b, sh, order=1, mode="nearest"), sh


def topo_diag(m, p, mod):
    a, b, sh = fb_pair(m, p, mod, Z)
    a, b = a[C, C] * 1000.0, b[C, C] * 1000.0                  # nm
    mean, diff = (a + b) / 2, a - b
    sm = gaussian_filter(mean, 1.0)
    gx, gy = np.gradient(sm, axis=1), np.gradient(sm, axis=0)
    c = float(np.sum(diff * gx) / np.sum(gx * gx))
    resid = diff - c * gx
    r2 = resid - gaussian_filter(resid, 6)
    hp = lambda im: (im - gaussian_filter(im, 3)).mean(axis=1)
    return dict(modality=mod, material=m, position=p, reg_dy=sh[0], reg_dx=sh[1], T1_mean_diff_nm=float(diff.mean()),
                diff_std_nm=float(diff.std()), lag_coeff_px=c, T2_r_diff_gx=corr(diff, gx), T2_r_diff_gy=corr(diff, gy),
                resid_std_nm=float(resid.std()), noise_sigma_nm=float(resid.std() / np.sqrt(2)),
                T5_fast_axis_neighbour_corr=corr(r2[:, :-1], r2[:, 1:]), T5_slow_axis_neighbour_corr=corr(r2[:-1], r2[1:]),
                streak_sigma_nm=float((hp(a).std() + hp(b).std()) / 2), signal_std_nm=float(mean.std()),
                FB_signal_corr_sigma1=corr(gaussian_filter(a, 1), gaussian_filter(b, 1)),
                reliability_gradient_c=c), (a, b, c, gx)


def other_channels(m, p, mod):
    rows = []
    for ch in CH[mod][1:]:
        a, b, sh = fb_pair(m, p, mod, ch)
        a, b = a[C, C], b[C, C]
        mean, diff = (a + b) / 2, a - b
        rows.append(dict(modality=mod, channel=ch, material=m, position=p, resid_std_over_signal_std=float(diff.std() / np.sqrt(2) / mean.std()),
                         fast_axis_neighbour_corr=corr((diff - gaussian_filter(diff, 6))[:, :-1], (diff - gaussian_filter(diff, 6))[:, 1:])))
    return rows


def main(out: Path):
    out.mkdir(parents=True, exist_ok=False)
    topo, others, cross, store = [], [], [], {}
    for m in CF.MATERIALS:
        for p in CF.POSITIONS:
            for mod in ("SDM", "PFM"):
                row, arrs = topo_diag(m, p, mod)
                topo.append(row); store[(m, p, mod)] = arrs
                others += other_channels(m, p, mod)
            # cross-acquisition: SDM vs PFM topography; shifts estimated from Forward, Backward and mean images
            sf = register(load(m, p, "SDM", Z, "Forward"), load(m, p, "PFM", Z, "Forward"))
            sb = register(load(m, p, "SDM", Z, "Backward"), load(m, p, "PFM", Z, "Backward"))
            mean_s = (load(m, p, "SDM", Z, "Forward") + load(m, p, "SDM", Z, "Backward")) / 2
            mean_p = (load(m, p, "PFM", Z, "Forward") + load(m, p, "PFM", Z, "Backward")) / 2
            sm_ = register(mean_s, mean_p)
            ish = np.round(sm_).astype(int)
            # SDM mean image registered to PFM by the integer shift (rolled crop, margin 8 px)
            reg = np.roll(mean_p, tuple(ish), axis=(0, 1))                                  # PFM aligned to SDM grid
            sy, sx = int(ish[0]), int(ish[1])
            ys = slice(12 + max(sy, 0), 256 - 12 + min(sy, 0)); xs = slice(12 + max(sx, 0), 256 - 12 + min(sx, 0))   # exclude rolled-in (wrapped) rows/cols
            reg_s = gaussian_filter(mean_s, 1.0)[ys, xs]
            reg_p = gaussian_filter(reg, 1.0)[ys, xs]
            fb = {mod: row["FB_signal_corr_sigma1"] for mod in ("SDM", "PFM") for row in topo if row["material"] == m and row["position"] == p and row["modality"] == mod}
            cross.append(dict(material=m, position=p, shift_forward_dy=sf[0], shift_forward_dx=sf[1], shift_backward_dy=sb[0], shift_backward_dx=sb[1],
                              shift_mean_dy=sm_[0], shift_mean_dx=sm_[1], shift_FB_disagreement_px=float(np.hypot(*(sf - sb))),
                              SDM_PFM_topography_corr_sigma1=corr(reg_s, reg_p), SDM_FB_corr_sigma1=fb["SDM"], PFM_FB_corr_sigma1=fb["PFM"],
                              T3_ratio_cross_over_min_within=corr(reg_s, reg_p) / min(fb["SDM"], fb["PFM"])))
    pd.DataFrame(topo).round(4).to_csv(out / "p4_topography_diagnostics_by_field.csv", index=False)
    pd.DataFrame(others).round(4).to_csv(out / "p4_other_channel_noise_by_field.csv", index=False)
    pd.DataFrame(cross).round(4).to_csv(out / "p4_cross_acquisition_registration.csv", index=False)
    # fold-level: sigma_hat from development fields only; reliability gated fraction z>3; held-out compared to development range
    T = pd.DataFrame(topo)
    frows = []
    for f in CF.folds():
        dev = set(f.development); held = set(f.held_out)
        for mod in ("SDM", "PFM"):
            sub = T[T.modality == mod]
            isdev = sub.apply(lambda r: (r.material, r.position) in dev, axis=1)
            d = sub[isdev]
            sigma_hat, c_med = float(d.noise_sigma_nm.median()), float(d.lag_coeff_px.median())
            for _, r in sub.iterrows():
                role = "development" if (r.material, r.position) in dev else "held_out"
                a, b, c, gx = store[(r.material, r.position, mod)]
                z = np.abs(a - b - c * gx) / (np.sqrt(2) * sigma_hat)
                inrange = {k: bool(d[k].min() <= r[k] <= d[k].max()) for k in ("noise_sigma_nm", "lag_coeff_px", "T5_fast_axis_neighbour_corr")}
                frows.append(dict(fold=f.index, role=role, modality=mod, material=r.material, position=r.position,
                                  sigma_hat_dev_median_nm=sigma_hat, field_noise_sigma_nm=r.noise_sigma_nm,
                                  reliability_z_gt3_fraction=float((z > 3).mean()),
                                  dev_range_noise=f"{d.noise_sigma_nm.min():.3f}-{d.noise_sigma_nm.max():.3f}",
                                  **{f"in_dev_range_{k}": v for k, v in inrange.items()}))
    pd.DataFrame(frows).round(4).to_csv(out / "p4_fold_reliability_and_range_check.csv", index=False)
    print("done:", *[p.name for p in sorted(out.iterdir())], sep="\n  ")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
