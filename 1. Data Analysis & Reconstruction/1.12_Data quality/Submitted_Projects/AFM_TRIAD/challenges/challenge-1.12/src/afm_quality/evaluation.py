"""Cohort assessment, controlled-corruption evaluation and summary tables.

Single-pass design: each NHF file is loaded exactly once.  The clean pair is
assessed, the Forward/Backward orientation is audited, and every controlled
corruption is generated in memory from the plane-detrended pair and scored.
Raw NHF files are only ever read; nothing is written outside the results
directory requested by the caller.
"""
from __future__ import annotations

import json
import math
import pathlib
import time
from typing import Any, Callable, Iterable

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from skimage.metrics import structural_similarity as sk_ssim

from .baselines import BASELINES, METRIC_ORDER, baseline_table
from .config import list_nhf_files, load_calibration, load_corruption_config, load_scoring_config, save_json
from .corruptions import corrupt_pair, corruption_seed
from .engine import assess_pair, load_nhf_pair
from .features import compute_features, prepare_pair
from .preprocessing import bandpass, pearson_ncc, plane_detrend, trim_margin

CORRUPTION_ORDER = ["noise", "row_offsets", "row_gain", "spikes_density",
                    "spikes_amplitude", "blur", "shared_stripe"]
DIAGNOSTIC_CORRUPTIONS = {"shared_stripe"}

FEATURE_COLUMNS = [
    "genuine_detail_nm", "coh_mid_nm", "coh_coarse_nm", "noise_sigma_nm",
    "row_offset_excess_nm", "col_offset_excess_nm", "spike_fraction", "ncc_mid",
    "ncc_coarse", "ncc_full_detrended", "rms_T_mid_nm", "rms_H_mid_nm",
    "rms_T_coarse_nm", "rms_H_coarse_nm", "row_offset_total_nm", "col_offset_total_nm",
    "n_spike_pixels", "max_abs_h_sigma", "row_mean_T_std_nm", "col_mean_T_std_nm",
    "Rq_T_nm", "Rq_F_nm", "lapvar_T_nm2", "brenner_T_nm2", "snr_Rq",
]

DISTORTION_COLUMNS = ["rmse_T_nm", "corr_T", "ssim_full", "ssim_mid",
                      "midband_rms_ratio", "midband_corr"]


# --------------------------------------------------------------------------- #
# orientation audit
# --------------------------------------------------------------------------- #
def orientation_audit(forward_nm: np.ndarray, backward_nm: np.ndarray,
                      margin: int = 12, band: tuple[float, float] = (1.0, 4.0)) -> dict[str, Any]:
    """Empirically test which geometric relation aligns Forward and Backward.

    Raw topographic channels share the scanner tilt, which can inflate the
    correlation of mis-oriented pairs (a plane is symmetric under most
    reflections).  We therefore (i) remove a plane from each direction first
    and (ii) also compare band-passed fields, where only real structure aligns.
    """
    Fd = plane_detrend(forward_nm)
    Bd = plane_detrend(backward_nm)
    variants = {
        "same": lambda a: a,
        "flip_rows": lambda a: a[::-1, :],
        "flip_cols": lambda a: a[:, ::-1],
        "flip_both": lambda a: a[::-1, ::-1],
        "transpose": lambda a: a.T,
    }
    Fb = bandpass(Fd, band[0], band[1])
    Ft = trim_margin(Fd, margin)
    out: dict[str, Any] = {}
    for name, fn in variants.items():
        try:
            Bv = fn(Bd)
            if Bv.shape != Fd.shape:
                out[f"corr_detrended_{name}"] = float("nan")
                out[f"ncc_mid_{name}"] = float("nan")
                continue
            out[f"corr_detrended_{name}"] = pearson_ncc(Ft, trim_margin(Bv, margin))
            a = trim_margin(Fb, margin)
            b = trim_margin(bandpass(Bv, band[0], band[1]), margin)
            out[f"ncc_mid_{name}"] = pearson_ncc(a, b)
        except Exception:
            out[f"corr_detrended_{name}"] = float("nan")
            out[f"ncc_mid_{name}"] = float("nan")
    valid = {k: v for k, v in out.items() if k.startswith("ncc_mid_") and np.isfinite(v)}
    out["best_orientation_by_band"] = max(valid, key=valid.get).replace("ncc_mid_", "") if valid else ""
    valid_full = {k: v for k, v in out.items() if k.startswith("corr_detrended_") and np.isfinite(v)}
    out["best_orientation_by_detrended"] = (
        max(valid_full, key=valid_full.get).replace("corr_detrended_", "") if valid_full else "")
    return out


# --------------------------------------------------------------------------- #
# independent distortion / detail-retention metrics (relative to the clean scan)
# --------------------------------------------------------------------------- #
def distortion_reference(T_ref: np.ndarray, margin: int = 12,
                          band: tuple[float, float] = (1.0, 4.0)) -> dict[str, Any]:
    """Pre-compute clean-reference arrays and SSIM data ranges once per file."""
    tr = trim_margin(T_ref, margin)
    br = trim_margin(bandpass(T_ref, band[0], band[1]), margin)
    dr_full = max(float(np.percentile(tr, 99.5) - np.percentile(tr, 0.5)), 1e-9)
    dr_mid = max(float(np.percentile(br, 99.5) - np.percentile(br, 0.5)), 1e-9)
    return {"tr": tr, "br": br, "dr_full": dr_full, "dr_mid": dr_mid,
            "rb": float(br.std()), "margin": margin, "band": band}


def distortion_metrics(T_ref: np.ndarray, T_cor: np.ndarray, margin: int = 12,
                       band: tuple[float, float] = (1.0, 4.0),
                       ref_cache: dict[str, Any] | None = None,
                       compute_ssim: bool = True) -> dict[str, float]:
    """Reference-based distortion metrics of corrupted ``T`` against clean ``T``.

    * ``rmse_T_nm``        RMSE against the clean trace-retrace average (nm)
    * ``corr_T``           Pearson correlation with clean T
    * ``ssim_full``        SSIM on the trimmed full-band topography (if requested)
    * ``ssim_mid``         SSIM on the mid band-pass, the scored detail band
    * ``midband_rms_ratio`` RMS of corrupted mid band / clean mid band
    * ``midband_corr``     correlation of corrupted and clean mid band
    """
    cache = ref_cache if ref_cache is not None else distortion_reference(T_ref, margin, band)
    tr, br = cache["tr"], cache["br"]
    tc = trim_margin(T_cor, margin)
    rmse = float(np.sqrt(np.mean((tc - tr) ** 2)))
    corr = pearson_ncc(tc, tr)
    bc = trim_margin(bandpass(T_cor, band[0], band[1]), margin)
    if compute_ssim:
        ssim_full = float(sk_ssim(tr, tc, data_range=cache["dr_full"]))
        ssim_mid = float(sk_ssim(br, bc, data_range=cache["dr_mid"]))
    else:
        ssim_full = float("nan")
        ssim_mid = float("nan")
    rb = cache["rb"]
    mid_ratio = float(bc.std() / rb) if rb > 0 else 0.0
    mid_corr = pearson_ncc(bc, br)
    return {
        "rmse_T_nm": rmse, "corr_T": corr, "ssim_full": ssim_full, "ssim_mid": ssim_mid,
        "midband_rms_ratio": mid_ratio, "midband_corr": mid_corr,
    }


# --------------------------------------------------------------------------- #
# row builders
# --------------------------------------------------------------------------- #
def _flatten_result(res: dict[str, Any]) -> dict[str, Any]:
    row: dict[str, Any] = {"score": float(res["score"])}
    for k in ("detail", "noise", "line", "consistency"):
        row["sub_" + k] = float(res["subscores"][k])
    for k in FEATURE_COLUMNS:
        if k in res["features"]:
            row[k] = res["features"][k]
    for k, v in res["baselines"].items():
        row[k] = float(v)
    row["warnings"] = ";".join(res["warnings"])
    return row


def _real_row(file: str, path: pathlib.Path, res: dict[str, Any], rq_index: int | None = None) -> dict[str, Any]:
    row: dict[str, Any] = {
        "file": path.name,
        "session": path.name.split("_")[0],
        "file_index": int(rq_index) if rq_index is not None else -1,
    }
    row.update(_flatten_result(res))
    meta = res.get("meta", {})
    for k in ("created", "item_name", "probe_model", "probe_k", "setpoint",
              "wavemode_amplitude", "resonance_frequency", "scan_line_rate",
              "scan_direction", "rect_axis_range", "raw_unit"):
        if k in meta:
            val = meta[k]
            if isinstance(val, (list, tuple)):
                val = json.dumps(val)
            row["meta_" + k] = val
    return row


def _corr_row(file: str, session: str, file_index: int, corruption: str, level: float,
              level_index: int, level_name: str, seed: int | None,
              res: dict[str, Any], dist: dict[str, float], info: dict[str, Any],
              rq_ref: float, is_diagnostic: bool = False) -> dict[str, Any]:
    row: dict[str, Any] = {
        "file": file, "session": session, "file_index": int(file_index),
        "corruption": corruption, "level": float(level), "level_index": int(level_index),
        "level_name": level_name, "seed": (int(seed) if seed is not None else ""),
        "rq_ref_nm": float(rq_ref), "is_diagnostic": bool(is_diagnostic),
    }
    row.update(_flatten_result(res))
    for k in DISTORTION_COLUMNS:
        row[k] = float(dist[k])
    # keep a few corruption-specific parameters for provenance
    for k in ("alpha", "beta", "gamma", "density", "amplitude_rq", "sigma_px",
              "n_spikes", "added_sigma_per_direction_nm", "row_offset_sigma_per_direction_nm",
              "spike_amplitude_nm"):
        if k in info:
            row["param_" + k] = info[k]
    return row


# --------------------------------------------------------------------------- #
# single-pass cohort + corruption runner
# --------------------------------------------------------------------------- #
def run_cohort_and_corruptions(
    data_dir: str | pathlib.Path,
    cfg: dict[str, Any],
    cal: dict[str, Any],
    corr_cfg: dict[str, Any],
    results_dir: str | pathlib.Path,
    families: Iterable[str] | None = None,
    max_files: int | None = None,
    file_indices: list[int] | None = None,
    save: bool = True,
    log: Callable[[str], None] | None = print,
) -> dict[str, pd.DataFrame]:
    """Load each real scan once, assess it, audit orientation and run corruptions."""
    data_dir = pathlib.Path(data_dir)
    files = list_nhf_files(data_dir)
    if file_indices is not None:
        files = [files[i] for i in file_indices]
    elif max_files is not None and max_files < len(files):
        picks = np.linspace(0, len(files) - 1, max_files).round().astype(int)
        files = [files[i] for i in picks]
    fams = [f for f in CORRUPTION_ORDER if (families is None or f in families) and f in corr_cfg]
    margin = int(cfg["trim_margin_px"])
    base_seed = int(corr_cfg.get("base_seed", 20261117))

    real_rows: list[dict[str, Any]] = []
    orient_rows: list[dict[str, Any]] = []
    corr_rows: list[dict[str, Any]] = []
    t_start = time.time()
    for fi, path in enumerate(files):
        t0 = time.time()
        F, B, meta = load_nhf_pair(path)
        session = path.name.split("_")[0]
        clean_res = assess_pair(F, B, config=cfg, calibration=cal, meta=meta)
        real_rows.append(_real_row(path.name, path, clean_res, rq_index=fi))
        oa = orientation_audit(F, B, margin=margin)
        oa_row = {"file": path.name, "session": session, "file_index": fi}
        oa_row.update(oa)
        orient_rows.append(oa_row)

        Fd = plane_detrend(F)
        Bd = plane_detrend(B)
        T_ref = 0.5 * (Fd + Bd)
        ref_cache = distortion_reference(T_ref, margin=margin)
        rq_ref = float(clean_res["features"]["Rq_T_nm"])

        for fam in fams:
            spec = corr_cfg[fam]
            kind_code = int(spec["kind_code"])
            fixed = dict(spec.get("fixed", {}))
            for li, level in enumerate(spec["levels"]):
                seed = corruption_seed(base_seed, fi, kind_code, li)
                Fc, Bc, info = corrupt_pair(Fd, Bd, fam, float(level), rq_ref,
                                            seed=seed, **fixed)
                res = assess_pair(Fc, Bc, config=cfg, calibration=cal,
                                  meta={"source": path.name, "corruption": fam})
                T_cor = 0.5 * (Fc + Bc)
                # Full SSIM is only needed for the smoothing / detail-retention
                # experiment (expensive); other families keep the cheap metrics.
                dist = distortion_metrics(T_ref, T_cor, margin=margin, ref_cache=ref_cache,
                                          compute_ssim=(fam in ("blur", "shared_stripe")))
                corr_rows.append(_corr_row(
                    path.name, session, fi, fam, float(level), li,
                    str(spec.get("level_name", "")), seed, res, dist, info,
                    rq_ref, is_diagnostic=(fam in DIAGNOSTIC_CORRUPTIONS),
                ))
        if log is not None:
            log(f"[{fi + 1:2d}/{len(files)}] {path.name}: Q={clean_res['score']:.1f} "
                f"(file {time.time() - t0:.1f}s, elapsed {time.time() - t_start:.0f}s)")

    real_df = pd.DataFrame(real_rows)
    orient_df = pd.DataFrame(orient_rows)
    corr_df = pd.DataFrame(corr_rows)
    if save:
        rd = pathlib.Path(results_dir)
        rd.mkdir(parents=True, exist_ok=True)
        real_df.to_csv(rd / "real_scores.csv", index=False)
        orient_df.to_csv(rd / "orientation_audit.csv", index=False)
        if len(corr_df):
            corr_df.to_csv(rd / "corruption_runs.csv", index=False)
    return {"real": real_df, "orientation": orient_df, "corruptions": corr_df}


def calibrate_cohort(data_dir: str | pathlib.Path, cfg: dict[str, Any],
                     out_path: str | pathlib.Path,
                     log: Callable[[str], None] | None = print) -> dict[str, Any]:
    """Compute calibration constants from the clean real cohort and save JSON."""
    from .scoring import calibrate_from_features

    files = list_nhf_files(data_dir)
    margin = int(cfg["trim_margin_px"])
    rows = []
    t0 = time.time()
    for i, path in enumerate(files):
        F, B, meta = load_nhf_pair(path)
        prep = prepare_pair(F, B, margin=margin)
        feat = compute_features(prep, cfg)
        feat["file"] = path.name
        rows.append(feat)
        if log is not None:
            log(f"[calibrate {i + 1:2d}/{len(files)}] {path.name} ({time.time() - t0:.0f}s)")
    df = pd.DataFrame(rows)
    cal = calibrate_from_features(df, cfg, [p.name for p in files])
    save_json(cal, out_path)
    return cal


# --------------------------------------------------------------------------- #
# summaries
# --------------------------------------------------------------------------- #
def _ordered_levels(corr_df: pd.DataFrame, corruption: str) -> list[float]:
    sub = corr_df[corr_df["corruption"] == corruption]
    if not len(sub):
        return []
    return list(pd.Series(sub["level"].values).drop_duplicates().sort_values().values)


def build_summaries(real_df: pd.DataFrame, orient_df: pd.DataFrame,
                    corr_df: pd.DataFrame, cal: dict[str, Any], cfg: dict[str, Any],
                    corr_cfg: dict[str, Any], results_dir: str | pathlib.Path,
                    run_info: dict[str, Any] | None = None) -> dict[str, Any]:
    """Derive all evaluation tables, cases and headline numbers; save CSV/JSON."""
    rd = pathlib.Path(results_dir)
    rd.mkdir(parents=True, exist_ok=True)
    real_df = real_df.copy()
    corr_df = corr_df.copy()

    # ---- feature summary across the 40 real scans -----------------------------
    num_cols = ["score", "sub_detail", "sub_noise", "sub_line", "sub_consistency"] + \
               [c for c in FEATURE_COLUMNS if c in real_df.columns] + \
               ["raw_" + m for m in METRIC_ORDER if m != "Proposed_Q"]
    stat_rows = []
    for col in num_cols:
        s = real_df[col].astype(float)
        stat_rows.append({
            "feature": col, "n": int(s.notna().sum()), "mean": float(s.mean()),
            "std": float(s.std()), "min": float(s.min()),
            "p05": float(s.quantile(0.05)), "p25": float(s.quantile(0.25)),
            "median": float(s.median()), "p75": float(s.quantile(0.75)),
            "p95": float(s.quantile(0.95)), "max": float(s.max()),
        })
    feature_summary = pd.DataFrame(stat_rows)
    feature_summary.to_csv(rd / "feature_summary.csv", index=False)

    # ---- session summary -------------------------------------------------------
    sess_rows = []
    for sess in ["Albert", "Bob", "Clara", "Diana"]:
        sub = real_df[real_df["session"] == sess]
        if not len(sub):
            continue
        r = {"session": sess, "n": int(len(sub))}
        for col in ["score", "sub_detail", "sub_noise", "sub_line", "sub_consistency",
                    "noise_sigma_nm", "coh_mid_nm", "coh_coarse_nm", "row_offset_excess_nm",
                    "col_offset_excess_nm", "ncc_mid", "Rq_T_nm", "snr_Rq",
                    "lapvar_T_nm2", "brenner_T_nm2"]:
            r[col + "_median"] = float(sub[col].median())
            r[col + "_min"] = float(sub[col].min())
            r[col + "_max"] = float(sub[col].max())
        sess_rows.append(r)
    session_summary = pd.DataFrame(sess_rows)
    session_summary.to_csv(rd / "session_summary.csv", index=False)

    # ---- orientation summary ---------------------------------------------------
    orient_summary = {
        "n_files": int(len(orient_df)),
        "best_by_band_counts": orient_df["best_orientation_by_band"].value_counts().to_dict(),
        "best_by_detrended_counts": orient_df["best_orientation_by_detrended"].value_counts().to_dict(),
        "median_ncc_mid_same": float(orient_df["ncc_mid_same"].median()),
        "median_ncc_mid_flip_rows": float(orient_df["ncc_mid_flip_rows"].median()),
        "median_ncc_mid_flip_cols": float(orient_df["ncc_mid_flip_cols"].median()),
        "median_ncc_mid_flip_both": float(orient_df["ncc_mid_flip_both"].median()),
        "min_ncc_mid_same": float(orient_df["ncc_mid_same"].min()),
        "max_ncc_mid_same": float(orient_df["ncc_mid_same"].max()),
    }

    if not len(corr_df):
        summary = {"n_real": int(len(real_df)), "orientation": orient_summary}
        save_json(summary, rd / "summary.json")
        return summary

    # ---- corruption summary (proposed Q + sub-scores) --------------------------
    clean_score = real_df.set_index("file")["score"].astype(float)
    clean_subs = {k: real_df.set_index("file")["sub_" + k].astype(float)
                  for k in ("detail", "noise", "line", "consistency")}
    rows = []
    for corruption in CORRUPTION_ORDER:
        sub_c = corr_df[corr_df["corruption"] == corruption]
        if not len(sub_c):
            continue
        for level in _ordered_levels(corr_df, corruption):
            lv = sub_c[sub_c["level"] == level]
            base = clean_score.reindex(lv["file"].values).values
            q = lv["score"].astype(float).values
            r: dict[str, Any] = {
                "corruption": corruption, "level": float(level), "level_index": int(lv["level_index"].iloc[0]),
                "level_name": lv["level_name"].iloc[0], "is_diagnostic": bool(lv["is_diagnostic"].iloc[0]),
                "n": int(len(lv)), "score_median": float(np.median(q)),
                "score_mean": float(np.mean(q)), "score_std": float(np.std(q, ddof=1)) if len(q) > 1 else 0.0,
                "score_p05": float(np.percentile(q, 5)), "score_p25": float(np.percentile(q, 25)),
                "score_p75": float(np.percentile(q, 75)), "score_p95": float(np.percentile(q, 95)),
                "score_min": float(np.min(q)), "score_max": float(np.max(q)),
                "delta_median": float(np.median(q - base)),
                "rel_delta_median_pct": float(np.median(100.0 * (q - base) / base)),
                "frac_clean_gt_corrupted": float(np.mean(base > q)),
                "frac_drop_gt_10pct": float(np.mean(q < 0.9 * base)),
            }
            for k in ("detail", "noise", "line", "consistency"):
                v = lv["sub_" + k].astype(float).values
                r[f"sub_{k}_median"] = float(np.median(v))
                r[f"sub_{k}_delta_median"] = float(np.median(v - clean_subs[k].reindex(lv["file"].values).values))
            rows.append(r)
    corruption_summary = pd.DataFrame(rows)
    corruption_summary.to_csv(rd / "corruption_summary.csv", index=False)

    # ---- per-session consistency ----------------------------------------------
    rows = []
    for corruption in CORRUPTION_ORDER:
        sub_c = corr_df[corr_df["corruption"] == corruption]
        if not len(sub_c):
            continue
        for level in _ordered_levels(corr_df, corruption):
            lv = sub_c[sub_c["level"] == level]
            for sess in ["Albert", "Bob", "Clara", "Diana"]:
                ss = lv[lv["session"] == sess]
                if not len(ss):
                    continue
                base = clean_score.reindex(ss["file"].values).values
                q = ss["score"].astype(float).values
                rows.append({
                    "corruption": corruption, "level": float(level), "session": sess,
                    "n": int(len(ss)), "score_median": float(np.median(q)),
                    "rel_delta_median_pct": float(np.median(100.0 * (q - base) / base)),
                    "frac_clean_gt_corrupted": float(np.mean(base > q)),
                })
    corruption_by_session = pd.DataFrame(rows)
    corruption_by_session.to_csv(rd / "corruption_summary_by_session.csv", index=False)

    # ---- baseline comparison per level ----------------------------------------
    oriented = {m: "oriented_" + m for m in METRIC_ORDER}
    rows = []
    for corruption in CORRUPTION_ORDER:
        sub_c = corr_df[corr_df["corruption"] == corruption]
        if not len(sub_c):
            continue
        for level in _ordered_levels(corr_df, corruption):
            lv = sub_c[sub_c["level"] == level]
            for metric in METRIC_ORDER:
                col = oriented[metric]
                base = real_df.set_index("file")[col].astype(float).reindex(lv["file"].values).values
                val = lv[col].astype(float).values
                rows.append({
                    "corruption": corruption, "level": float(level), "metric": metric,
                    "n": int(len(lv)), "oriented_median": float(np.median(val)),
                    "oriented_delta_median": float(np.median(val - base)),
                    "oriented_rel_delta_median_pct": float(np.median(100.0 * (val - base) / np.maximum(np.abs(base), 1e-12))),
                    "frac_clean_gt_corrupted": float(np.mean(base > val)),
                    "is_diagnostic": bool(lv["is_diagnostic"].iloc[0]),
                })
    metric_summary = pd.DataFrame(rows)
    metric_summary.to_csv(rd / "corruption_metric_summary.csv", index=False)

    # ---- severity rank correlation per image ----------------------------------
    rows = []
    corr_sev_rows = []
    for corruption in CORRUPTION_ORDER:
        sub_c = corr_df[corr_df["corruption"] == corruption]
        if not len(sub_c):
            continue
        levels = _ordered_levels(corr_df, corruption)
        for metric in METRIC_ORDER:
            col = oriented[metric]
            per_file = []
            for file in real_df["file"].values:
                sess = real_df.loc[real_df["file"] == file, "session"].iloc[0]
                base_val = float(real_df.loc[real_df["file"] == file, col].iloc[0])
                vals = [base_val]
                ok = True
                for level in levels:
                    hit = sub_c[(sub_c["file"] == file) & (sub_c["level"] == level)]
                    if not len(hit):
                        ok = False
                        break
                    vals.append(float(hit[col].iloc[0]))
                if not ok:
                    continue
                sev = [0.0] + [float(v) for v in levels]
                if np.allclose(vals, vals[0]):
                    rho = float("nan")
                else:
                    rho = float(spearmanr(sev, vals).statistic)
                per_file.append({"corruption": corruption, "metric": metric, "file": file,
                                 "session": sess, "rho": rho})
            if not per_file:
                continue
            pf = pd.DataFrame(per_file)
            corr_sev_rows.append(pf)
            valid = pf["rho"].dropna()
            if not len(valid):
                continue
            rows.append({
                "corruption": corruption, "metric": metric, "n_images": int(len(valid)),
                "median_rho": float(valid.median()), "mean_rho": float(valid.mean()),
                "p05_rho": float(valid.quantile(0.05)), "p95_rho": float(valid.quantile(0.95)),
                "frac_rho_negative": float((valid < 0).mean()),
                "frac_rho_le_minus_0_8": float((valid <= -0.8).mean()),
                "frac_rho_le_minus_0_95": float((valid <= -0.95).mean()),
            })
    severity_corr = pd.DataFrame(rows)
    severity_corr.to_csv(rd / "metric_severity_correlation.csv", index=False)
    if corr_sev_rows:
        pf_all = pd.concat(corr_sev_rows, ignore_index=True)
        pf_all.to_csv(rd / "metric_severity_correlation_per_image.csv", index=False)

    # ---- detail preservation table (clean + every blur level) ------------------
    blur_levels = _ordered_levels(corr_df, "blur")
    rows = []
    for _, r in real_df.iterrows():
        rows.append({
            "file": r["file"], "session": r["session"], "sigma_px": 0.0,
            "score": r["score"], "sub_detail": r["sub_detail"], "sub_noise": r["sub_noise"],
            "sub_line": r["sub_line"], "sub_consistency": r["sub_consistency"],
            "coh_mid_nm": r["coh_mid_nm"], "coh_coarse_nm": r["coh_coarse_nm"],
            "noise_sigma_nm": r["noise_sigma_nm"], "ncc_mid": r["ncc_mid"],
            "Rq_T_nm": r["Rq_T_nm"], "lapvar_T_nm2": r["lapvar_T_nm2"],
            "brenner_T_nm2": r["brenner_T_nm2"], "snr_Rq": r["snr_Rq"],
            "rmse_T_nm": 0.0, "corr_T": 1.0, "ssim_full": 1.0, "ssim_mid": 1.0,
            "midband_rms_ratio": 1.0, "midband_corr": 1.0,
            "oriented_Proposed_Q": r["score"],
            "oriented_Rq_smoothness": r["oriented_Rq_smoothness"],
            "oriented_SNR_Rq": r["oriented_SNR_Rq"],
            "oriented_Laplacian_variance": r["oriented_Laplacian_variance"],
            "oriented_Brenner_gradient": r["oriented_Brenner_gradient"],
        })
    if blur_levels:
        bsub = corr_df[corr_df["corruption"] == "blur"]
        for _, r in bsub.iterrows():
            rows.append({
                "file": r["file"], "session": r["session"], "sigma_px": r["level"],
                "score": r["score"], "sub_detail": r["sub_detail"], "sub_noise": r["sub_noise"],
                "sub_line": r["sub_line"], "sub_consistency": r["sub_consistency"],
                "coh_mid_nm": r["coh_mid_nm"], "coh_coarse_nm": r["coh_coarse_nm"],
                "noise_sigma_nm": r["noise_sigma_nm"], "ncc_mid": r["ncc_mid"],
                "Rq_T_nm": r["Rq_T_nm"], "lapvar_T_nm2": r["lapvar_T_nm2"],
                "brenner_T_nm2": r["brenner_T_nm2"], "snr_Rq": r["snr_Rq"],
                "rmse_T_nm": r["rmse_T_nm"], "corr_T": r["corr_T"], "ssim_full": r["ssim_full"],
                "ssim_mid": r["ssim_mid"], "midband_rms_ratio": r["midband_rms_ratio"],
                "midband_corr": r["midband_corr"],
                "oriented_Proposed_Q": r["oriented_Proposed_Q"],
                "oriented_Rq_smoothness": r["oriented_Rq_smoothness"],
                "oriented_SNR_Rq": r["oriented_SNR_Rq"],
                "oriented_Laplacian_variance": r["oriented_Laplacian_variance"],
                "oriented_Brenner_gradient": r["oriented_Brenner_gradient"],
            })
    detail_pres = pd.DataFrame(rows).sort_values(["file", "sigma_px"]).reset_index(drop=True)
    detail_pres.to_csv(rd / "detail_preservation.csv", index=False)

    # ---- headline numbers & cases ---------------------------------------------
    qstats = {k: float(real_df["score"].quantile(k)) for k in (0.0, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0)}
    summary: dict[str, Any] = {
        "n_real": int(len(real_df)),
        "calibration": {k: cal[k] for k in ("d50_mid_nm", "d50_coarse_nm", "noise50_nm", "row50_nm",
                                            "col50_nm", "ncc50", "p_ncc", "cohort_median_subscore_anchor")},
        "weights": cfg["weights"],
        "detail_scale_weights": cfg["detail_scale_weights"],
        "real_score": {
            "mean": float(real_df["score"].mean()), "std": float(real_df["score"].std()),
            "min": qstats[0.0], "p05": qstats[0.05], "p25": qstats[0.25], "median": qstats[0.5],
            "p75": qstats[0.75], "p95": qstats[0.95], "max": qstats[1.0],
        },
        "session_score_median": {r["session"]: float(r["score_median"]) for _, r in session_summary.iterrows()},
        "session_subscores_median": {
            r["session"]: {"detail": float(r["sub_detail_median"]), "noise": float(r["sub_noise_median"]),
                           "line": float(r["sub_line_median"]), "consistency": float(r["sub_consistency_median"])}
            for _, r in session_summary.iterrows()
        },
        "orientation": orient_summary,
        "blur": {},
        "corruptions": {},
        "baseline_severity": {},
    }
    for corruption in CORRUPTION_ORDER:
        if corruption in DIAGNOSTIC_CORRUPTIONS:
            continue
        cs = corruption_summary[corruption_summary["corruption"] == corruption]
        if not len(cs):
            continue
        summary["corruptions"][corruption] = {
            "levels": {f"{r['level']:.6g}": {
                "score_median": float(r["score_median"]), "score_p05": float(r["score_p05"]),
                "score_p95": float(r["score_p95"]), "rel_delta_median_pct": float(r["rel_delta_median_pct"]),
                "frac_clean_gt_corrupted": float(r["frac_clean_gt_corrupted"]),
                "delta_median": float(r["delta_median"]),
                "sub_detail_delta_median": float(r["sub_detail_delta_median"]),
                "sub_noise_delta_median": float(r["sub_noise_delta_median"]),
                "sub_line_delta_median": float(r["sub_line_delta_median"]),
                "sub_consistency_delta_median": float(r["sub_consistency_delta_median"]),
            } for _, r in cs.iterrows()},
            "min_level_frac_clean_gt": float(cs["frac_clean_gt_corrupted"].iloc[0]),
            "max_level_rel_delta_median_pct": float(cs["rel_delta_median_pct"].iloc[-1]),
            "max_level_frac_clean_gt": float(cs["frac_clean_gt_corrupted"].iloc[-1]),
        }
    # blur trajectory summary
    if blur_levels:
        bs = corruption_summary[corruption_summary["corruption"] == "blur"]
        summary["blur"] = {
            "levels": {f"{r['level']:.6g}": {
                "score_median": float(r["score_median"]), "score_p05": float(r["score_p05"]),
                "score_p95": float(r["score_p95"]), "rel_delta_median_pct": float(r["rel_delta_median_pct"]),
                "frac_clean_gt_corrupted": float(r["frac_clean_gt_corrupted"]),
                "sub_detail_median": float(r["sub_detail_median"]),
                "sub_noise_median": float(r["sub_noise_median"]),
                "sub_line_median": float(r["sub_line_median"]),
                "sub_consistency_median": float(r["sub_consistency_median"]),
            } for _, r in bs.iterrows()},
            "median_by_sigma": {
                "detail": {float(r["level"]): float(r["sub_detail_median"]) for _, r in bs.iterrows()},
            },
        }
        dp = detail_pres
        for col in ["ssim_full", "ssim_mid", "midband_rms_ratio", "midband_corr", "rmse_T_nm", "corr_T",
                    "Rq_T_nm", "score", "sub_detail"]:
            summary["blur"][col + "_median_by_sigma"] = {
                float(s): float(dp[dp["sigma_px"] == s][col].median()) for s in [0.0] + blur_levels
            }
    for _, r in severity_corr.iterrows():
        summary["baseline_severity"].setdefault(r["metric"], {})[r["corruption"]] = {
            "median_rho": float(r["median_rho"]),
            "frac_rho_negative": float(r["frac_rho_negative"]),
            "frac_rho_le_minus_0_8": float(r["frac_rho_le_minus_0_8"]),
            "frac_rho_le_minus_0_95": float(r["frac_rho_le_minus_0_95"]),
        }

    # cases: representative extremes and adversarial results
    def _case(file: str) -> dict[str, Any]:
        r = real_df[real_df["file"] == file].iloc[0]
        return {
            "file": file, "session": r["session"], "score": float(r["score"]),
            "subscores": {k: float(r["sub_" + k]) for k in ("detail", "noise", "line", "consistency")},
            "features": {k: float(r[k]) for k in ("coh_mid_nm", "coh_coarse_nm", "genuine_detail_nm",
                                                  "noise_sigma_nm", "row_offset_excess_nm",
                                                  "col_offset_excess_nm", "spike_fraction",
                                                  "ncc_mid", "Rq_T_nm", "snr_Rq", "lapvar_T_nm2",
                                                  "brenner_T_nm2")},
        }

    cases: dict[str, Any] = {"extremes": {}}
    defs = {
        "best_score": lambda d: d["score"].idxmax(),
        "worst_score": lambda d: d["score"].idxmin(),
        "highest_detail": lambda d: d["genuine_detail_nm"].idxmax(),
        "lowest_detail": lambda d: d["genuine_detail_nm"].idxmin(),
        "noisiest": lambda d: d["noise_sigma_nm"].idxmax(),
        "quietest": lambda d: d["noise_sigma_nm"].idxmin(),
        "lowest_consistency": lambda d: d["ncc_mid"].idxmin(),
        "highest_row_artifact": lambda d: d["row_offset_excess_nm"].idxmax(),
    }
    for key, fn in defs.items():
        idx = fn(real_df)
        cases["extremes"][key] = _case(str(real_df.loc[idx, "file"]))
    # specific images used in figures / discussion
    for fn in ["Bob_B_2.nhf", "Bob_A_19.nhf", "Bob_C_22.nhf", "Albert_A_1.nhf", "Clara_B_4.nhf", "Diana_C_8.nhf"]:
        if fn in set(real_df["file"]):
            cases.setdefault("named", {})[fn] = _case(fn)

    if "shared_stripe" in set(corr_df["corruption"]):
        ss = corruption_summary[corruption_summary["corruption"] == "shared_stripe"]
        cases["adversarial_shared_stripe"] = {
            "levels": [{
                "gamma": float(r["level"]), "score_median": float(r["score_median"]),
                "rel_delta_median_pct": float(r["rel_delta_median_pct"]),
                "frac_clean_gt_corrupted": float(r["frac_clean_gt_corrupted"]),
                "sub_detail_delta_median": float(r["sub_detail_delta_median"]),
                "sub_line_delta_median": float(r["sub_line_delta_median"]),
                "sub_consistency_delta_median": float(r["sub_consistency_delta_median"]),
            } for _, r in ss.iterrows()]
        }
    # baseline "surprises": which baseline ranks a corrupted scan above clean?
    surprises = []
    ms = metric_summary
    for corruption in CORRUPTION_ORDER:
        for metric in ["Rq_smoothness", "SNR_Rq", "Laplacian_variance", "Brenner_gradient"]:
            sub = ms[(ms["corruption"] == corruption) & (ms["metric"] == metric)]
            for _, r in sub.iterrows():
                if float(r["frac_clean_gt_corrupted"]) < 0.5:
                    surprises.append({
                        "corruption": corruption, "level": float(r["level"]), "metric": metric,
                        "frac_clean_gt_corrupted": float(r["frac_clean_gt_corrupted"]),
                        "oriented_rel_delta_median_pct": float(r["oriented_rel_delta_median_pct"]),
                    })
    cases["baseline_failure_examples"] = surprises
    save_json(cases, rd / "cases.json")

    if run_info:
        summary["run_info"] = run_info
    # numpy-safe serialization
    summary = json.loads(json.dumps(summary, default=lambda o: float(o) if isinstance(o, (np.floating, np.integer)) else str(o)))
    save_json(summary, rd / "summary.json")
    return summary


# --------------------------------------------------------------------------- #
# public evaluation API
# --------------------------------------------------------------------------- #
def evaluate_corruptions(data_dir: str | pathlib.Path | None = None,
                         cfg: dict[str, Any] | None = None,
                         cal: dict[str, Any] | None = None,
                         corr_cfg: dict[str, Any] | None = None,
                         out_dir: str | pathlib.Path | None = None,
                         families: Iterable[str] | None = None,
                         max_files: int | None = None,
                         file_indices: list[int] | None = None,
                         save: bool = True,
                         log: Callable[[str], None] | None = print) -> dict[str, Any]:
    """Assess real scans and all controlled corruptions, then build summaries."""
    from .config import resolve_data_dir

    data_dir = resolve_data_dir(data_dir) if data_dir is not None else resolve_data_dir()
    cfg = cfg or load_scoring_config()
    cal = cal or load_calibration()
    corr_cfg = corr_cfg or load_corruption_config()
    out_dir = pathlib.Path(out_dir) if out_dir is not None else (pathlib.Path(__file__).resolve().parents[2] / "results")
    t0 = time.time()
    res = run_cohort_and_corruptions(data_dir, cfg, cal, corr_cfg, out_dir, families=families,
                                     max_files=max_files, file_indices=file_indices,
                                     save=save, log=log)
    summary = build_summaries(res["real"], res["orientation"], res["corruptions"], cal, cfg,
                              corr_cfg, out_dir, run_info={"elapsed_s": round(time.time() - t0, 1),
                                                           "data_dir": str(data_dir)})
    return {"real": res["real"], "orientation": res["orientation"],
            "corruptions": res["corruptions"], "summary": summary}
