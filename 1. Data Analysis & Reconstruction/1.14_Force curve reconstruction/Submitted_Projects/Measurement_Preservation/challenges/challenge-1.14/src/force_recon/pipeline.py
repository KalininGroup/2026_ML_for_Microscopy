"""End-to-end evaluation pipeline, aggregation and result persistence for Challenge 1.14."""
from __future__ import annotations

import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from .data import describe_file, discover_files, sha256_file
from .evaluate import evaluate_file

METRIC_WEIGHTED = [
    "rmse_mean", "mae_mean", "nrmse_pct_mean", "r2_mean", "max_abs_mean",
    "peak_mae_mean", "peak_mae_pct_mean", "peak_rmse_nN", "peak_bias_nN", "peak_q95_abs_err_nN", "orig_peak_mean",
    "pred_peak_mean", "adh_mae_mean", "adh_mae_pct_mean", "adh_rmse_nN", "adh_bias_nN", "adh_q95_abs_err_nN",
    "orig_adh_mean", "pred_adh_mean", "runtime_ms_per_curve", "retained_fraction_actual", "k_retained",
]


def _config_hash(config: dict) -> str:
    return hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()[:16]


def _pool_group(g: pd.DataFrame) -> pd.Series:
    n = g["n_test_curves"].to_numpy(dtype=float)
    N = float(n.sum())
    out = {"n_test_curves": int(N), "n_strata": int(len(g))}
    w = n / N
    for col in METRIC_WEIGHTED:
        if col in g.columns:
            out[col] = float(np.sum(w * g[col].to_numpy(dtype=float)))
    # pooled SD (within + between strata) for RMSE and measurement absolute errors
    for base, sdcol, tag in [("rmse_mean", "rmse_sd", "rmse"),
                             ("peak_mae_mean", "peak_mae_sd", "peak_mae"),
                             ("adh_mae_mean", "adh_mae_sd", "adh_mae")]:
        if base in g.columns and sdcol in g.columns:
            m = g[base].to_numpy(dtype=float); s = g[sdcol].to_numpy(dtype=float)
            grand = float(np.sum(w * m))
            var = float(np.sum(n * ((s ** 2) + (m - grand) ** 2)) / N)
            out[f"{tag}_pooled_sd"] = float(np.sqrt(max(var, 0.0)))
            # stratum-level standard error of the mean (unit = stratum mean)
            k = len(g)
            out[f"stratum_sem_{tag}"] = float(np.std(m, ddof=1) / np.sqrt(k) if k > 1 else 0.0)
    # Fisher-z pooled correlations
    for col in ["peak_corr", "adh_corr"]:
        if col in g.columns:
            r = g[col].to_numpy(dtype=float)
            ok = np.isfinite(r) & (np.abs(r) < 0.999999)
            if ok.any():
                z = np.arctanh(np.clip(r[ok], -0.999999, 0.999999))
                out[col.replace("_corr", "_corr_fisher")] = float(np.tanh(np.sum(w[ok] * z) / np.sum(w[ok])))
            else:
                out[col.replace("_corr", "_corr_fisher")] = float(np.nan)
    return pd.Series(out)


def aggregate_results(strata: pd.DataFrame, comparisons: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    group = ["fraction_target", "sampling", "method"]
    summary_method = strata.groupby(group, sort=True).apply(_pool_group, include_groups=False).reset_index()
    by_file = (strata.groupby(["file_id", "file_name"] + group, sort=True)
               .apply(_pool_group, include_groups=False).reset_index())
    out = {"summary_method": summary_method, "summary_by_file": by_file}
    if comparisons is not None and len(comparisons):
        comp = (comparisons.groupby(["fraction_target", "method_a", "method_b"], as_index=False)
                .agg(n_curves=("n_curves", "sum"), wins_a_better=("wins_a_better", "sum"),
                     wins_b_better=("wins_b_better", "sum"), ties=("ties", "sum")))
        comp["pct_a_better"] = 100.0 * comp["wins_a_better"] / comp["n_curves"]
        comp["pct_b_better"] = 100.0 * comp["wins_b_better"] / comp["n_curves"]
        comp["pct_ties"] = 100.0 * comp["ties"] / comp["n_curves"]
        out["paired_comparisons"] = comp.sort_values(["fraction_target", "method_a", "method_b"]).reset_index(drop=True)
    return out


def build_data_size_table(infos: list[dict], config: dict, hyper: pd.DataFrame | None = None) -> pd.DataFrame:
    rows = []
    fractions = [float(f) for f in config["fractions"]]
    for info in infos:
        S = int(info["samples"]); n_points = int(info["n_points"]); scans = len(info["scans"])
        file_bytes = int(info["bytes"])
        raw_both = n_points * S * 2 * scans  # raw int16 deflection payload for all curves, both directions
        for f in [1.0] + [x for x in sorted(fractions, reverse=True) if x < 1.0]:
            if f >= 1.0:
                k = S
            else:
                from .sampling import retained_count
                k = retained_count(S, f)
            retained = n_points * k * 2 * scans
            reduction = 100.0 * (1.0 - retained / raw_both)
            row = {
                "file_id": info["file_id"], "file_name": info["name"], "bytes_nhf_file": file_bytes,
                "samples_per_curve": S, "n_curves_per_scan": n_points, "n_scans": scans,
                "fraction_target": f, "k_retained": k, "retained_fraction_actual": k / S,
                "raw_curves_bytes_both_scans": raw_both, "retained_curves_bytes_both_scans": retained,
                "payload_reduction_pct": reduction,
                "retained_pct_of_original_nhf_file": 100.0 * retained / file_bytes,
            }
            if hyper is not None and f < 1.0 and len(hyper):
                h = hyper[(hyper["file_id"] == info["file_id"]) & (np.isclose(hyper["fraction_target"], f))]
                if len(h):
                    rank = float(h["rank"].mean()); ridge = float(h["ridge"].iloc[0])
                    model_bytes = int((S * rank + S + k) * 4)  # float32 mean+basis + int32 mask per fold model
                    row.update({"pca_mean_selected_rank": rank, "min_selected_rank": int(h["rank"].min()),
                                "max_selected_rank": int(h["rank"].max()),
                                "pca_model_bytes_float32_selected_avg": model_bytes,
                                "retained_plus_pca_model_bytes": int(retained + model_bytes),
                                "total_including_model_pct_of_raw": 100.0 * (retained + model_bytes) / raw_both,
                                "reduction_including_model_pct": 100.0 * (1.0 - (retained + model_bytes) / raw_both)})
            else:
                row.update({"pca_mean_selected_rank": 0.0, "min_selected_rank": 0, "max_selected_rank": 0,
                            "pca_model_bytes_float32_selected_avg": 0,
                            "retained_plus_pca_model_bytes": int(retained),
                            "total_including_model_pct_of_raw": 100.0 * retained / raw_both,
                            "reduction_including_model_pct": reduction})
            rows.append(row)
    return pd.DataFrame(rows)


def run_evaluation(config: dict, out_dir: str | Path, data_dir: str | Path, resume: bool = True,
                   logger=print) -> dict:
    out_dir = Path(out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    raw_dir = out_dir / "raw"; raw_dir.mkdir(exist_ok=True)
    figs_dir = out_dir.parent / "figures"; figs_dir.mkdir(exist_ok=True)
    transfer_dir = out_dir.parent.parent / "execution-tracking"
    files = discover_files(data_dir, transfer_dir)
    if not files:
        raise FileNotFoundError(f"no complete NHF files found in {data_dir}")
    chash = _config_hash(config)
    t_start = time.perf_counter()
    all_strata, all_hyper, all_comparisons, all_fail = [], [], [], []
    infos = []
    worst_all = {}
    details_frames = []
    rep_name = config.get("representative_file", "")
    for i, p in enumerate(files):
        fid = f"F{i + 1:02d}"
        info = describe_file(p, fid)
        infos.append(info.to_dict())
        marker = raw_dir / f"{fid}_done.json"
        if resume and marker.exists():
            try:
                m = json.load(open(marker, encoding="utf-8"))
                if m.get("config_hash") == chash and m.get("bytes") == info.bytes and m.get("name") == info.name:
                    logger(f"[resume] {fid} {info.name} cached")
                    all_strata.append(pd.read_csv(raw_dir / f"{fid}_strata.csv"))
                    all_hyper.append(pd.read_csv(raw_dir / f"{fid}_hyper.csv"))
                    if (raw_dir / f"{fid}_comparisons.csv").exists():
                        all_comparisons.append(pd.read_csv(raw_dir / f"{fid}_comparisons.csv"))
                    if (raw_dir / f"{fid}_failures.csv").exists():
                        all_fail.append(pd.read_csv(raw_dir / f"{fid}_failures.csv"))
                    npz = np.load(raw_dir / f"{fid}_failures.npz")
                    for key in npz.files:
                        worst_all[key] = npz[key]
                    if info.name == rep_name and (raw_dir / f"{fid}_details.csv").exists():
                        details_frames.append(pd.read_csv(raw_dir / f"{fid}_details.csv"))
                    continue
            except Exception as exc:
                logger(f"[resume] cache unreadable for {fid}: {exc}; recomputing")
        logger(f"=== Evaluating {fid}: {info.name} ({info.bytes/1e6:.2f} MB, shape={info.shape}, S={info.samples}, kHz={info.frequency_hz/1e3:.1f}, probe={info.probe_model}) ===")
        res = evaluate_file(str(p), info, config, collect_details=(info.name == rep_name), logger=logger)
        df = pd.DataFrame(res["rows"]); df.to_csv(raw_dir / f"{fid}_strata.csv", index=False)
        hyp = pd.DataFrame(res["hyper_rows"]); hyp.to_csv(raw_dir / f"{fid}_hyper.csv", index=False)
        comp = pd.DataFrame(res["comparison_rows"]); comp.to_csv(raw_dir / f"{fid}_comparisons.csv", index=False)
        fails = pd.DataFrame(res["failure_summary"]); fails.to_csv(raw_dir / f"{fid}_failures.csv", index=False)
        npz_payload = {}
        for bucket, items in res["worst"].items():
            for key, rec in items.items():
                kstr = f"{bucket}|{rec['file_id']}|{rec['direction']}|{rec['method']}|{rec['sampling']}|{rec['fraction_target']:g}"
                worst_all[kstr + "|orig"] = rec["orig_curve_nN"]
                worst_all[kstr + "|pred"] = rec["pred_curve_nN"]
                worst_all[kstr + "|metric"] = np.array([rec["metric_value"]], dtype=np.float64)
        np.savez_compressed(raw_dir / f"{fid}_failures.npz", **{k: v for k, v in worst_all.items() if f"|{fid}|" in k})
        if info.name == rep_name and res["details"]:
            cols = ["file_id", "direction", "fold", "fraction_target", "sampling", "method", "k_retained",
                    "rmse_nN", "peak_abs_err_nN", "adh_abs_err_nN", "orig_peak_nN", "pred_peak_nN",
                    "orig_adh_nN", "pred_adh_nN"]
            blocks = []
            for tup in res["details"]:
                d = {c: val for c, val in zip(cols, tup)}
                blocks.append(pd.DataFrame(d))
            det = pd.concat(blocks, ignore_index=True)
            det.to_csv(raw_dir / f"{fid}_details.csv", index=False)
            details_frames.append(det)
        all_strata.append(df); all_hyper.append(hyp); all_comparisons.append(comp); all_fail.append(fails)
        marker.write_text(json.dumps({"config_hash": chash, "bytes": info.bytes, "name": info.name,
                                      "elapsed_sec": res["elapsed_sec"], "total_test_curves": res["total_test_curves"]}), encoding="utf-8")
    strata = pd.concat(all_strata, ignore_index=True)
    hyper = pd.concat([h for h in all_hyper if h is not None and len(h)], ignore_index=True)
    comparisons = pd.concat(all_comparisons, ignore_index=True) if all_comparisons else pd.DataFrame()
    failures = pd.concat(all_fail, ignore_index=True) if all_fail else pd.DataFrame()
    strata.to_csv(out_dir / "eval_strata.csv", index=False)
    hyper.to_csv(out_dir / "pca_hyperparameters.csv", index=False)
    comparisons.to_csv(out_dir / "paired_comparisons_strata.csv", index=False)
    failures.to_csv(out_dir / "failure_cases.csv", index=False)
    agg = aggregate_results(strata, comparisons)
    agg["summary_method"].to_csv(out_dir / "summary_method.csv", index=False)
    agg["summary_by_file"].to_csv(out_dir / "summary_by_file.csv", index=False)
    if "paired_comparisons" in agg:
        agg["paired_comparisons"].to_csv(out_dir / "paired_comparisons.csv", index=False)
    size = build_data_size_table(infos, config, hyper)
    size.to_csv(out_dir / "data_size.csv", index=False)
    if worst_all:
        np.savez_compressed(out_dir / "failure_curves.npz", **worst_all)
    if details_frames:
        pd.concat(details_frames, ignore_index=True).to_csv(out_dir / "per_curve_representative.csv", index=False)
    # pivot convenience table for RMSE
    piv = agg["summary_method"].pivot_table(index=["fraction_target", "method"], columns="sampling", values="rmse_mean")
    piv.to_csv(out_dir / "summary_rmse_pivot.csv")
    # metadata
    import scipy, matplotlib
    meta = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "config": config, "config_hash": chash,
        "data_dir": str(data_dir), "out_dir": str(out_dir),
        "files_evaluated": infos, "n_files_evaluated": len(infos),
        "total_test_curves_all_strata": int(strata["n_test_curves"].sum()),
        "n_strata_rows": int(len(strata)),
        "runtime_sec_this_invocation": time.perf_counter() - t_start,
        "versions": {"python": sys.version, "numpy": np.__version__, "scipy": scipy.__version__,
                     "pandas": pd.__version__, "matplotlib": matplotlib.__version__, "NSFopen": "2.5.1",
                     "platform": platform.platform()},
        "data_sha256": {info["file_id"]: sha256_file(files[i]) for i, info in enumerate(infos)},
    }
    (out_dir / "eval_metadata.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    logger(f"Evaluation complete: {len(infos)} files, {int(strata['n_test_curves'].sum())} stratum-curve evaluations, {time.perf_counter()-t_start:.1f}s")
    return {"strata": strata, "hyper": hyper, "comparisons": comparisons, "failures": failures, "agg": agg,
            "data_size": size, "infos": infos, "metadata": meta}
