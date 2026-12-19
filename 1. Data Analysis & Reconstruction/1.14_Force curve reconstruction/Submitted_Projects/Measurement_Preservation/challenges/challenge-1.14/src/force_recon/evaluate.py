"""Grouped evaluation of undersampled force-curve reconstruction on WaveMode NMA maps."""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np

from .data import (FileInfo, band_ranges, read_force_blocks, sample_chunk_ranges,
                   split_train_validation)
from .metrics import curve_errors, physical_measurements
from .models import fit_pca, reconstruct, select_pca_hyperparams
from .sampling import make_mask, retained_count

ACC_KEYS = [
    "rmse", "mae", "nrmse_pct", "r2", "max_abs",
    "peak_abs_err", "peak_rel_pct", "peak_err", "adh_abs_err", "adh_rel_pct", "adh_err",
    "orig_peak", "pred_peak", "orig_adh", "pred_adh",
]


def _accumulate(store: dict, e: dict) -> None:
    for key in ACC_KEYS:
        v = np.asarray(e[key], dtype=np.float64)
        store[key] = store.get(key, 0.0) + float(v.sum())
        store[key + "_sq"] = store.get(key + "_sq", 0.0) + float((v * v).sum())
    for tag in ("peak", "adh"):
        store[f"orig_{tag}_x_pred"] = store.get(f"orig_{tag}_x_pred", 0.0) + float(
            (e["orig_" + tag] * e["pred_" + tag]).sum()
        )


def _mean_sd(store: dict, n: int, key: str) -> tuple[float, float]:
    m = store.get(key, 0.0) / max(n, 1)
    var = max(store.get(key + "_sq", 0.0) / max(n, 1) - m * m, 0.0)
    return float(m), float(np.sqrt(var))


def _corr(store: dict, n: int, tag: str) -> float:
    so = store.get("orig_" + tag, 0.0); sp = store.get("pred_" + tag, 0.0)
    soo = store.get("orig_" + tag + "_sq", 0.0); spp = store.get("pred_" + tag + "_sq", 0.0)
    sop = store.get("orig_" + tag + "_x_pred", 0.0)
    var_o = soo - so * so / max(n, 1)
    var_p = spp - sp * sp / max(n, 1)
    cov = sop - so * sp / max(n, 1)
    return float(cov / np.sqrt(var_o * var_p)) if var_o > 0 and var_p > 0 else float("nan")


def finalize_store(store: dict, n: int) -> dict:
    out = {}
    for key, name in [("rmse", "rmse"), ("mae", "mae"), ("nrmse_pct", "nrmse_pct"), ("r2", "r2"),
                      ("max_abs", "max_abs"), ("peak_abs_err", "peak_mae"), ("peak_rel_pct", "peak_mae_pct"),
                      ("adh_abs_err", "adh_mae"), ("adh_rel_pct", "adh_mae_pct"),
                      ("orig_peak", "orig_peak"), ("pred_peak", "pred_peak"),
                      ("orig_adh", "orig_adh"), ("pred_adh", "pred_adh")]:
        m, sd = _mean_sd(store, n, key)
        out[name + "_mean"] = m
        out[name + "_sd"] = sd
    for base, tag in [("peak_err", "peak"), ("adh_err", "adh")]:
        bias = store.get(base, 0.0) / max(n, 1)
        rmse_m = float(np.sqrt(max(store.get(base + "_sq", 0.0) / max(n, 1), 0.0)))
        out[f"{tag}_bias_nN"] = bias
        out[f"{tag}_rmse_nN"] = rmse_m
        out[f"{tag}_corr"] = _corr(store, n, tag)
    return out


def _record_worst(worst: dict, bucket: str, key: tuple, metric: np.ndarray, Xtest: np.ndarray,
                  pred: np.ndarray, flat_idx: np.ndarray, e: dict, meta_row: dict) -> None:
    idx = int(np.argmax(metric))
    val = float(metric[idx])
    old = worst[bucket].get(key)
    if old is not None and val <= old["metric_value"]:
        return
    worst[bucket][key] = {
        "metric_value": val,
        **meta_row,
        "flat_pixel_index": int(flat_idx[idx]),
        "orig_curve_nN": Xtest[idx].astype(np.float32).copy(),
        "pred_curve_nN": pred[idx].astype(np.float32).copy(),
        "rmse_nN": float(e["rmse"][idx]), "mae_nN": float(e["mae"][idx]),
        "peak_abs_err_nN": float(e["peak_abs_err"][idx]),
        "adh_abs_err_nN": float(e["adh_abs_err"][idx]),
        "orig_peak_nN": float(e["orig_peak"][idx]), "pred_peak_nN": float(e["pred_peak"][idx]),
        "orig_adh_nN": float(e["orig_adh"][idx]), "pred_adh_nN": float(e["pred_adh"][idx]),
    }


def evaluate_file(path: str, info: FileInfo, config: dict, collect_details: bool = False,
                  logger=print) -> dict:
    """Evaluate one acquisition file across both scan directions, all held-out bands and all methods."""
    from afm_nhf_io import open_nma

    rows: list[dict] = []
    hyper_rows: list[dict] = []
    comparison_rows: list[dict] = []
    detail_arrays: list[tuple] = []
    worst: dict[str, dict] = {"worst_rmse": {}, "worst_peak_err": {}, "worst_adh_err": {}}
    fractions = [float(f) for f in config["fractions"] if float(f) < 1.0]
    masks = list(config["masks"])
    methods = list(config["methods"])
    chunk = int(config["chunk_size"])
    n_bands = int(config["n_bands"])
    n_model = int(config["n_train_model"]); n_val = int(config["n_train_val"]); n_test = int(config["n_test_per_fold"])
    rank_cands = list(config["pca_rank_candidates"]); ridge_cands = list(config["ridge_candidates"])
    max_comp = int(config.get("pca_max_components", 16))
    t_file = time.perf_counter()
    total_test = 0

    with open_nma(path) as f:
        m = f.meta
        S = int(m.samples); ny, nx = map(int, m.shape); turn = int(m.turn_index)
        bands = band_ranges(ny, nx, n_bands)
        for scan in m.scans:
            for fold, hold in enumerate(bands):
                train_bands = [b for i, b in enumerate(bands) if i != fold]
                try:
                    n_model_chunks = n_model // chunk; n_val_chunks = n_val // chunk; n_test_chunks = n_test // chunk
                    all_chunks = sample_chunk_ranges(train_bands, n_model_chunks + n_val_chunks, chunk)
                    model_chunks, val_chunks = split_train_validation(all_chunks, n_val_chunks)
                    test_chunks = sample_chunk_ranges([hold], n_test_chunks, chunk)
                except ValueError as exc:
                    logger(f"  [fallback smaller sample counts] {exc}")
                    # only for unexpectedly small maps: scale counts down to fit capacity
                    train_cap = sum(b - a for a, b in train_bands); hold_cap = hold[1] - hold[0]
                    n_test_chunks = max(1, min(n_test_chunks, hold_cap // chunk))
                    max_model_chunks = max(1, (train_cap // chunk))
                    n_val_chunks = min(n_val_chunks, max(1, max_model_chunks // 9))
                    n_model_chunks = max(1, max_model_chunks - n_val_chunks)
                    all_chunks = sample_chunk_ranges(train_bands, n_model_chunks + n_val_chunks, chunk)
                    model_chunks, val_chunks = split_train_validation(all_chunks, n_val_chunks)
                    test_chunks = sample_chunk_ranges([hold], n_test_chunks, chunk)
                Xmod, _ = read_force_blocks(f, model_chunks, scan)
                Xval, _ = read_force_blocks(f, val_chunks, scan)
                Xtest, test_idx = read_force_blocks(f, test_chunks, scan)
                n = len(Xtest); total_test += n
                t0 = time.perf_counter()
                model = fit_pca(Xmod, max_comp)
                fit_sec = time.perf_counter() - t0
                n_train_curves = len(Xmod); n_val_curves = len(Xval)
                cum_var = float(model["cumulative_variance_ratio"][-1])
                for fi, frac_target in enumerate(fractions):
                    k = retained_count(S, frac_target)
                    rmse_masks: dict[tuple[str, str], np.ndarray] = {}
                    for strategy in masks:
                        mask = make_mask(S, k, strategy, model["basis"])
                        # ---- PCA hyperparameters: training-validation curves only ----
                        pca_hp = None
                        if "pca" in methods:
                            t_sel = time.perf_counter()
                            pca_hp = select_pca_hyperparams(model, Xval, mask, rank_cands, ridge_cands)
                            select_sec = time.perf_counter() - t_sel
                            hyper_rows.append({
                                "file_id": info.file_id, "file_name": info.name, "direction": scan, "fold": fold,
                                "fraction_target": frac_target, "k_retained": int(len(mask)), "sampling": strategy,
                                "rank": pca_hp["rank"], "ridge": pca_hp["ridge"], "val_rmse_nN": pca_hp["val_rmse"],
                                "val_select_sec": select_sec, "pca_fit_sec": fit_sec,
                                "explained_variance_cum_train": cum_var,
                                "n_train_curves": n_train_curves, "n_val_curves": n_val_curves,
                                "mask_indices": ";".join(str(int(i)) for i in mask),
                            })
                        for method in methods:
                            t_rec = time.perf_counter()
                            if method == "pca":
                                pred = reconstruct("pca", Xtest, mask, model, pca_hp["rank"], pca_hp["ridge"])
                            else:
                                pred = reconstruct(method, Xtest, mask, model)
                            rec_sec = time.perf_counter() - t_rec
                            e = curve_errors(pred, Xtest, turn)
                            rmse_masks[(strategy, method)] = e["rmse"]
                            store: dict = {}
                            _accumulate(store, e)
                            row = {
                                "file_id": info.file_id, "file_name": info.name, "direction": scan, "fold": fold,
                                "band_holdout": hold[0] // nx, "fraction_target": frac_target,
                                "k_retained": int(len(mask)), "samples": S,
                                "retained_fraction_actual": float(len(mask) / S),
                                "sampling": strategy, "method": method, "n_test_curves": int(n),
                                "runtime_sec": rec_sec, "runtime_ms_per_curve": 1000.0 * rec_sec / n,
                                "turn_index": turn,
                            }
                            if method == "pca":
                                row.update({"pca_rank": pca_hp["rank"], "pca_ridge": pca_hp["ridge"],
                                            "pca_val_rmse_nN": pca_hp["val_rmse"],
                                            "explained_variance_cum_train": cum_var})
                            row.update(finalize_store(store, n))
                            row["peak_q95_abs_err_nN"] = float(np.percentile(e["peak_abs_err"], 95))
                            row["adh_q95_abs_err_nN"] = float(np.percentile(e["adh_abs_err"], 95))
                            row["rmse_q95_nN"] = float(np.percentile(e["rmse"], 95))
                            # correlation needed by pooled_summary-like external helpers
                            row["peak_corr"] = row["peak_corr"]
                            rows.append(row)
                            meta_row = {"file_id": info.file_id, "file_name": info.name, "direction": scan,
                                        "fold": fold, "fraction_target": frac_target, "k_retained": int(len(mask)),
                                        "samples": S, "sampling": strategy, "method": method}
                            _record_worst(worst, "worst_rmse", (info.file_id, scan, method, strategy, frac_target),
                                          e["rmse"], Xtest, pred, test_idx, e, meta_row)
                            if frac_target in (0.1, 0.05):
                                _record_worst(worst, "worst_peak_err", (info.file_id, scan, method, strategy, frac_target),
                                              e["peak_abs_err"], Xtest, pred, test_idx, e, meta_row)
                                _record_worst(worst, "worst_adh_err", (info.file_id, scan, method, strategy, frac_target),
                                              e["adh_abs_err"], Xtest, pred, test_idx, e, meta_row)
                            if collect_details and scan == "Forward":
                                detail_arrays.append((
                                    np.full(n, info.file_id, dtype=object), np.full(n, scan, dtype=object),
                                    np.full(n, fold), np.full(n, frac_target), np.full(n, strategy, dtype=object),
                                    np.full(n, method, dtype=object), np.full(n, len(mask)),
                                    e["rmse"], e["peak_abs_err"], e["adh_abs_err"],
                                    e["orig_peak"], e["pred_peak"], e["orig_adh"], e["pred_adh"],
                                ))
                    # ---- paired comparisons on identical test curves within this stratum ----
                    def add_cmp(a: np.ndarray, b: np.ndarray, ma: str, mb: str):
                        wins = int(np.sum(a < b)); losses = int(np.sum(a > b)); ties = int(n - wins - losses)
                        comparison_rows.append({
                            "file_id": info.file_id, "direction": scan, "fold": fold, "fraction_target": frac_target,
                            "k_retained": k, "method_a": ma, "method_b": mb, "n_curves": n,
                            "wins_a_better": wins, "wins_b_better": losses, "ties": ties,
                        })
                    if "pca" in methods:
                        for b in methods:
                            if b == "pca":
                                continue
                            add_cmp(rmse_masks[("importance", "pca")], rmse_masks[("importance", b)], "pca+importance", b + "+importance")
                            add_cmp(rmse_masks[("uniform", "pca")], rmse_masks[("uniform", b)], "pca+uniform", b + "+uniform")
                    if "importance" in masks and "uniform" in masks:
                        for method in methods:
                            add_cmp(rmse_masks[("importance", method)], rmse_masks[("uniform", method)],
                                    method + "+importance", method + "+uniform")
                logger(f"{info.file_id} {info.name[:34]} {scan:8s} fold={fold} ntrain={n_train_curves} nval={n_val_curves} ntest={n} var16={cum_var:.4f} done")
    elapsed = time.perf_counter() - t_file
    fail_summary = []
    for bucket, items in worst.items():
        for key, rec in items.items():
            fail_summary.append({"bucket": bucket, "metric_value": rec["metric_value"],
                                 "rmse_nN": rec["rmse_nN"], "mae_nN": rec["mae_nN"],
                                 "peak_abs_err_nN": rec["peak_abs_err_nN"], "adh_abs_err_nN": rec["adh_abs_err_nN"],
                                 "file_id": rec["file_id"], "file_name": rec["file_name"],
                                 "direction": rec["direction"], "fold": rec["fold"],
                                 "fraction_target": rec["fraction_target"], "k_retained": rec["k_retained"],
                                 "samples": rec["samples"], "sampling": rec["sampling"], "method": rec["method"],
                                 "flat_pixel_index": rec["flat_pixel_index"],
                                 "orig_peak_nN": rec["orig_peak_nN"], "pred_peak_nN": rec["pred_peak_nN"],
                                 "orig_adh_nN": rec["orig_adh_nN"], "pred_adh_nN": rec["pred_adh_nN"]})
    return {"rows": rows, "hyper_rows": hyper_rows, "comparison_rows": comparison_rows,
            "details": detail_arrays, "worst": worst, "failure_summary": fail_summary,
            "elapsed_sec": elapsed, "total_test_curves": total_test}
