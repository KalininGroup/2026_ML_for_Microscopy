"""Post-selection training-only diagnostics on [36000, 36240) for approach a4."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import sys
import time
import uuid

from cascade_hunters.baseline import Baseline
from cascade_hunters.score import score as official_score
import numpy as np
from scipy.ndimage import gaussian_filter1d

from evaluation.check import REV
from src.synthetic import VERSION, training

try:
    from features import (
        FEATURE_DIM,
        PERT_STDS,
        R_VALUES,
        child_rng,
        extract_features,
        extract_masked_features,
        load_vocabulary,
        r_to_idx,
        sample_perturbation,
        standardize_u,
        triple_to_class_idx,
    )
    from models import (
        DEFAULT_BOTTLENECK_DIM,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_LAMBDA_B,
        DEFAULT_LAMBDA_W,
        DEFAULT_MAXITER,
        DEFAULT_PCA_DIM,
        fit_classifier,
        fit_preprocessor,
        fit_regressor,
        load_artifact,
        predict_aux,
        predict_batch,
        predict_logits,
        softmax,
    )
    from train import (
        ARTIFACTS_DIR,
        CACHE_DIR,
        DIAG_RANGE,
        RECORDS_DIR,
        evaluate_predictions,
        file_sha256,
        git_head,
        load_or_stream,
        paired_stratified_bootstrap,
        peak_rss_mib,
        save_json,
        slice_partition,
        utc_now,
    )
except ImportError:
    from approaches.a4.features import (
        FEATURE_DIM,
        PERT_STDS,
        R_VALUES,
        child_rng,
        extract_features,
        extract_masked_features,
        load_vocabulary,
        r_to_idx,
        sample_perturbation,
        standardize_u,
        triple_to_class_idx,
    )
    from approaches.a4.models import (
        DEFAULT_BOTTLENECK_DIM,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_LAMBDA_B,
        DEFAULT_LAMBDA_W,
        DEFAULT_MAXITER,
        DEFAULT_PCA_DIM,
        fit_classifier,
        fit_preprocessor,
        fit_regressor,
        load_artifact,
        predict_aux,
        predict_batch,
        predict_logits,
        softmax,
    )
    from approaches.a4.train import (
        ARTIFACTS_DIR,
        CACHE_DIR,
        DIAG_RANGE,
        RECORDS_DIR,
        evaluate_predictions,
        file_sha256,
        git_head,
        load_or_stream,
        paired_stratified_bootstrap,
        peak_rss_mib,
        save_json,
        slice_partition,
        utc_now,
    )


def template_grouped_bootstrap(near_a, near_b, levels, y_cls, seed=4104, role="grp_boot", n_boot=5000):
    """Template-grouped bootstrap sensitivity check resampling physical material triples with replacement."""
    rng = child_rng(seed, role, 0, 0)
    near_a = np.asarray(near_a, dtype=np.float64)
    near_b = np.asarray(near_b, dtype=np.float64)
    levels = np.asarray(levels)
    y_cls = np.asarray(y_cls, dtype=np.int64)
    unique_cls = np.unique(y_cls)
    members = {int(c): np.where(y_cls == c)[0] for c in unique_cls}
    weights = {"easy": 1.0 / 6.0, "medium": 2.0 / 6.0, "hard": 3.0 / 6.0}

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        drawn_cls = rng.choice(unique_cls, size=len(unique_cls), replace=True)
        idx = np.concatenate([members[int(c)] for c in drawn_cls])
        lev_sub = levels[idx]
        acc = 0.0
        for lev, w in weights.items():
            mask = lev_sub == lev
            if np.any(mask):
                acc += w * (float(near_a[idx[mask]].mean()) - float(near_b[idx[mask]].mean()))
        diffs[b] = acc

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "seed": int(seed),
        "role": str(role),
        "n_groups": int(len(unique_cls)),
        "n_boot": int(n_boot),
        "mean_boot": float(np.mean(diffs)),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
    }


def near_hit_adjacency(vocab):
    """Boolean (86, 86) adjacency matrix where j is inside the near-hit window of k."""
    dt = np.abs(vocab[:, 0:1] - vocab[None, :, 0]) <= 0.021
    de = np.abs(vocab[:, 1:2] - vocab[None, :, 1]) <= 1.0001
    dw = np.abs(vocab[:, 2:3] - vocab[None, :, 2]) < 1e-6
    return dt & de & dw


def decode_near_window(probs, vocab):
    """Training-only diagnostic decoder maximizing summed probability inside each near-hit window."""
    adj = near_hit_adjacency(vocab).astype(np.float64)
    win_probs = probs @ adj.T
    idx = np.argmax(win_probs, axis=1)
    return [{"theta": float(vocab[int(k), 0]), "eps": float(vocab[int(k), 1]), "w0w1": float(vocab[int(k), 2])} for k in idx]


def confusion_summary(preds, data):
    """Aggregate error structure: nearby-triple vs far misses, by parameter error."""
    total_err = 0
    near_only_err = 0
    r_err = 0
    dt_only = 0
    de_only = 0
    both_te = 0
    for i, pred in enumerate(preds):
        dt = abs(float(pred["theta"]) - float(data["thetas"][i]))
        de = abs(float(pred["eps"]) - float(data["epsilons"][i]))
        dw = abs(float(pred["w0w1"]) - float(data["w0w1s"][i]))
        exact = (dt < 1e-6) and (de < 1e-6) and (dw < 1e-6)
        near = (dt <= 0.021) and (de <= 1.0001) and (dw < 1e-6)
        if not exact:
            total_err += 1
            if near:
                near_only_err += 1
            if dw >= 1e-6:
                r_err += 1
            elif dt > 1e-6 and de > 1e-6:
                both_te += 1
            elif dt > 1e-6:
                dt_only += 1
            elif de > 1e-6:
                de_only += 1
    return {
        "n": int(len(preds)),
        "exact_errors": int(total_err),
        "exact_err_but_near_hit": int(near_only_err),
        "near_misses": int(total_err - near_only_err),
        "r_mismatches": int(r_err),
        "theta_only_errors": int(dt_only),
        "eps_only_errors": int(de_only),
        "both_theta_eps_errors": int(both_te),
    }


def calibration_and_uncertainty_audit(model, X, data, vocab):
    """Comprehensive log loss, Brier, 10-bin reliability, MAP-vs-mean gap, multimodality, and uninflated RMS coverage."""
    logits = predict_logits(model, X)
    T = float(model.get("temperature", 1.0))
    y = data["y_cls"]
    n = len(y)
    rows = np.arange(n)

    def nll_from_probs(p):
        return float(-np.mean(np.log(np.clip(p[rows, y], 1e-15, 1.0))))

    def brier_from_probs(p):
        one_hot = np.zeros_like(p)
        one_hot[rows, y] = 1.0
        return float(np.mean(np.sum((p - one_hot) ** 2, axis=1)))

    p_raw = softmax(logits, temperature=1.0)
    p_cal = softmax(logits, temperature=T)

    pred_idx = np.argmax(p_cal, axis=1)
    top_conf = p_cal[rows, pred_idx]
    exact_hit = (pred_idx == y).astype(np.float64)
    adj = near_hit_adjacency(vocab)
    near_hit = adj[pred_idx, y].astype(np.float64)

    # 10-bin reliability diagram
    bins = np.linspace(0.0, 1.0, 11)
    reliability = []
    ece_exact = 0.0
    ece_near = 0.0
    for b_idx in range(10):
        lo, hi = float(bins[b_idx]), float(bins[b_idx + 1])
        if b_idx < 9:
            mask = (top_conf >= lo) & (top_conf < hi)
        else:
            mask = (top_conf >= lo) & (top_conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            mc = float(top_conf[mask].mean())
            ea = float(exact_hit[mask].mean())
            na = float(near_hit[mask].mean())
            ece_exact += (cnt / n) * abs(ea - mc)
            ece_near += (cnt / n) * abs(na - mc)
        else:
            mc = ea = na = None
        reliability.append(
            {"bin_low": lo, "bin_high": hi, "count": cnt, "mean_conf": mc, "exact_acc": ea, "near_acc": na}
        )

    # Posterior marginal means, MAP-vs-mean gaps, multimodality, and uninflated RMS 2-sigma coverage
    post_means = p_cal @ vocab  # (n, 3)
    map_vals = vocab[pred_idx]  # (n, 3)
    gap_theta = np.abs(map_vals[:, 0] - post_means[:, 0])
    gap_eps = np.abs(map_vals[:, 1] - post_means[:, 1])
    gap_r = np.abs(map_vals[:, 2] - post_means[:, 2])

    # Uninflated posterior RMS around the actual MAP prediction y_hat
    diff_map = vocab[None, :, :] - map_vals[:, None, :]  # (n, 86, 3)
    rms_map = np.sqrt(np.sum(p_cal[:, :, None] * (diff_map ** 2), axis=1))  # (n, 3)
    # Centered posterior std around posterior mean
    diff_mean = vocab[None, :, :] - post_means[:, None, :]
    std_mean = np.sqrt(np.sum(p_cal[:, :, None] * (diff_mean ** 2), axis=1))

    # Multimodality: probability mass strictly outside the near-hit window of the MAP prediction > 0.15
    outside_mass = np.array([float(p_cal[i, ~adj[pred_idx[i]]].sum()) for i in range(n)])
    multimodal_rate = float(np.mean(outside_mass > 0.15))

    # Uninflated 2-sigma joint coverage around MAP (theta & eps only, matching official scorer)
    dt_true = np.abs(map_vals[:, 0] - data["thetas"])
    de_true = np.abs(map_vals[:, 1] - data["epsilons"])
    covered_2s = (dt_true <= 2.0 * rms_map[:, 0] + 1e-9) & (de_true <= 2.0 * rms_map[:, 1] + 1e-9)
    zero_sigma_rate = float(np.mean((rms_map[:, 0] < 1e-6) & (rms_map[:, 1] < 1e-6)))

    cov_by_level = {}
    for lev in ("easy", "medium", "hard"):
        m = data["levels"] == lev
        cov_by_level[lev] = {
            "n": int(m.sum()),
            "coverage_2sigma_uninflated": float(covered_2s[m].mean()),
            "mean_2sigma_theta_deg": float(2.0 * rms_map[m, 0].mean()),
            "mean_2sigma_eps": float(2.0 * rms_map[m, 1].mean()),
            "mean_std_mean_theta_deg": float(std_mean[m, 0].mean()),
            "zero_support_sigma_rate": float(np.mean((rms_map[m, 0] < 1e-6) & (rms_map[m, 1] < 1e-6))),
        }

    return {
        "temperature": T,
        "nll_uncalibrated": nll_from_probs(p_raw),
        "nll_calibrated": nll_from_probs(p_cal),
        "brier_uncalibrated": brier_from_probs(p_raw),
        "brier_calibrated": brier_from_probs(p_cal),
        "mean_top_conf_calibrated": float(top_conf.mean()),
        "exact_acc": float(exact_hit.mean()),
        "near_acc": float(near_hit.mean()),
        "ece_exact": float(ece_exact),
        "ece_near": float(ece_near),
        "map_vs_mean_gap": {
            "mean_theta_deg": float(gap_theta.mean()),
            "max_theta_deg": float(gap_theta.max()),
            "mean_eps": float(gap_eps.mean()),
            "max_eps": float(gap_eps.max()),
            "mean_r": float(gap_r.mean()),
        },
        "multimodal_rate_gt_0p15": multimodal_rate,
        "mean_outside_near_mass": float(outside_mass.mean()),
        "zero_sigma_rate_overall": zero_sigma_rate,
        "uninflated_2sigma_by_level": cov_by_level,
        "reliability_10bin": reliability,
    }


def aux_eval_with_samples(model, X_orig, X_pert, U_raw):
    """Evaluate auxiliary (b, a, d) recovery with compact sample pairs for plotting."""
    u_hat_std = predict_aux(model, X_orig, X_pert)
    stds = np.asarray(PERT_STDS, dtype=np.float64)
    u_hat = u_hat_std * stds[None, :]
    names = ("b_V", "a_stretch", "d_mV")
    out = {}
    for j, name in enumerate(names):
        err = u_hat[:, j] - U_raw[:, j]
        out[name] = {
            "rmse_model": float(np.sqrt(np.mean(err ** 2))),
            "rmse_zero": float(np.sqrt(np.mean(U_raw[:, j] ** 2))),
            "mae_model": float(np.mean(np.abs(err))),
            "mae_zero": float(np.mean(np.abs(U_raw[:, j]))),
            "r2": float(1.0 - np.sum(err ** 2) / np.sum((U_raw[:, j] - U_raw[:, j].mean()) ** 2)),
            "pearson_r": float(np.corrcoef(u_hat[:, j], U_raw[:, j])[0, 1]),
            "true_sample": [round(float(x), 5) for x in U_raw[:, j]],
            "pred_sample": [round(float(x), 5) for x in u_hat[:, j]],
        }
    return out


def run_diagnostics(args):
    run_id = args.run_id or uuid.uuid4().hex
    plan = {
        "id": run_id,
        "started_utc": utc_now(),
        "owner": "a4",
        "job": "post_selection_diagnostics",
        "hypothesis": "Execute all prespecified post-selection training-only diagnostics on [36000, 36240) after locking a4/direct: Baseline comparison + paired/grouped bootstrap, label-permutation control (seed 4103), H2/H3 perturbation/resolution/support robustness (seed 4102), uncertainty/calibration audit, H4 unseen theta=1.06 deg interpolation, and profile transfer.",
        "revision": git_head(),
        "dataset": REV,
        "protocol": VERSION,
        "lock_sha256": file_sha256("uv.lock"),
        "command": " ".join(sys.argv),
        "seeds": {"fit": 31, "diag_pert": 4102, "perm": 4103, "bootstrap": 4104},
        "train_range": [0, 4128],
        "diag_range": list(DIAG_RANGE),
        "locked_finalist": "a4/direct",
        "status": "planned",
    }
    save_json(RECORDS_DIR / f"{run_id}_plan.json", plan)

    t0 = time.monotonic()
    vocab, _ = load_vocabulary()

    # Load frozen artifacts
    model_names = ["direct", "augmented", "joint", "regression", "representation", "repeat"]
    artifact_files = {
        "direct": "direct_s31.npz",
        "augmented": "augmented_s31.npz",
        "joint": "joint_s31.npz",
        "regression": "regression_s31.npz",
        "representation": "representation_s31.npz",
        "repeat": "repeat_s73.npz",
    }
    models = {name: load_artifact(ARTIFACTS_DIR / fname) for name, fname in artifact_files.items()}
    mu_x_direct = models["direct"]["prep"]["mu_x"]

    # Stream [36000, 36240) ONCE, computing unmodified + all diagnostic stress features on the fly
    print("[DIAG] Generating 240 diagnostic parents [36000, 36240) and all perturbation views...", flush=True)
    n_diag = DIAG_RANGE[1] - DIAG_RANGE[0]
    stress_specs = {
        "identity": ("fixed", (0.0, 0.0, 0.0)),
        "b_pos0p5": ("fixed", (0.50, 0.0, 0.0)),
        "b_neg0p5": ("fixed", (-0.50, 0.0, 0.0)),
        "b_pos0p75_oor": ("fixed", (0.75, 0.0, 0.0)),
        "a_pos0p03": ("fixed", (0.0, 0.03, 0.0)),
        "a_neg0p03": ("fixed", (0.0, -0.03, 0.0)),
        "a_neg0p045_oor": ("fixed", (0.0, -0.045, 0.0)),
        "d_pos0p5": ("fixed", (0.0, 0.0, 0.50)),
        "d_neg0p5": ("fixed", (0.0, 0.0, -0.50)),
        "d_pos0p75_oor": ("fixed", (0.0, 0.0, 0.75)),
        "diag_std_aux": ("std_rand", None),
        "combined_oor": ("comb_rand", None),
        "res_blur": ("blur", None),
        "narrow_21V": ("mask", "narrow_21V"),
        "oneside_pos_artificial": ("mask", "oneside_pos"),
    }
    X_stress = {k: np.empty((n_diag, FEATURE_DIM), dtype=np.float64) for k in stress_specs}
    U_diag_std = np.empty((n_diag, 3), dtype=np.float64)
    U_comb_oor = np.empty((n_diag, 3), dtype=np.float64)
    support_exclusions = {k: 0 for k in stress_specs}

    indices = np.arange(DIAG_RANGE[0], DIAG_RANGE[1], dtype=np.int64)
    y_cls = np.empty(n_diag, dtype=np.int64)
    thetas = np.empty(n_diag, dtype=np.float64)
    epsilons = np.empty(n_diag, dtype=np.float64)
    w0w1s = np.empty(n_diag, dtype=np.float64)
    y_r = np.empty(n_diag, dtype=np.int64)
    levels = []
    profiles = []

    baseline_model = Baseline()
    baseline_preds = []
    t_gen0 = time.monotonic()
    for pos, idx in enumerate(range(DIAG_RANGE[0], DIAG_RANGE[1])):
        sample, label = training(idx)
        bias, gate, didv = sample["bias"], sample["gate"], sample["didv"]
        bp = baseline_model.predict(didv, gate)
        baseline_preds.append({"theta": float(bp["theta"]), "eps": float(bp["eps"]), "w0w1": float(bp["w0w1"])})

        th, ep, ww = float(label["theta"]), float(label["eps"]), float(label["w0w1"])
        y_cls[pos] = triple_to_class_idx(vocab, th, ep, ww)
        thetas[pos] = th
        epsilons[pos] = ep
        w0w1s[pos] = ww
        y_r[pos] = r_to_idx(ww)
        levels.append(str(label["level"]))
        profiles.append(str(label["profile"]))

        for sname, (kind, param) in stress_specs.items():
            if kind == "fixed":
                b, a, d = param
                X_stress[sname][pos] = extract_features(bias, gate, didv, b=b, a=a, d=d, verify_support=True)
            elif kind == "std_rand":
                b, a, d = sample_perturbation(idx, base_seed=4102, role="diag_aux", scale=1.0)
                U_diag_std[pos] = (b, a, d)
                X_stress[sname][pos] = extract_features(bias, gate, didv, b=b, a=a, d=d, verify_support=True)
            elif kind == "comb_rand":
                rng_c = child_rng(4102, "combined_stress", idx, view_idx=1)
                sb, sa, sd = rng_c.choice([-1.0, 1.0], size=3)
                b = float(sb * rng_c.uniform(0.35, 0.60))
                a = float(sa * rng_c.uniform(0.020, 0.040))
                d = float(sd * rng_c.uniform(0.40, 0.75))
                U_comb_oor[pos] = (b, a, d)
                X_stress[sname][pos] = extract_features(bias, gate, didv, b=b, a=a, d=d, verify_support=True)
            elif kind == "blur":
                db = float(bias[1] - bias[0])
                dg = float(gate[1] - gate[0])
                blurred = gaussian_filter1d(didv, 1.5 / db, axis=0, mode="nearest")
                blurred = gaussian_filter1d(blurred, 0.8 / dg, axis=1, mode="nearest")
                X_stress[sname][pos] = extract_features(bias, gate, blurred, b=0.0, a=0.0, d=0.0, verify_support=True)
            elif kind == "mask":
                X_stress[sname][pos] = extract_masked_features(bias, gate, didv, mu_x_direct, param)

    diag_gen_sec = time.monotonic() - t_gen0
    diag_data = {
        "indices": indices,
        "X_orig": X_stress["identity"],
        "y_cls": y_cls,
        "thetas": thetas,
        "epsilons": epsilons,
        "w0w1s": w0w1s,
        "y_r": y_r,
        "levels": np.array(levels),
        "profiles": np.array(profiles),
    }
    print(f"[DIAG] 240 parents + 15 stress views + Baseline generated in {diag_gen_sec:.2f}s (0 exclusions)", flush=True)

    # 7a. Overall head-to-head evaluation on [36000, 36240)
    ev_base = evaluate_predictions(baseline_preds, diag_data)
    head_to_head = {
        "baseline_official": {
            "official": ev_base["official"],
            "r_accuracy": ev_base["r_accuracy"],
            "mean_signed_dtheta": ev_base["mean_signed_dtheta"],
            "mean_signed_deps": ev_base["mean_signed_deps"],
            "profile_by_level": ev_base["profile_by_level"],
            "confusion": confusion_summary(baseline_preds, diag_data),
        }
    }
    ev_models = {}
    id_preds = {}
    for name in model_names:
        preds = predict_batch(models[name], diag_data["X_orig"], project_grid=False)
        id_preds[name] = preds
        ev = evaluate_predictions(preds, diag_data)
        ev_models[name] = ev
        entry = {
            "official": ev["official"],
            "r_accuracy": ev["r_accuracy"],
            "mean_signed_dtheta": ev["mean_signed_dtheta"],
            "mean_signed_deps": ev["mean_signed_deps"],
            "profile_by_level": ev["profile_by_level"],
            "confusion": confusion_summary(preds, diag_data),
        }
        if name == "regression":
            preds_proj = predict_batch(models[name], diag_data["X_orig"], project_grid=True)
            ev_p = evaluate_predictions(preds_proj, diag_data)
            entry["projected_official"] = ev_p["official"]
        if name in ("direct", "augmented", "joint"):
            probs = softmax(predict_logits(models[name], diag_data["X_orig"]), temperature=models[name]["temperature"])
            win_preds = decode_near_window(probs, vocab)
            ev_w = evaluate_predictions(win_preds, diag_data)
            entry["near_window_decoder_overall"] = float(ev_w["official"]["overall"])
            entry["near_window_decoder_hard_near"] = float(ev_w["official"]["hard"]["near"])
        head_to_head[name] = entry
        print(
            f"[DIAG 7a] {name:14s}: S={ev['official']['overall']:.4f} "
            f"(E={ev['official']['easy']['near']:.3f} M={ev['official']['medium']['near']:.3f} H={ev['official']['hard']['near']:.3f}) "
            f"exact_H={ev['official']['hard']['exact']:.3f}",
            flush=True,
        )
    print(
        f"[DIAG 7a] baseline      : S={ev_base['official']['overall']:.4f} "
        f"(E={ev_base['official']['easy']['near']:.3f} M={ev_base['official']['medium']['near']:.3f} H={ev_base['official']['hard']['near']:.3f})",
        flush=True,
    )

    bootstraps_diag = {
        "direct_minus_baseline": paired_stratified_bootstrap(
            ev_models["direct"]["near_flags"], ev_base["near_flags"], diag_data["levels"], seed=4104, role="diag_dir_vs_base"
        ),
        "direct_minus_baseline_template_grouped": template_grouped_bootstrap(
            ev_models["direct"]["near_flags"], ev_base["near_flags"], diag_data["levels"], y_cls, seed=4104, role="diag_dir_vs_base_grp"
        ),
        "augmented_minus_direct": paired_stratified_bootstrap(
            ev_models["augmented"]["near_flags"], ev_models["direct"]["near_flags"], diag_data["levels"], seed=4104, role="diag_aug_vs_dir"
        ),
        "joint_minus_augmented": paired_stratified_bootstrap(
            ev_models["joint"]["near_flags"], ev_models["augmented"]["near_flags"], diag_data["levels"], seed=4104, role="diag_jnt_vs_aug"
        ),
        "regression_minus_direct": paired_stratified_bootstrap(
            ev_models["regression"]["near_flags"], ev_models["direct"]["near_flags"], diag_data["levels"], seed=4104, role="diag_reg_vs_dir"
        ),
    }

    # Load cached training partition [0, 4128) for permutation, H4, and profile transfer refits
    tr_full = load_or_stream(
        CACHE_DIR / "train_0_4128.npz", 0, 4128, vocab, with_pert=True, pert_role="train_aug", pert_seed=4101
    )

    # 7b. Diagnostic 1 — Negative Control (Label Permutation, seed 4103)
    print("[DIAG 7b] Running label-permutation negative control (N=120 and N=4128, seed=4103)...", flush=True)
    mode_cls = int(Counter(tr_full["y_cls"].tolist()).most_common(1)[0][0])
    const_preds = [{"theta": float(vocab[mode_cls, 0]), "eps": float(vocab[mode_cls, 1]), "w0w1": float(vocab[mode_cls, 2])}] * n_diag
    ev_const = evaluate_predictions(const_preds, diag_data)

    perm_results = {
        "training_prior_constant": {
            "mode_triple": [float(x) for x in vocab[mode_cls]],
            "official": ev_const["official"],
            "r_accuracy": ev_const["r_accuracy"],
        }
    }
    for n_perm in (120, 4128):
        tr_sub = slice_partition(tr_full, 0, n_perm)
        rng_p = child_rng(4103, "perm_labels", n_perm, 0)
        y_perm = rng_p.permutation(tr_sub["y_cls"])
        m_perm = fit_classifier(
            tr_sub["X_orig"], y_perm, vocab, seed=31, use_pca=True, pca_dim=DEFAULT_PCA_DIM, maxiter=DEFAULT_MAXITER
        )
        p_perm = predict_batch(m_perm, diag_data["X_orig"])
        ev_p = evaluate_predictions(p_perm, diag_data)
        perm_results[f"permuted_direct_N{n_perm}"] = {
            "n_parents": int(n_perm),
            "official": ev_p["official"],
            "r_accuracy": ev_p["r_accuracy"],
        }
        print(f"[DIAG 7b] perm N={n_perm:4d}: S={ev_p['official']['overall']:.4f} (const prior S={ev_const['official']['overall']:.4f})", flush=True)

    # 7c. Diagnostic 2 — Measurement Dependence & Perturbation Robustness (H2 & H3)
    print("[DIAG 7c] Evaluating H2/H3 robustness across 15 measurement stress conditions...", flush=True)
    robustness = {}
    stress_near_flags = {m: {} for m in ("direct", "augmented", "joint")}
    for sname in stress_specs:
        robustness[sname] = {}
        Xs = X_stress[sname]
        for mname in ("direct", "augmented", "joint"):
            preds = predict_batch(models[mname], Xs)
            ev = evaluate_predictions(preds, diag_data)
            probs = softmax(predict_logits(models[mname], Xs), temperature=models[mname]["temperature"])
            mean_conf = float(probs.max(axis=1).mean())
            flips = float(
                np.mean(
                    [
                        (
                            abs(preds[i]["theta"] - id_preds[mname][i]["theta"]) > 1e-6
                            or abs(preds[i]["eps"] - id_preds[mname][i]["eps"]) > 1e-6
                            or abs(preds[i]["w0w1"] - id_preds[mname][i]["w0w1"]) > 1e-6
                        )
                        for i in range(n_diag)
                    ]
                )
            )
            stress_near_flags[mname][sname] = ev["near_flags"]
            robustness[sname][mname] = {
                "overall": float(ev["official"]["overall"]),
                "easy_near": float(ev["official"]["easy"]["near"]),
                "medium_near": float(ev["official"]["medium"]["near"]),
                "hard_near": float(ev["official"]["hard"]["near"]),
                "hard_exact": float(ev["official"]["hard"]["exact"]),
                "mean_dtheta_hard": float(ev["official"]["hard"]["mean_dtheta"]),
                "mean_deps_hard": float(ev["official"]["hard"]["mean_deps"]),
                "r_accuracy": float(ev["r_accuracy"]),
                "flip_rate_vs_identity": flips,
                "mean_cal_confidence": mean_conf,
            }
        print(
            f"[DIAG 7c] {sname:22s} | dir={robustness[sname]['direct']['overall']:.4f} (flip={robustness[sname]['direct']['flip_rate_vs_identity']:.3f}) "
            f"| aug={robustness[sname]['augmented']['overall']:.4f} (flip={robustness[sname]['augmented']['flip_rate_vs_identity']:.3f}) "
            f"| jnt={robustness[sname]['joint']['overall']:.4f} (flip={robustness[sname]['joint']['flip_rate_vs_identity']:.3f})",
            flush=True,
        )

    robustness_bootstraps = {}
    for sname in ("combined_oor", "b_pos0p75_oor", "a_neg0p045_oor", "d_pos0p75_oor", "res_blur", "narrow_21V"):
        robustness_bootstraps[sname] = {
            "augmented_minus_direct": paired_stratified_bootstrap(
                stress_near_flags["augmented"][sname],
                stress_near_flags["direct"][sname],
                diag_data["levels"],
                seed=4104,
                role=f"rob_{sname}_aug_dir",
            ),
            "joint_minus_augmented": paired_stratified_bootstrap(
                stress_near_flags["joint"][sname],
                stress_near_flags["augmented"][sname],
                diag_data["levels"],
                seed=4104,
                role=f"rob_{sname}_jnt_aug",
            ),
            "joint_minus_direct": paired_stratified_bootstrap(
                stress_near_flags["joint"][sname],
                stress_near_flags["direct"][sname],
                diag_data["levels"],
                seed=4104,
                role=f"rob_{sname}_jnt_dir",
            ),
        }

    # Auxiliary head evaluation on [36000, 36240)
    aux_diag = {
        "standard_scale_1x": aux_eval_with_samples(models["joint"], X_stress["identity"], X_stress["diag_std_aux"], U_diag_std),
        "unfamiliar_combined_oor": aux_eval_with_samples(models["joint"], X_stress["identity"], X_stress["combined_oor"], U_comb_oor),
    }

    # 7d. Uncertainty & calibration audit
    print("[DIAG 7d] Running uncertainty and calibration audit...", flush=True)
    uncertainty = {
        "direct_clean": calibration_and_uncertainty_audit(models["direct"], X_stress["identity"], diag_data, vocab),
        "direct_combined_oor": calibration_and_uncertainty_audit(models["direct"], X_stress["combined_oor"], diag_data, vocab),
        "joint_clean": calibration_and_uncertainty_audit(models["joint"], X_stress["identity"], diag_data, vocab),
        "joint_combined_oor": calibration_and_uncertainty_audit(models["joint"], X_stress["combined_oor"], diag_data, vocab),
    }

    # 7e. Diagnostic 3 — Unseen Interior Angle Interpolation (theta = 1.06 deg, H4)
    print("[DIAG 7e] Refitting H4 regressor from scratch excluding theta = 1.06 deg...", flush=True)
    slice_angle = 1.06
    slice_triples = vocab[np.abs(vocab[:, 0] - slice_angle) < 1e-6]
    bracketed_count = 0
    for row in slice_triples:
        has_lo = np.any((np.abs(vocab[:, 0] - 1.04) < 1e-6) & (np.abs(vocab[:, 1] - row[1]) < 1e-6) & (np.abs(vocab[:, 2] - row[2]) < 1e-6))
        has_hi = np.any((np.abs(vocab[:, 0] - 1.08) < 1e-6) & (np.abs(vocab[:, 1] - row[1]) < 1e-6) & (np.abs(vocab[:, 2] - row[2]) < 1e-6))
        if has_lo and has_hi:
            bracketed_count += 1

    tr_keep_mask = np.abs(tr_full["thetas"] - slice_angle) >= 1e-6
    diag_slice_mask = np.abs(diag_data["thetas"] - slice_angle) < 1e-6
    n_tr_keep = int(tr_keep_mask.sum())
    n_diag_slice = int(diag_slice_mask.sum())

    t_h4 = time.monotonic()
    m_h4 = fit_regressor(
        tr_full["X_orig"][tr_keep_mask],
        tr_full["thetas"][tr_keep_mask],
        tr_full["epsilons"][tr_keep_mask],
        tr_full["y_r"][tr_keep_mask],
        vocab,
        seed=31,
        X_pert=tr_full["X_pert"][tr_keep_mask],
        use_pca=True,
        pca_dim=DEFAULT_PCA_DIM,
        maxiter=DEFAULT_MAXITER,
    )
    h4_fit_sec = time.monotonic() - t_h4

    # Training-only constant predictor on non-1.06 training subset
    const_th = float(tr_full["thetas"][tr_keep_mask].mean())
    const_ep = float(tr_full["epsilons"][tr_keep_mask].mean())
    const_r = float(R_VALUES[int(Counter(tr_full["y_r"][tr_keep_mask].tolist()).most_common(1)[0][0])])

    diag_slice_sub = slice_partition(diag_data, 0, n_diag)
    for k in list(diag_slice_sub):
        if k != "gen_seconds":
            diag_slice_sub[k] = diag_slice_sub[k][diag_slice_mask]

    p_h4 = predict_batch(m_h4, diag_slice_sub["X_orig"], project_grid=False)
    p_full_reg = predict_batch(models["regression"], diag_slice_sub["X_orig"], project_grid=False)
    p_const_h4 = [{"theta": const_th, "eps": const_ep, "w0w1": const_r}] * n_diag_slice

    def slice_summary(preds_list):
        th_p = np.array([p["theta"] for p in preds_list])
        ep_p = np.array([p["eps"] for p in preds_list])
        r_p = np.array([p["w0w1"] for p in preds_list])
        dt = th_p - diag_slice_sub["thetas"]
        de = ep_p - diag_slice_sub["epsilons"]
        same_w = np.abs(r_p - diag_slice_sub["w0w1s"]) < 1e-6
        near = (np.abs(dt) <= 0.021) & (np.abs(de) <= 1.0001) & same_w
        ev_s = evaluate_predictions(preds_list, diag_slice_sub)
        return {
            "n": int(len(preds_list)),
            "weighted_near": float(ev_s["official"]["overall"]),
            "unweighted_near": float(near.mean()),
            "mean_abs_dtheta": float(np.mean(np.abs(dt))),
            "mean_signed_dtheta": float(np.mean(dt)),
            "mean_pred_theta": float(np.mean(th_p)),
            "std_pred_theta": float(np.std(th_p)),
            "mean_abs_deps": float(np.mean(np.abs(de))),
            "mean_signed_deps": float(np.mean(de)),
            "r_accuracy": float(same_w.mean()),
            "by_level": {
                lev: {
                    "n": int(ev_s["official"][lev]["n"]),
                    "near": float(ev_s["official"][lev]["near"]),
                    "mean_dtheta": float(ev_s["official"][lev]["mean_dtheta"]),
                    "mean_deps": float(ev_s["official"][lev]["mean_deps"]),
                }
                for lev in ("easy", "medium", "hard")
                if lev in ev_s["official"]
            },
        }

    h4_interpolation = {
        "excluded_angle_deg": slice_angle,
        "slice_total_triples": int(len(slice_triples)),
        "slice_bracketed_triples": int(bracketed_count),
        "slice_unsupported_triples": int(len(slice_triples) - bracketed_count),
        "train_parents_remaining": n_tr_keep,
        "train_parents_excluded": int(4128 - n_tr_keep),
        "diag_slice_parents": n_diag_slice,
        "fit_seconds": h4_fit_sec,
        "constant_predictor_values": {"theta": const_th, "eps": const_ep, "w0w1": const_r},
        "heldout_angle_regressor": slice_summary(p_h4),
        "training_only_constant": slice_summary(p_const_h4),
        "full_in_grid_regressor": slice_summary(p_full_reg),
    }
    print(
        f"[DIAG 7e] H4 theta=1.06 (n={n_diag_slice}): heldout_reg |dth|={h4_interpolation['heldout_angle_regressor']['mean_abs_dtheta']:.4f} "
        f"(mean_pred={h4_interpolation['heldout_angle_regressor']['mean_pred_theta']:.4f}), |deps|={h4_interpolation['heldout_angle_regressor']['mean_abs_deps']:.3f}, "
        f"r_acc={h4_interpolation['heldout_angle_regressor']['r_accuracy']:.3f}, near={h4_interpolation['heldout_angle_regressor']['unweighted_near']:.3f} "
        f"| const |dth|={h4_interpolation['training_only_constant']['mean_abs_dtheta']:.4f}, |deps|={h4_interpolation['training_only_constant']['mean_abs_deps']:.3f}, near={h4_interpolation['training_only_constant']['unweighted_near']:.3f}",
        flush=True,
    )

    # 7f. Diagnostic 4 — Profile Transfer (exclude 'mixed' from training, evaluate on 'mixed' diagnostic parents)
    print("[DIAG 7f] Refitting profile-transfer classifier excluding mixed profile...", flush=True)
    tr_nomix = tr_full["profiles"] != "mixed"
    diag_mix = diag_data["profiles"] == "mixed"
    t_pt = time.monotonic()
    m_nomix = fit_classifier(
        tr_full["X_orig"][tr_nomix],
        tr_full["y_cls"][tr_nomix],
        vocab,
        seed=31,
        use_pca=True,
        pca_dim=DEFAULT_PCA_DIM,
        maxiter=DEFAULT_MAXITER,
    )
    pt_fit_sec = time.monotonic() - t_pt

    diag_mix_sub = slice_partition(diag_data, 0, n_diag)
    for k in list(diag_mix_sub):
        if k != "gen_seconds":
            diag_mix_sub[k] = diag_mix_sub[k][diag_mix]

    p_nomix = predict_batch(m_nomix, diag_mix_sub["X_orig"])
    p_full_mix = predict_batch(models["direct"], diag_mix_sub["X_orig"])
    ev_nomix = evaluate_predictions(p_nomix, diag_mix_sub)
    ev_full_mix = evaluate_predictions(p_full_mix, diag_mix_sub)
    pt_boot = paired_stratified_bootstrap(
        ev_nomix["near_flags"], ev_full_mix["near_flags"], diag_mix_sub["levels"], seed=4104, role="pt_nomix_vs_full"
    )
    profile_transfer = {
        "train_parents_without_mixed": int(tr_nomix.sum()),
        "train_parents_full": 4128,
        "diag_mixed_parents": int(diag_mix.sum()),
        "fit_seconds": pt_fit_sec,
        "direct_without_mixed": {"official": ev_nomix["official"], "r_accuracy": ev_nomix["r_accuracy"]},
        "direct_with_mixed": {"official": ev_full_mix["official"], "r_accuracy": ev_full_mix["r_accuracy"]},
        "bootstrap_nomix_minus_full": pt_boot,
    }
    print(
        f"[DIAG 7f] Profile transfer (mixed n={int(diag_mix.sum())}): no_mixed S={ev_nomix['official']['overall']:.4f} "
        f"(E={ev_nomix['official']['easy']['near']:.3f} M={ev_nomix['official']['medium']['near']:.3f} H={ev_nomix['official']['hard']['near']:.3f}) "
        f"vs full S={ev_full_mix['official']['overall']:.4f}",
        flush=True,
    )

    record = dict(
        plan,
        status="complete",
        finished_utc=utc_now(),
        wall_seconds=time.monotonic() - t0,
        diag_gen_seconds=diag_gen_sec,
        peak_rss_mib=peak_rss_mib(),
        support_exclusions=support_exclusions,
        head_to_head_240=head_to_head,
        bootstraps_240=bootstraps_diag,
        permutation_control=perm_results,
        robustness_h2_h3=robustness,
        robustness_bootstraps=robustness_bootstraps,
        aux_diag_240=aux_diag,
        uncertainty_audit=uncertainty,
        h4_interpolation=h4_interpolation,
        profile_transfer=profile_transfer,
    )
    save_json(RECORDS_DIR / f"{run_id}_record.json", record)
    # Also save curated compact diagnostics JSON (stripping verbose per-sample lists only if needed; check size!)
    curated_path = Path.cwd() / "results" / "curated" / "a4" / "diagnostics.json"
    save_json(curated_path, record)
    print(f"[DIAG DONE] id={run_id} wall={record['wall_seconds']:.2f}s rss={record['peak_rss_mib']:.1f}MiB curated_bytes={curated_path.stat().st_size}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", default=None)
    args = parser.parse_args()
    run_diagnostics(args)


if __name__ == "__main__":
    main()
