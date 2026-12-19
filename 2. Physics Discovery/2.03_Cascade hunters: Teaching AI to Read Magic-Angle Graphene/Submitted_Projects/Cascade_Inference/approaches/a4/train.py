"""Training, learning-curve, and deterministic rebuild runner for approach a4."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import resource
import subprocess
import sys
import time
import uuid

from cascade_hunters.score import score as official_score
import numpy as np

from evaluation.check import REV
from src.synthetic import VERSION, training

try:
    from features import (
        FEATURE_DIM,
        PERT_STDS,
        R_VALUES,
        child_rng,
        extract_features,
        load_vocabulary,
        r_to_idx,
        sample_perturbation,
        standardize_u,
        triple_to_class_idx,
    )
    from models import (
        DEFAULT_ALPHA,
        DEFAULT_BOTTLENECK_DIM,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_LAMBDA_B,
        DEFAULT_LAMBDA_W,
        DEFAULT_MAXITER,
        DEFAULT_PCA_DIM,
        fit_classifier,
        fit_preprocessor,
        fit_regressor,
        fit_ridge_baseline,
        fit_temperature,
        load_artifact,
        predict_aux,
        predict_batch,
        predict_ridge,
        save_artifact,
    )
except ImportError:
    from approaches.a4.features import (
        FEATURE_DIM,
        PERT_STDS,
        R_VALUES,
        child_rng,
        extract_features,
        load_vocabulary,
        r_to_idx,
        sample_perturbation,
        standardize_u,
        triple_to_class_idx,
    )
    from approaches.a4.models import (
        DEFAULT_ALPHA,
        DEFAULT_BOTTLENECK_DIM,
        DEFAULT_HIDDEN_DIM,
        DEFAULT_LAMBDA_B,
        DEFAULT_LAMBDA_W,
        DEFAULT_MAXITER,
        DEFAULT_PCA_DIM,
        fit_classifier,
        fit_preprocessor,
        fit_regressor,
        fit_ridge_baseline,
        fit_temperature,
        load_artifact,
        predict_aux,
        predict_batch,
        predict_ridge,
        save_artifact,
    )

ROOT = Path.cwd()
ARTIFACTS_DIR = ROOT / "artifacts" / "a4"
CONFIGS_DIR = ROOT / "configs" / "a4"
CACHE_DIR = ROOT / "scratch" / "a4" / "cache"
RECORDS_DIR = ROOT / "scratch" / "a4" / "records"

LEARNING_CURVE_SIZES = (120, 516, 1032, 2064, 4128)
CHECK_RANGE = (12000, 12240)
CAL_RANGE = (24000, 24240)
DIAG_RANGE = (36000, 36240)


def file_sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def git_head():
    return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()


def peak_rss_mib():
    # On Linux, ru_maxrss is in KiB
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def save_json(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def stream_partition(start, stop, vocab, with_pert=True, pert_role="train_aug", pert_seed=4101):
    """Stream compressed 1,476-D features from src.synthetic.training(i) without storing raw maps."""
    n = stop - start
    X_orig = np.empty((n, FEATURE_DIM), dtype=np.float64)
    X_pert = np.empty((n, FEATURE_DIM), dtype=np.float64) if with_pert else None
    U_raw = np.empty((n, 3), dtype=np.float64) if with_pert else None
    U_std = np.empty((n, 3), dtype=np.float64) if with_pert else None
    y_cls = np.empty(n, dtype=np.int64)
    thetas = np.empty(n, dtype=np.float64)
    epsilons = np.empty(n, dtype=np.float64)
    w0w1s = np.empty(n, dtype=np.float64)
    y_r = np.empty(n, dtype=np.int64)
    levels = []
    profiles = []
    indices = np.arange(start, stop, dtype=np.int64)

    t0 = time.monotonic()
    for pos, idx in enumerate(range(start, stop)):
        sample, label = training(idx)
        X_orig[pos] = extract_features(
            sample["bias"], sample["gate"], sample["didv"], b=0.0, a=0.0, d=0.0, verify_support=True
        )
        if with_pert:
            b, a, d = sample_perturbation(idx, base_seed=pert_seed, role=pert_role, scale=1.0)
            X_pert[pos] = extract_features(
                sample["bias"], sample["gate"], sample["didv"], b=b, a=a, d=d, verify_support=True
            )
            U_raw[pos] = (b, a, d)
            U_std[pos] = standardize_u((b, a, d))
        th, ep, ww = float(label["theta"]), float(label["eps"]), float(label["w0w1"])
        y_cls[pos] = triple_to_class_idx(vocab, th, ep, ww)
        thetas[pos] = th
        epsilons[pos] = ep
        w0w1s[pos] = ww
        y_r[pos] = r_to_idx(ww)
        levels.append(str(label["level"]))
        profiles.append(str(label["profile"]))
    elapsed = time.monotonic() - t0
    out = {
        "indices": indices,
        "X_orig": X_orig,
        "y_cls": y_cls,
        "thetas": thetas,
        "epsilons": epsilons,
        "w0w1s": w0w1s,
        "y_r": y_r,
        "levels": np.array(levels),
        "profiles": np.array(profiles),
        "gen_seconds": np.array(elapsed, dtype=np.float64),
    }
    if with_pert:
        out["X_pert"] = X_pert
        out["U_raw"] = U_raw
        out["U_std"] = U_std
    return out


def load_or_stream(cache_path, start, stop, vocab, with_pert=True, pert_role="train_aug", pert_seed=4101):
    """Incrementally extend or load compressed feature cache without regenerating existing indices."""
    cache_path = Path(cache_path)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    if cache_path.is_file():
        with np.load(cache_path, allow_pickle=False) as d:
            existing = {k: np.array(d[k], copy=True) for k in d.files}
        cur_indices = existing["indices"]
        if len(cur_indices) >= (stop - start) and int(cur_indices[0]) == start and int(cur_indices[stop - start - 1]) == stop - 1:
            return slice_partition(existing, 0, stop - start)
        if int(cur_indices[0]) == start and int(cur_indices[-1]) < stop - 1:
            ext_start = int(cur_indices[-1]) + 1
            extra = stream_partition(ext_start, stop, vocab, with_pert=with_pert, pert_role=pert_role, pert_seed=pert_seed)
            merged = {}
            for k in existing:
                if k == "gen_seconds":
                    merged[k] = np.array(float(existing[k]) + float(extra[k]), dtype=np.float64)
                else:
                    merged[k] = np.concatenate([existing[k], extra[k]], axis=0)
            np.savez(cache_path, **merged)
            return merged
    data = stream_partition(start, stop, vocab, with_pert=with_pert, pert_role=pert_role, pert_seed=pert_seed)
    np.savez(cache_path, **data)
    return data


def slice_partition(data, start_pos, stop_pos):
    out = {}
    for k, v in data.items():
        if k == "gen_seconds":
            out[k] = v
        else:
            out[k] = v[start_pos:stop_pos]
    return out


def build_answers_dict(data):
    answers = {}
    for i in range(len(data["indices"])):
        pid = f"tr-{int(data['indices'][i])}"
        answers[pid] = {
            "theta": float(data["thetas"][i]),
            "eps": float(data["epsilons"][i]),
            "w0w1": float(data["w0w1s"][i]),
            "level": str(data["levels"][i]),
            "profile": str(data["profiles"][i]),
        }
    return answers


def evaluate_predictions(preds, data):
    """Compute official weighted near-hit metrics plus r accuracy, signed errors, and profile x level breakdown."""
    answers = build_answers_dict(data)
    ids = [f"tr-{int(idx)}" for idx in data["indices"]]
    sub = dict(zip(ids, preds))
    metrics = official_score(sub, answers)

    dt_signed = []
    de_signed = []
    r_correct = []
    near_flags = []
    exact_flags = []
    prof_lev = {}

    for pid, pred in zip(ids, preds):
        ans = answers[pid]
        dt = float(pred["theta"]) - float(ans["theta"])
        de = float(pred["eps"]) - float(ans["eps"])
        same_w = abs(float(pred["w0w1"]) - float(ans["w0w1"])) < 1e-6
        near = int(abs(dt) <= 0.021 and abs(de) <= 1.0001 and same_w)
        exact = int(abs(dt) < 1e-6 and abs(de) < 1e-6 and same_w)
        dt_signed.append(dt)
        de_signed.append(de)
        r_correct.append(int(same_w))
        near_flags.append(near)
        exact_flags.append(exact)
        key = f"{ans['profile']}|{ans['level']}"
        bucket = prof_lev.setdefault(key, {"n": 0, "near": 0, "exact": 0, "dtheta": [], "deps": [], "r_acc": 0})
        bucket["n"] += 1
        bucket["near"] += near
        bucket["exact"] += exact
        bucket["dtheta"].append(abs(dt))
        bucket["deps"].append(abs(de))
        bucket["r_acc"] += int(same_w)

    prof_lev_summary = {}
    for key, b in sorted(prof_lev.items()):
        prof_lev_summary[key] = {
            "n": b["n"],
            "near": b["near"] / b["n"],
            "exact": b["exact"] / b["n"],
            "mean_dtheta": float(np.mean(b["dtheta"])),
            "mean_deps": float(np.mean(b["deps"])),
            "r_acc": b["r_acc"] / b["n"],
        }

    return {
        "official": metrics,
        "r_accuracy": float(np.mean(r_correct)),
        "mean_signed_dtheta": float(np.mean(dt_signed)),
        "mean_signed_deps": float(np.mean(de_signed)),
        "profile_by_level": prof_lev_summary,
        "near_flags": np.asarray(near_flags, dtype=np.int64),
        "exact_flags": np.asarray(exact_flags, dtype=np.int64),
    }


def paired_stratified_bootstrap(near_a, near_b, levels, seed=4104, role="boot", n_boot=5000):
    """Stratified paired bootstrap 95% percentile CI for Delta S = S_a - S_b within levels."""
    rng = child_rng(seed, role, 0, 0)
    near_a = np.asarray(near_a, dtype=np.float64)
    near_b = np.asarray(near_b, dtype=np.float64)
    levels = np.asarray(levels)
    weights = {"easy": 1.0 / 6.0, "medium": 2.0 / 6.0, "hard": 3.0 / 6.0}
    idx_by_lev = {lev: np.where(levels == lev)[0] for lev in ("easy", "medium", "hard")}

    point_a = sum(weights[lev] * float(near_a[idx].mean()) for lev, idx in idx_by_lev.items())
    point_b = sum(weights[lev] * float(near_b[idx].mean()) for lev, idx in idx_by_lev.items())
    point_diff = point_a - point_b

    diffs = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        acc = 0.0
        for lev, idx in idx_by_lev.items():
            draw = rng.integers(0, len(idx), size=len(idx))
            chosen = idx[draw]
            acc += weights[lev] * (float(near_a[chosen].mean()) - float(near_b[chosen].mean()))
        diffs[b] = acc

    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {
        "seed": int(seed),
        "role": str(role),
        "n_boot": int(n_boot),
        "s_a": float(point_a),
        "s_b": float(point_b),
        "delta_s": float(point_diff),
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "std_boot": float(np.std(diffs)),
    }


def class_histogram_stats(y_cls, vocab):
    counts = np.bincount(y_cls, minlength=len(vocab))
    seen = int(np.count_nonzero(counts > 0))
    missing_idx = [int(i) for i in np.where(counts == 0)[0]]
    return {
        "seen_classes": seen,
        "total_classes": int(len(vocab)),
        "missing_count": int(len(missing_idx)),
        "min_count": int(counts.min()),
        "median_count": float(np.median(counts)),
        "max_count": int(counts.max()),
        "missing_triples": [[float(x) for x in vocab[i]] for i in missing_idx[:15]],
    }


def aux_metrics_report(model, check_data):
    """Evaluate auxiliary prediction of (b, a, d) on held-back pairs against zero-change predictor."""
    u_hat_std = predict_aux(model, check_data["X_orig"], check_data["X_pert"])
    stds = np.asarray(PERT_STDS, dtype=np.float64)
    u_hat = u_hat_std * stds[None, :]
    u_true = check_data["U_raw"]
    names = ("b_V", "a_stretch", "d_mV")
    report = {}
    for j, name in enumerate(names):
        rmse_model = float(np.sqrt(np.mean((u_hat[:, j] - u_true[:, j]) ** 2)))
        rmse_zero = float(np.sqrt(np.mean(u_true[:, j] ** 2)))
        mae_model = float(np.mean(np.abs(u_hat[:, j] - u_true[:, j])))
        mae_zero = float(np.mean(np.abs(u_true[:, j])))
        r2 = 1.0 - float(np.sum((u_hat[:, j] - u_true[:, j]) ** 2) / np.sum((u_true[:, j] - u_true[:, j].mean()) ** 2))
        corr = float(np.corrcoef(u_hat[:, j], u_true[:, j])[0, 1])
        report[name] = {
            "rmse_model": rmse_model,
            "rmse_zero": rmse_zero,
            "mae_model": mae_model,
            "mae_zero": mae_zero,
            "r2": r2,
            "pearson_r": corr,
        }
    return report


def run_pilot(args):
    run_id = args.run_id or uuid.uuid4().hex
    plan = {
        "id": run_id,
        "started_utc": utc_now(),
        "owner": "a4",
        "job": "pilot_24",
        "hypothesis": "Verify throughput, determinism, zero extrapolation, memory, and build+predict latency on 24 train + 60 check draws before learning curve.",
        "revision": git_head(),
        "dataset": REV,
        "protocol": VERSION,
        "lock_sha256": file_sha256("uv.lock"),
        "command": " ".join(sys.argv),
        "seeds": {"fit": 31, "aug": 4101},
        "train_range": [0, 24],
        "check_range": [12000, 12060],
        "status": "planned",
    }
    save_json(RECORDS_DIR / f"{run_id}_plan.json", plan)

    t0 = time.monotonic()
    vocab, _ = load_vocabulary()
    tr = stream_partition(0, 24, vocab, with_pert=True, pert_role="train_aug", pert_seed=4101)
    # Deterministic replay check on parent 0
    s0_a, l0_a = training(0)
    s0_b, l0_b = training(0)
    replay_ok = (l0_a == l0_b) and bool(np.array_equal(s0_a["didv"], s0_b["didv"]))

    chk = stream_partition(12000, 12060, vocab, with_pert=False)
    t_fit0 = time.monotonic()
    m_dir = fit_classifier(tr["X_orig"], tr["y_cls"], vocab, seed=31, pca_dim=DEFAULT_PCA_DIM, maxiter=DEFAULT_MAXITER)
    fit_sec = time.monotonic() - t_fit0

    t_pred0 = time.monotonic()
    preds_chk = predict_batch(m_dir, chk["X_orig"])
    pred_60_sec = time.monotonic() - t_pred0

    # Measure full single-map feature+predict latency on 24 raw maps
    t_raw0 = time.monotonic()
    raw_samples = [training(i)[0] for i in range(24)]
    raw_gen_24 = time.monotonic() - t_raw0
    t_inf0 = time.monotonic()
    for s in raw_samples:
        f = extract_features(s["bias"], s["gate"], s["didv"], verify_support=False)
        _ = predict_batch(m_dir, f[None, :])[0]
    inf_24_sec = time.monotonic() - t_inf0

    m_ridge = fit_ridge_baseline(tr["X_orig"], tr["y_cls"], vocab)
    ridge_arr = predict_ridge(m_ridge, chk["X_orig"])
    ridge_preds = [{"theta": float(r[0]), "eps": float(r[1]), "w0w1": float(r[2])} for r in ridge_arr]

    ev_dir = evaluate_predictions(preds_chk, chk)
    ev_ridge = evaluate_predictions(ridge_preds, chk)

    total_sec = time.monotonic() - t0
    ms_per_draw = 1000.0 * float(tr["gen_seconds"]) / 24.0
    proj_4128_gen_sec = (ms_per_draw / 1000.0) * 4128.0
    proj_240_pred_sec = (inf_24_sec / 24.0) * 240.0

    record = dict(
        plan,
        status="complete",
        finished_utc=utc_now(),
        wall_seconds=total_sec,
        peak_rss_mib=peak_rss_mib(),
        replay_ok=replay_ok,
        train_gen_seconds=float(tr["gen_seconds"]),
        ms_per_parent_paired=ms_per_draw,
        check_gen_seconds=float(chk["gen_seconds"]),
        fit_seconds=fit_sec,
        pred_60_features_seconds=pred_60_sec,
        infer_24_raw_maps_seconds=inf_24_sec,
        projected_4128_gen_seconds=proj_4128_gen_sec,
        projected_240_predict_seconds=proj_240_pred_sec,
        class_coverage=class_histogram_stats(tr["y_cls"], vocab),
        direct_check_60={"official": ev_dir["official"], "r_accuracy": ev_dir["r_accuracy"]},
        ridge_check_60={"official": ev_ridge["official"], "r_accuracy": ev_ridge["r_accuracy"]},
        opt_info=m_dir["opt_info"],
    )
    save_json(RECORDS_DIR / f"{run_id}_record.json", record)
    print(json.dumps(record, indent=2, sort_keys=True))


def run_learning_curve(args):
    run_id = args.run_id or uuid.uuid4().hex
    plan = {
        "id": run_id,
        "started_utc": utc_now(),
        "owner": "a4",
        "job": "learning_curve_direct",
        "hypothesis": "Evaluate nested direct classifier across N in {120, 516, 1032, 2064, 4128} on fixed 240 internal checks [12000, 12240) and lock N_locked by predeclared stopping rule.",
        "revision": git_head(),
        "dataset": REV,
        "protocol": VERSION,
        "lock_sha256": file_sha256("uv.lock"),
        "command": " ".join(sys.argv),
        "seeds": {"fit": 31, "aug": 4101},
        "planned_sizes": list(LEARNING_CURVE_SIZES),
        "check_range": list(CHECK_RANGE),
        "cal_range": list(CAL_RANGE),
        "stopping_rule": "Stop at 4128 or after two successive weighted gains < 0.01 once all 86 classes have appeared, or if forecast threatens budget headroom; lock last feasible prefix under rule.",
        "status": "planned",
    }
    save_json(RECORDS_DIR / f"{run_id}_plan.json", plan)

    t0 = time.monotonic()
    vocab, _ = load_vocabulary()

    # Verify partition disjointness explicitly
    sets = [
        set(range(0, max(LEARNING_CURVE_SIZES))),
        set(range(*CHECK_RANGE)),
        set(range(*CAL_RANGE)),
        set(range(*DIAG_RANGE)),
    ]
    for i in range(len(sets)):
        for j in range(i + 1, len(sets)):
            assert sets[i].isdisjoint(sets[j]), "Partition overlap detected!"

    check_data = load_or_stream(
        CACHE_DIR / "check_12000_12240.npz", CHECK_RANGE[0], CHECK_RANGE[1], vocab, with_pert=True, pert_role="check_aug", pert_seed=4101
    )
    cal_data = load_or_stream(
        CACHE_DIR / "cal_24000_24240.npz", CAL_RANGE[0], CAL_RANGE[1], vocab, with_pert=False
    )

    curve_points = []
    consecutive_small_gains = 0
    prev_s = None
    prev_all_seen = False
    locked_model = None
    locked_n = None
    stop_reason = "reached_max_N_4128"

    for n in LEARNING_CURVE_SIZES:
        step_t0 = time.monotonic()
        tr = load_or_stream(
            CACHE_DIR / "train_0_4128.npz", 0, n, vocab, with_pert=True, pert_role="train_aug", pert_seed=4101
        )
        gen_cum = float(tr["gen_seconds"])
        cov = class_histogram_stats(tr["y_cls"], vocab)

        fit_t0 = time.monotonic()
        model = fit_classifier(
            tr["X_orig"],
            tr["y_cls"],
            vocab,
            seed=31,
            use_pca=True,
            pca_dim=DEFAULT_PCA_DIM,
            hidden_dim=DEFAULT_HIDDEN_DIM,
            bottleneck_dim=DEFAULT_BOTTLENECK_DIM,
            lambda_w=DEFAULT_LAMBDA_W,
            lambda_b=DEFAULT_LAMBDA_B,
            maxiter=DEFAULT_MAXITER,
        )
        fit_sec = time.monotonic() - fit_t0

        pred_t0 = time.monotonic()
        preds = predict_batch(model, check_data["X_orig"])
        pred_sec = time.monotonic() - pred_t0
        ev = evaluate_predictions(preds, check_data)

        ridge_t0 = time.monotonic()
        m_ridge = fit_ridge_baseline(tr["X_orig"], tr["y_cls"], vocab, prep=model["prep"])
        ridge_arr = predict_ridge(m_ridge, check_data["X_orig"])
        ridge_preds = [{"theta": float(r[0]), "eps": float(r[1]), "w0w1": float(r[2])} for r in ridge_arr]
        ev_ridge = evaluate_predictions(ridge_preds, check_data)
        ridge_sec = time.monotonic() - ridge_t0

        cur_s = float(ev["official"]["overall"])
        gain = None if prev_s is None else (cur_s - prev_s)
        if prev_all_seen and gain is not None:
            if gain < 0.01:
                consecutive_small_gains += 1
            else:
                consecutive_small_gains = 0

        point = {
            "n_parents": int(n),
            "class_coverage": cov,
            "gen_seconds_cumulative": gen_cum,
            "fit_seconds": fit_sec,
            "pred_240_features_seconds": pred_sec,
            "peak_rss_mib": peak_rss_mib(),
            "opt_info": model["opt_info"],
            "direct_metrics": {
                "official": ev["official"],
                "r_accuracy": ev["r_accuracy"],
                "mean_signed_dtheta": ev["mean_signed_dtheta"],
                "mean_signed_deps": ev["mean_signed_deps"],
                "profile_by_level": ev["profile_by_level"],
            },
            "ridge_reference_overall": float(ev_ridge["official"]["overall"]),
            "ridge_fit_seconds": ridge_sec,
            "delta_s_from_prev": gain,
            "consecutive_small_gains_after_full_coverage": int(consecutive_small_gains),
        }
        curve_points.append(point)
        locked_model = model
        locked_n = int(n)
        print(
            f"[LC] N={n:4d} seen={cov['seen_classes']:2d}/86 S={cur_s:.4f} "
            f"(easy={ev['official']['easy']['near']:.3f} med={ev['official']['medium']['near']:.3f} "
            f"hard={ev['official']['hard']['near']:.3f}) ridge={ev_ridge['official']['overall']:.4f} "
            f"fit={fit_sec:.2f}s step_wall={time.monotonic()-step_t0:.2f}s rss={peak_rss_mib():.1f}MiB",
            flush=True,
        )

        prev_s = cur_s
        prev_all_seen = cov["seen_classes"] == len(vocab)

        if consecutive_small_gains >= 2:
            stop_reason = f"two_successive_gains_below_0.01_at_N_{n}"
            break

    # Fit scalar temperature on disjoint calibration split [24000, 24240)
    T_opt, nll_before, nll_after = fit_temperature(locked_model, cal_data["X_orig"], cal_data["y_cls"])
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    direct_path = ARTIFACTS_DIR / "direct_s31.npz"
    save_artifact(direct_path, locked_model)
    direct_sha = file_sha256(direct_path)

    record = dict(
        plan,
        status="complete",
        finished_utc=utc_now(),
        wall_seconds=time.monotonic() - t0,
        peak_rss_mib=peak_rss_mib(),
        n_locked=locked_n,
        stop_reason=stop_reason,
        curve=curve_points,
        direct_calibration={"temperature": T_opt, "cal_nll_before": nll_before, "cal_nll_after": nll_after},
        direct_artifact={"file": direct_path.name, "sha256": direct_sha, "bytes": direct_path.stat().st_size},
    )
    save_json(RECORDS_DIR / f"{run_id}_record.json", record)
    print(f"[LC DONE] N_locked={locked_n} stop_reason={stop_reason} T={T_opt:.4f} sha256={direct_sha}", flush=True)


def fit_all_variants(args):
    run_id = args.run_id or uuid.uuid4().hex
    n_locked = int(args.n_locked)
    plan = {
        "id": run_id,
        "started_utc": utc_now(),
        "owner": "a4",
        "job": "fit_matched_variants",
        "hypothesis": f"Fit matched direct, augmented, joint, regression, representation, and repeat(seed=73) models on locked prefix [0, {n_locked}), calibrate temperatures on [24000, 24240), audit H2 aux coupling on [12000, 12240), and write all 6 configs/a4/*.json before first A4 tune look.",
        "revision": git_head(),
        "dataset": REV,
        "protocol": VERSION,
        "lock_sha256": file_sha256("uv.lock"),
        "command": " ".join(sys.argv),
        "n_locked": n_locked,
        "seeds": {"primary": 31, "repeat": 73, "aug": 4101, "bootstrap": 4104},
        "train_range": [0, n_locked],
        "check_range": list(CHECK_RANGE),
        "cal_range": list(CAL_RANGE),
        "status": "planned",
    }
    save_json(RECORDS_DIR / f"{run_id}_plan.json", plan)

    t0 = time.monotonic()
    vocab, _ = load_vocabulary()
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
    CONFIGS_DIR.mkdir(parents=True, exist_ok=True)

    tr = load_or_stream(
        CACHE_DIR / "train_0_4128.npz", 0, n_locked, vocab, with_pert=True, pert_role="train_aug", pert_seed=4101
    )
    check_data = load_or_stream(
        CACHE_DIR / "check_12000_12240.npz", CHECK_RANGE[0], CHECK_RANGE[1], vocab, with_pert=True, pert_role="check_aug", pert_seed=4101
    )
    cal_data = load_or_stream(
        CACHE_DIR / "cal_24000_24240.npz", CAL_RANGE[0], CAL_RANGE[1], vocab, with_pert=False
    )

    # Fit shared PCA preprocessor once on unmodified training features [0, n_locked)
    prep_pca = fit_preprocessor(tr["X_orig"], use_pca=True, pca_dim=DEFAULT_PCA_DIM)
    prep_raw = fit_preprocessor(tr["X_orig"], use_pca=False)

    variants = {}
    models = {}
    evals = {}

    specs = [
        ("direct", "direct_s31.npz", 31, "classifier", False, 0.0, True),
        ("augmented", "augmented_s31.npz", 31, "classifier", True, 0.0, True),
        ("joint", "joint_s31.npz", 31, "classifier", True, DEFAULT_ALPHA, True),
        ("regression", "regression_s31.npz", 31, "regressor", True, 0.0, True),
        ("representation", "representation_s31.npz", 31, "classifier", False, 0.0, False),
        ("repeat", "repeat_s73.npz", 73, "classifier", False, 0.0, True),
    ]

    for name, fname, seed, mode, paired, alpha, use_pca in specs:
        t_v = time.monotonic()
        prep = prep_pca if use_pca else prep_raw
        if mode == "classifier":
            model = fit_classifier(
                tr["X_orig"],
                tr["y_cls"],
                vocab,
                seed=seed,
                X_pert=tr["X_pert"] if paired else None,
                U_std=tr["U_std"] if (paired and alpha > 0.0) else None,
                alpha=alpha,
                use_pca=use_pca,
                prep=prep,
                maxiter=DEFAULT_MAXITER,
            )
            T_opt, nll_b, nll_a = fit_temperature(model, cal_data["X_orig"], cal_data["y_cls"])
            cal_info = {"temperature": T_opt, "cal_nll_before": nll_b, "cal_nll_after": nll_a}
        else:
            model = fit_regressor(
                tr["X_orig"],
                tr["thetas"],
                tr["epsilons"],
                tr["y_r"],
                vocab,
                seed=seed,
                X_pert=tr["X_pert"] if paired else None,
                use_pca=use_pca,
                prep=prep,
                maxiter=DEFAULT_MAXITER,
            )
            cal_info = None
        fit_sec = time.monotonic() - t_v
        art_path = ARTIFACTS_DIR / fname
        save_artifact(art_path, model)
        art_sha = file_sha256(art_path)

        preds = predict_batch(model, check_data["X_orig"], project_grid=False)
        ev = evaluate_predictions(preds, check_data)
        extra = {}
        if mode == "regressor":
            preds_proj = predict_batch(model, check_data["X_orig"], project_grid=True)
            ev_proj = evaluate_predictions(preds_proj, check_data)
            extra["projected_check_240"] = {
                "official": ev_proj["official"],
                "r_accuracy": ev_proj["r_accuracy"],
            }
        if name == "joint":
            extra["aux_check_240"] = aux_metrics_report(model, check_data)

        models[name] = model
        evals[name] = ev
        variants[name] = {
            "seed": seed,
            "mode": mode,
            "paired_views": paired,
            "alpha": alpha,
            "use_pca": use_pca,
            "d_in": prep["d_in"],
            "fit_seconds": fit_sec,
            "opt_info": model["opt_info"],
            "calibration": cal_info,
            "artifact": {"file": fname, "sha256": art_sha, "bytes": art_path.stat().st_size},
            "check_240": {
                "official": ev["official"],
                "r_accuracy": ev["r_accuracy"],
                "mean_signed_dtheta": ev["mean_signed_dtheta"],
                "mean_signed_deps": ev["mean_signed_deps"],
                "profile_by_level": ev["profile_by_level"],
            },
            **extra,
        }
        print(
            f"[FIT] {name:14s} seed={seed} S_chk240={ev['official']['overall']:.4f} "
            f"(E={ev['official']['easy']['near']:.3f} M={ev['official']['medium']['near']:.3f} H={ev['official']['hard']['near']:.3f}) "
            f"fit={fit_sec:.2f}s sha={art_sha[:12]}",
            flush=True,
        )

    # Verify auxiliary loss actually changed shared bottleneck parameters vs augmented (alpha=0)
    shared_weight_diffs = {
        k: float(np.linalg.norm(models["joint"][k] - models["augmented"][k])) for k in ("W0", "W1", "b1", "W2", "b2", "Wy", "by")
    }
    shared_weight_diffs["encoder_total_l2"] = float(
        math.sqrt(sum(shared_weight_diffs[k] ** 2 for k in ("W0", "W1", "b1", "W2", "b2")))
    )

    # Paired bootstrap on [12000, 12240) for key internal contrasts
    levels = check_data["levels"]
    bootstraps = {
        "augmented_minus_direct": paired_stratified_bootstrap(
            evals["augmented"]["near_flags"], evals["direct"]["near_flags"], levels, seed=4104, role="chk_aug_vs_dir"
        ),
        "joint_minus_augmented": paired_stratified_bootstrap(
            evals["joint"]["near_flags"], evals["augmented"]["near_flags"], levels, seed=4104, role="chk_jnt_vs_aug"
        ),
        "joint_minus_direct": paired_stratified_bootstrap(
            evals["joint"]["near_flags"], evals["direct"]["near_flags"], levels, seed=4104, role="chk_jnt_vs_dir"
        ),
        "regression_minus_direct": paired_stratified_bootstrap(
            evals["regression"]["near_flags"], evals["direct"]["near_flags"], levels, seed=4104, role="chk_reg_vs_dir"
        ),
        "representation_minus_direct": paired_stratified_bootstrap(
            evals["representation"]["near_flags"], evals["direct"]["near_flags"], levels, seed=4104, role="chk_rep_vs_dir"
        ),
        "repeat_minus_direct": paired_stratified_bootstrap(
            evals["repeat"]["near_flags"], evals["direct"]["near_flags"], levels, seed=4104, role="chk_r73_vs_dir"
        ),
    }

    # Write all 6 canonical configs/a4/<variant>.json
    plan_descriptions = {
        "direct": f"Look 2 (eligible, seed 31): Direct shared-bottleneck classifier on N={n_locked} unmodified cascade-v1 parents [0,{n_locked}) with 112-D PCA compression. Comparator: baseline/official. Predeclared in notes/a4/ledger.md.",
        "augmented": f"Look 3 (eligible, seed 31): Matched shared-bottleneck classifier on N={n_locked} paired views (X, T_u X) with alpha=0.0 (calibration augmentation alone). Comparator: baseline/official and a4/direct. Predeclared in notes/a4/ledger.md.",
        "joint": f"Look 4 (eligible, seed 31): Matched shared-bottleneck classifier on N={n_locked} paired views with auxiliary supervision alpha=0.5 predicting standardized (b,a,d) from h(X')-h(X) (tests H2 vs a4/augmented). Comparator: baseline/official and a4/augmented. Predeclared in notes/a4/ledger.md.",
        "regression": f"Look 5 (eligible, seed 31): Continuous Huber regressor on scaled (theta/0.02, eps/1.0) plus discrete w0w1 classifier on N={n_locked} paired views. Comparator: baseline/official and classifiers. Predeclared in notes/a4/ledger.md.",
        "representation": f"Look 6 (diagnostic only, seed 31): Uncompressed 1,476-D shared-bottleneck classifier (PCA removed) on N={n_locked} unmodified parents. Diagnostic ablation of a4/direct compression. Predeclared in notes/a4/ledger.md.",
        "repeat": f"Look 7 (diagnostic only, seed 73): Stochastic initialization repeat of first eligible variant a4/direct on N={n_locked} unmodified parents. Measures seed sensitivity only. Predeclared in notes/a4/ledger.md.",
    }
    if not args.no_write_configs:
        for name, v in variants.items():
            cfg = {
                "plan": plan_descriptions[name],
                "seed": int(v["seed"]),
                "params": {"artifact": v["artifact"]["file"]},
                "files": {v["artifact"]["file"]: v["artifact"]["sha256"]},
            }
            save_json(CONFIGS_DIR / f"{name}.json", cfg)

    record = dict(
        plan,
        status="complete",
        finished_utc=utc_now(),
        wall_seconds=time.monotonic() - t0,
        peak_rss_mib=peak_rss_mib(),
        variants=variants,
        joint_vs_augmented_weight_diffs=shared_weight_diffs,
        check_240_bootstraps=bootstraps,
    )
    save_json(RECORDS_DIR / f"{run_id}_record.json", record)
    print(f"[VARIANTS DONE] wall={record['wall_seconds']:.2f}s encoder_diff={shared_weight_diffs['encoder_total_l2']:.4f}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_pilot = sub.add_parser("pilot")
    p_pilot.add_argument("--run-id", default=None)

    p_lc = sub.add_parser("learning-curve")
    p_lc.add_argument("--run-id", default=None)

    p_fit = sub.add_parser("fit-variants")
    p_fit.add_argument("--n-locked", type=int, required=True)
    p_fit.add_argument("--run-id", default=None)
    p_fit.add_argument("--no-write-configs", action="store_true")

    args = parser.parse_args()
    if args.cmd == "pilot":
        run_pilot(args)
    elif args.cmd == "learning-curve":
        run_learning_curve(args)
    elif args.cmd == "fit-variants":
        fit_all_variants(args)


if __name__ == "__main__":
    main()
