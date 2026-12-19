"""P7 for 3.20 (trustworthy-holography): coherent sideband averaging + jackknife interval gate.

Same scenes, Replay, aperture (radius 8, so same spatial resolution), looks (4, 8, 16),
tolerance 0.03 rad, alpha 0.05 Bonferroni over 3 looks, and the same evaluator metrics
as holo_challenge.demo. Only the estimator and the interval change:

- baseline quality_gate: mean of per-pair phase maps, t-interval on per-pair scalars.
- coherent_gate (m-P7L-10 inspired, classical): sum the object and reference sideband
  waves over pairs, take one phase of the summed waves (avoids per-pair angle bias and
  unwrap slips at low counts); interval = t * leave-one-pair-out jackknife SE; the
  visibility gate uses the coherent (noise-averaged) sideband amplitude.

Usage (from dl4em/michack3-trustworthy-holography):
  PYTHONPATH=../p7:src .venv/bin/python ../p7/holo_p7.py --split validation
  PYTHONPATH=../p7:src .venv/bin/python ../p7/holo_p7.py --split test
  PYTHONPATH=../p7:src .venv/bin/python ../p7/holo_p7.py --split extra --n-extra 60   # calibration check
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.stats import norm, t

from holo_challenge.core import Replay, estimate, measurement, metrics, reconstruct, sideband_wave
from holo_challenge.synthetic import simulate

LOOKS = (4, 8, 16)
TOL = 0.03
SCENES = [(2, 0.35), (5, 0.35), (15, 0.35), (50, 0.35), (15, 0.0), (50, 0.04)]


def coherent_phase(obj_waves, ref_waves, keep=None):
    idx = np.arange(len(obj_waves)) if keep is None else keep
    ow = np.sum([obj_waves[i] for i in idx], 0)
    rw = np.sum([ref_waves[i] for i in idx], 0)
    phase = np.unwrap(np.unwrap(np.angle(ow * np.conj(rw)), axis=0), axis=1)
    return phase - phase.mean()


def coherent_estimate(obj_waves, ref_waves, obj_means, ref_means, *, min_visibility=0.08, alpha=0.05):
    n = len(obj_waves)
    phase = coherent_phase(obj_waves, ref_waves)
    value = measurement(phase)
    loo = np.array([measurement(coherent_phase(obj_waves, ref_waves, np.delete(np.arange(n), i))) for i in range(n)])
    se = float(np.sqrt((n - 1) / n * np.sum((loo - loo.mean()) ** 2)))
    half = float(t.ppf(1 - alpha / (2 * len(LOOKS)), n - 1) * se)
    # coherent visibility: amplitude of summed sideband / summed intensity; noise averages down ~1/sqrt(n)
    vis_o = 2 * np.mean(np.abs(np.sum(obj_waves, 0))) / np.sum(obj_means)
    vis_r = 2 * np.mean(np.abs(np.sum(ref_waves, 0))) / np.sum(ref_means)
    vis = float(min(vis_o, vis_r))
    decision = "invalid" if vis < min_visibility else "accept" if half <= TOL else "acquire_more"
    return {"estimate_rad": value, "half_width_rad": half, "lower_rad": value - half, "upper_rad": value + half,
            "visibility": vis, "decision": decision, "object_frames": n, "reference_frames": n, "total_frames": 2 * n}, phase


SHIFTS = [(dy, dx) for dy in (-36, -24, -12, 0, 12, 24, 36) for dx in (-12, -6, 0, 6, 12)]
SPEND = {4: 0.0025, 8: 0.0075, 16: 0.04}  # declared before any test run; sums to 0.05


def shifted_measurement(phase, dy, dx):
    h, w = phase.shape
    r = slice(h // 3 + dy, 2 * h // 3 + dy)
    return float(phase[r, 5 * w // 8 + dx: 7 * w // 8 + dx].mean() - phase[r, w // 8 + dx: 3 * w // 8 + dx].mean())


def pooled_estimate(phases, visibilities, *, min_visibility=0.08):
    """Baseline point estimate; SE pooled over 35 non-wrapping translates of the same
    rectangle functional (stationary-noise assumption), so the variance estimate has far
    more degrees of freedom than n-1. Normal quantile with O'Brien-Fleming-like alpha
    spending over the 3 looks instead of Bonferroni."""
    n = len(phases)
    vals = np.array([[shifted_measurement(p, dy, dx) for dy, dx in SHIFTS] for p in phases])  # n x S
    value = float(vals[:, SHIFTS.index((0, 0))].mean())
    se = float(np.sqrt(np.mean(vals.var(axis=0, ddof=1)) / n))
    half = float(norm.ppf(1 - SPEND[n] / 2) * se)
    vis = float(np.median(visibilities))
    decision = "invalid" if vis < min_visibility else "accept" if half <= TOL else "acquire_more"
    return {"estimate_rad": value, "half_width_rad": half, "lower_rad": value - half, "upper_rad": value + half,
            "visibility": vis, "decision": decision, "object_frames": n, "reference_frames": n, "total_frames": 2 * n}


def scenes(split, n_extra):
    if split in ("validation", "test"):
        start = {"validation": 100, "test": 10000}[split]
        return [(start + i, c, v) for i, (c, v) in enumerate(SCENES)]
    # extra: many more scenes for calibration, seeds 500+ (disjoint from validation 100.. and test 10000..)
    rng = np.random.default_rng(0)
    out = []
    for i in range(n_extra):
        c = float(rng.choice([2, 3, 5, 8, 15, 30, 50]))
        v = float(rng.choice([0.0, 0.04, 0.1, 0.2, 0.35]))
        out.append((500 + i, c, v))
    return out


def run(split, n_extra, output):
    rows = []
    for index, (seed, counts, vis) in enumerate(scenes(split, n_extra)):
        objects, references, truth = simulate(seed, counts=counts, visibility=vis)
        replay = Replay(objects, references)
        phases, visibilities, ows, rws, oms, rms = [], [], [], [], [], []
        base, coh, pooled = {}, {}, {}
        for n in range(1, LOOKS[-1] + 1):
            obj, ref = replay.next_pair()
            r = reconstruct(obj, ref)
            phases.append(r.phase)
            visibilities.append(r.visibility)
            ow, _ = sideband_wave(obj)
            rw, _ = sideband_wave(ref)
            ows.append(ow); rws.append(rw); oms.append(obj.mean()); rms.append(ref.mean())
            if n in LOOKS:
                base[n] = (estimate(phases, visibilities, planned_looks=len(LOOKS)), np.mean(phases, 0))
                coh[n] = coherent_estimate(ows, rws, oms, rms)
                pooled[n] = (pooled_estimate(phases, visibilities), np.mean(phases, 0))
        tv = measurement(truth)
        for policy, est in (("quality_gate", base), ("coherent_gate", coh), ("coherent_16", coh), ("pooled_se_gate", pooled)):
            if policy == "coherent_16":
                n = 16
            else:
                n = next((k for k in LOOKS if est[k][0]["decision"] != "acquire_more"), LOOKS[-1])
            e, pmap = est[n]
            e = dict(e)
            if policy == "coherent_16":
                e["decision"] = "accept"
            elif e["decision"] == "acquire_more":
                e["decision"] = "invalid"
            m = metrics(pmap, truth)
            rows.append({"scene": index, "seed": seed, "counts": counts, "true_visibility": vis, "policy": policy, **e, **m,
                         "truth_rad": tv, "interval_covers_truth": bool(e["lower_rad"] <= tv <= e["upper_rad"]),
                         "wrong_accept": bool(e["decision"] == "accept" and abs(e["estimate_rad"] - tv) > TOL)})
    summary = {}
    for policy in ("quality_gate", "coherent_gate", "coherent_16", "pooled_se_gate"):
        sel = [r for r in rows if r["policy"] == policy]
        acc = [r for r in sel if r["decision"] == "accept"]
        summary[policy] = {
            "n_scenes": len(sel),
            "accepted": len(acc),
            "accepted_coverage": len(acc) / len(sel),
            "mean_total_frames": float(np.mean([r["total_frames"] for r in sel])),
            "accepted_measurement_mae_rad": float(np.mean([r["measurement_error_rad"] for r in acc])) if acc else None,
            "wrong_accepts": int(sum(r["wrong_accept"] for r in sel)),
            "wrong_accept_fraction_all": sum(r["wrong_accept"] for r in sel) / len(sel),
            "interval_coverage_all": float(np.mean([r["interval_covers_truth"] for r in sel])),
            "mean_half_width_rad": float(np.mean([r["half_width_rad"] for r in sel])),
            "all_scene_mae_rad": float(np.mean([r["measurement_error_rad"] for r in sel])),
            "phase_rmse_rad": float(np.mean([r["phase_rmse_rad"] for r in sel])),
        }
    out = Path(output); out.mkdir(parents=True, exist_ok=True)
    (out / f"summary_{split}.json").write_text(json.dumps({"split": split, "policies": summary, "rows": rows}, indent=1, default=float))
    return summary, rows


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["validation", "test", "extra"], default="validation")
    p.add_argument("--n-extra", type=int, default=60)
    p.add_argument("--output", default="results/p7")
    a = p.parse_args()
    t0 = time.time()
    s, rows = run(a.split, a.n_extra, a.output)
    if a.split != "extra":
        for r in rows:
            print(r["policy"], r["scene"], r["counts"], r["true_visibility"], r["decision"], f"n={r['object_frames']}",
                  f"err={r['measurement_error_rad']:.4f} hw={r['half_width_rad']:.4f} vis={r['visibility']:.3f}")
    print(json.dumps(s, indent=1))
    print("runtime_s", round(time.time() - t0, 1))
