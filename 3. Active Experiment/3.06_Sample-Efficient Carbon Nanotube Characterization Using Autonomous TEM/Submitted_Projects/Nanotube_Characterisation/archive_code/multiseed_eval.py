"""Rigorous multi-seed evaluation .

Runs the agent on the eval split across several seeds and policies, reporting
mean W1 with bootstrap confidence intervals, W1-vs-instrument-time curves, and
a comparison of the current prior/update choices.  Everything that selects a
model (mixture constants) is fitted on *training* only, so eval is a held-out
check.

Writes:
  output/results_data/multiseed_eval.json        (aggregates + CIs)
  output/results_data/multiseed_per_specimen.csv (per-specimen, per-seed W1)

Run (needs a built temtwin and the dataset):
  python3 archive_code/multiseed_eval.py --cnt-data ~/repositories/cab-ucf/tem_cnt_data \
      --seeds 11 19 23 --frames 12
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "solution"))

from prior import (fit_mixture_prior, predict_mixture_prior, reactor_log,  # noqa: E402
                   reference_quantiles, posterior_update)
import agent as A                                                           # noqa: E402


def w1(q, target):
    return float(np.abs(np.asarray(q) - np.asarray(target)).mean())


def bootstrap_ci(values, reps=2000, seed=0):
    v = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    means = v[rng.integers(0, len(v), size=(reps, len(v)))].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cnt-data", type=Path, required=True)
    ap.add_argument("--seeds", type=int, nargs="+", default=[11, 19, 23])
    ap.add_argument("--frames", type=int, default=12)
    ap.add_argument("--pixels", type=int, default=384)
    ap.add_argument("--samples", nargs="+")
    ap.add_argument("--detector", choices=("protocol", "legacy"), default="protocol")
    ap.add_argument("--voltage-kv", type=float, choices=(80.0, 60.0), default=80.0)
    args = ap.parse_args()

    # Model selection on training only.
    model = fit_mixture_prior(args.cnt_data / "train")
    print(f"mixture training W1 = {model['train_w1_nm']:.3f} nm  params={model['params']}",
          flush=True)

    paths = sorted((args.cnt_data / "eval").glob("S*.toml"), key=lambda p: int(p.stem[1:]))
    if args.samples:
        paths = [p for p in paths if p.stem in args.samples]

    # policy label -> (agent policy, update mode)
    configs = {
        "prior": ("prior", "cdf"),
        "active_cdf": ("active", "cdf"),
        "active_posterior": ("active", "posterior"),
        "fixed": ("fixed", "cdf"),
    }

    rows = []           # per (specimen, seed, config)
    curves = {c: [] for c in configs}   # (time, w1) samples for W1-vs-time
    for path in paths:
        target = reference_quantiles(path)
        log = reactor_log(path.read_text().splitlines()[0])
        prior = predict_mixture_prior(model, log)
        for seed in args.seeds:
            for cname, (policy, upd) in configs.items():
                if policy == "prior":
                    rows.append({"specimen": path.stem, "seed": seed, "config": cname,
                                 "w1_nm": w1(prior, target), "time_s": 0.0, "frames": 0,
                                 "tubes": 0, "detection_fields": 0})
                    curves[cname].append((0.0, w1(prior, target)))
                    continue
                scope, _ = A.open_specimen(path, args.pixels, seed)
                posterior_fn = None
                if upd == "posterior":
                    posterior_fn = (lambda obs, _l=log: posterior_update(model, _l, obs,
                                                                         confidence_floor=0.5))
                dist, records, measurements = A.experiment(
                    scope, prior, policy=policy, frames=args.frames, seed=seed,
                    posterior=posterior_fn, detector=args.detector,
                    voltage_v=args.voltage_kv * 1000.0)
                final_t = records[-1][0]
                n_tubes = len(measurements)
                n_detection_frames = len({m["frame"] for m in measurements})
                rows.append({"specimen": path.stem, "seed": seed, "config": cname,
                             "w1_nm": w1(dist, target), "time_s": final_t,
                             "frames": len(records) - 1, "tubes": n_tubes,
                             "detection_frames": n_detection_frames})
                for (t, q, *_rest) in records:
                    curves[cname].append((float(t), w1(q, target)))
            print(f"{path.stem} seed {seed} done", flush=True)

    # Aggregate: mean W1 per config with bootstrap CI (averaged per specimen first).
    agg = {}
    for cname in configs:
        # mean over seeds per specimen, then over specimens
        per_spec = {}
        for r in rows:
            if r["config"] == cname:
                per_spec.setdefault(r["specimen"], []).append(r["w1_nm"])
        spec_means = [float(np.mean(v)) for v in per_spec.values()]
        lo, hi = bootstrap_ci(spec_means)
        config_rows = [r for r in rows if r["config"] == cname]
        times = [r["time_s"] for r in config_rows]
        tubes = [r["tubes"] for r in config_rows]
        detection_frames = [r["detection_frames"] for r in config_rows]
        agg[cname] = {"mean_w1_nm": round(float(np.mean(spec_means)), 4),
                      "median_w1_nm": round(float(np.median(spec_means)), 4),
                      "ci95_nm": [round(lo, 4), round(hi, 4)],
                      "mean_time_s": round(float(np.mean(times)), 2),
                      "mean_tubes": round(float(np.mean(tubes)), 3),
                      "mean_detection_frames": round(float(np.mean(detection_frames)), 3),
                      "zero_tube_runs": int(sum(t == 0 for t in tubes)),
                      "n_runs": len(config_rows),
                      "n_specimens": len(spec_means), "n_seeds": len(args.seeds)}

    # Paired delta: active_posterior vs active_cdf (same specimens/seeds).
    def paired(ca, cb):
        da = {(r["specimen"], r["seed"]): r["w1_nm"] for r in rows if r["config"] == ca}
        db = {(r["specimen"], r["seed"]): r["w1_nm"] for r in rows if r["config"] == cb}
        keys = sorted(set(da) & set(db))
        diffs = [da[k] - db[k] for k in keys]
        lo, hi = bootstrap_ci(diffs)
        return {"mean_delta_nm": round(float(np.mean(diffs)), 4), "ci95_nm": [round(lo, 4), round(hi, 4)]}

    # W1-vs-time curve: bin times and average.
    def curve(cname, edges=(0, 5, 10, 15, 20, 25, 30, 1e9)):
        pts = curves[cname]
        out = []
        for lo, hi in zip(edges, edges[1:]):
            vals = [v for t, v in pts if lo <= t < hi]
            if vals:
                out.append({"t_lo": lo, "mean_w1_nm": round(float(np.mean(vals)), 4), "n": len(vals)})
        return out

    result = {
        "description": "Multi-seed held-out evaluation with bootstrap CIs (implementation).",
        "seeds": args.seeds, "frames": args.frames, "pixels": args.pixels,
        "detector": args.detector, "voltage_kv": args.voltage_kv,
        "mixture_params": model["params"], "mixture_training_w1_nm": round(model["train_w1_nm"], 4),
        "aggregates": agg,
        "paired_posterior_minus_cdf": paired("active_posterior", "active_cdf"),
        "paired_activecdf_minus_prior": paired("active_cdf", "prior"),
        "w1_vs_time": {c: curve(c) for c in ("active_cdf", "active_posterior", "fixed")},
    }

    data = ROOT / "output" / "results_data"
    data.mkdir(parents=True, exist_ok=True)
    (data / "multiseed_eval.json").write_text(json.dumps(result, indent=2) + "\n")
    with (data / "multiseed_per_specimen.csv").open("w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=["specimen", "seed", "config", "w1_nm", "time_s",
                                           "frames", "tubes", "detection_frames"])
        wr.writeheader()
        wr.writerows(rows)

    print("\n== aggregates ==")
    for c, a in agg.items():
        print(f"  {c:18} mean W1 {a['mean_w1_nm']:.3f} nm  CI {a['ci95_nm']}  "
              f"time {a['mean_time_s']:.1f}s")
    print("posterior - cdf:", result["paired_posterior_minus_cdf"])


if __name__ == "__main__":
    raise SystemExit(main())
