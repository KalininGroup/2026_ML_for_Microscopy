"""Tune TeamDetector v1's weights on the TRAIN feature cache.

For each signal in team.detector.SIGNALS, the RiseTracker output is computed
once per scan from cache/features_*.npz. Norms = 90th percentile of each
rise's maximum (lines >= 103) over clean TRAIN scans. A small grid of weights
is scored on TRAIN with tau from the 30 train clean scans (1 may trigger).
The best by train mean latency is written to code/team/v1_params.json. The top
settings are also shown on VAL with the official pooled 40-clean tau, for
information only: pick by train, confirm on val.

Usage:  .\\setup_env.cmd python tools\\tune_v1.py
"""

import itertools
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "code"))
from evaluation import metrics                                             # noqa: E402
from team.detector import (Alarm, FIRST_ALARM_LINE, PARAMS_FILE, SIGNALS,  # noqa: E402
                           SIGNAL_INDEX, SIGNAL_SIGN, evidence_from_rises, rise_series)

N = 1024


def load(split):
    d = np.load(ROOT / "cache" / f"features_{split}.npz")
    X = d["X"]
    rises = [np.stack([rise_series(X[i, :, f], s) for i in range(X.shape[0])])
             for f, s in zip(SIGNAL_INDEX, SIGNAL_SIGN)]
    return X, rises, d["cls"], d["y0"]


def p_deg(rises, params):
    E = evidence_from_rises(rises, params)
    P = E / (E + 1.0)
    P[:, :FIRST_ALARM_LINE] = 0.0
    return P


def outcomes(P, cls, y0, tau):
    lat, out = [], {"valid": 0, "premature": 0, "missed": 0}
    for p, c, y in zip(P, cls, y0):
        if c == 0:
            continue
        lines, kind = metrics.latency(metrics.predicted_onset(p, tau), int(y), N)
        lat.append(lines)
        out[kind] += 1
    return float(np.mean(lat)), float(np.median(lat)), out


def main():
    Xt, Rt, ct, yt = load("train")
    Xv, Rv, cv, yv = load("val")
    clean = ct == 0
    norms = [float(max(np.quantile(r[clean][:, FIRST_ALARM_LINE:].max(axis=1), 0.9), 1e-6))
             for r in Rt]
    print("signals:", [name for name, _ in SIGNALS], " norms:", [round(n, 4) for n in norms])
    rows = []
    for w_rad, w_ghost, w_rough, w_bump in itertools.product(
            (0.0, 1.0), (0.0, 0.25, 0.5), (0.0, 0.5, 0.75, 1.0), (0.0, 0.5, 0.75, 1.0, 1.5, 2.0)):
        if w_rad == w_ghost == w_rough == w_bump == 0.0:
            continue
        params = {"weights": [w_rad, w_ghost, w_rough, w_bump], "norms": norms}
        Pt = p_deg(Rt, params)
        tau_t = metrics.calibrate_threshold(Pt[clean].max(axis=1))
        mean_t, med_t, out_t = outcomes(Pt, ct, yt, tau_t)
        rows.append((mean_t, med_t, out_t, params))
    rows.sort(key=lambda r: r[0])
    print("\nTop 5 by TRAIN mean latency (baseline on train: 323.8 / 238.0, 49/12/59),"
          "\nwith VAL under the official pooled tau (baseline on val: 283.2 / 184.0, 16/1/23):")
    for mean_t, med_t, out_t, params in rows[:5]:
        Pt, Pv = p_deg(Rt, params), p_deg(Rv, params)
        tau = metrics.calibrate_threshold(np.concatenate([Pt[clean].max(1), Pv[cv == 0].max(1)]))
        mean_v, med_v, out_v = outcomes(Pv, cv, yv, tau)
        w = params["weights"]
        print(f"  w_radius {w[0]:3.1f} w_ghost {w[1]:4.2f} w_rough {w[2]:4.2f} w_bump {w[3]:4.2f} | TRAIN {mean_t:6.1f} / {med_t:6.1f} "
              f"{out_t['valid']}/{out_t['premature']}/{out_t['missed']} | VAL tau {tau:.4f} "
              f"{mean_v:6.1f} / {med_v:6.1f} {out_v['valid']}/{out_v['premature']}/{out_v['missed']}")

    best = rows[0][3]
    for i in range(3):                     # batch maths must equal the live Alarm
        a = Alarm(best)
        live = np.array([a.update(Xt[i, y]) for y in range(N)])
        assert np.array_equal(live, p_deg([r[i:i + 1] for r in Rt], best)[0]), "batch != live"
    print("\ncheck: tuning maths == live Alarm on 3 scans, bit for bit")
    PARAMS_FILE.write_text(json.dumps(best, indent=1))
    print(f"wrote {PARAMS_FILE.relative_to(ROOT)}: {json.dumps(best)}")


if __name__ == "__main__":
    main()
