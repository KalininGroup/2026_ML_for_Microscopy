"""Can the score steer an optimisation of the scan settings? Read from the rows of a full metric sweep (simulation).
conda run -n microhack python results/track_q/reward_check.py <bench folder>/full/rows.csv

Grid: integral gain x line rate, per sample class, seed and sensor noise. In every such group a search over the grid would
pick the setting with the best reward. Reported per reward: rank correlation with the true error over the settings of a group (median,
worst), how often the pick is the truly best setting, and the true error of the pick over the best possible one."""
import csv
import sys
from collections import defaultdict
import numpy as np
from scipy.stats import spearmanr

rows = [r for r in csv.DictReader(open(sys.argv[1])) if "grid" in r["labels"].split("|") and float(r["smooth_px"]) == 0]
f = lambda r, k: float(r[k]) if r[k] not in ("", "nan") else np.nan
print(len(rows), "scans of the grid; median time per scan: simulation", round(np.median([f(r, "t_sim_s") for r in rows]), 2), "s, metrics",
      round(np.median([f(r, "t_metrics_s") for r in rows]), 2), "s; size", rows[0]["n_px"], "px")
grade = lambda e, s: e / s if s > 0 else np.inf
REWARD = {"within_error_nm": lambda r: f(r, "err_est_nolines_nm"), "error / structure (the grade)": lambda r: grade(f(r, "err_est_nolines_nm"), f(r, "signal_rms_nm")),
          "heights only, error nm": lambda r: np.hypot(f(r, "noise_rms_nm"), f(r, "tracking_h_rms_nm")), "pair difference nm": lambda r: f(r, "pair_diff_rms_nm")}
for cls in ("silicon", "structured"):
    groups = defaultdict(list)
    for r in rows:
        if r["cls"] == cls:
            groups[r["seed"], r["sensor_pm_rthz"]].append(r)
    print(f"\n{cls}: {len(groups)} groups of {len(next(iter(groups.values())))} settings, Ki {sorted({f(r, 'Ki') for r in rows if r['cls'] == cls})}, "
          f"Hz {sorted({f(r, 'line_rate_hz') for r in rows if r['cls'] == cls})}")
    for scope, pick in (("gain and speed free", lambda g: [g]),
                        ("gain only, speed fixed", lambda g: [[r for r in g if r["line_rate_hz"] == v] for v in sorted({r["line_rate_hz"] for r in g})])):
        sets = [s for g in groups.values() for s in pick(g) if len(s) >= 3]
        for name, reward in REWARD.items():
            rho, hit, loss, worst = [], 0, [], None
            for s in sets:
                t, q = np.array([f(r, "true_err_ideal_lines_nm") for r in s]), np.array([reward(r) for r in s])
                q = np.where(np.isfinite(q), q, np.inf)
                rho.append(spearmanr(t, q).statistic)
                i = int(np.argmin(q)); hit += i == int(np.argmin(t)); loss.append(t[i] / t.min())
                if worst is None or loss[-1] > worst[0]:
                    worst = (loss[-1], {k: s[i][k] for k in ("Ki", "line_rate_hz", "sensor_pm_rthz")}, {k: s[int(np.argmin(t))][k] for k in ("Ki", "line_rate_hz")})
            print(f"  {scope:23s} {name:30s} rank {np.nanmedian(rho):.2f}, worst {np.nanmin(rho):.2f} | best picked {hit}/{len(sets)} | error of the pick / best: "
                  f"median {np.median(loss):.3f}, 95 % {np.quantile(loss, .95):.2f}, worst {worst[0]:.2f} (picked {worst[1]}, best {worst[2]})")
    lost = [r for r in rows if r["cls"] == cls and f(r, "lost_frac") > 0.01]
    rest = [r for r in rows if r["cls"] == cls and f(r, "lost_frac") <= 0.01]
    for tag, s in (("contact lost in more than 1 % of the pixels", lost), ("contact kept", rest)):
        if s:
            q = np.array([f(r, "err_est_nolines_nm") / f(r, "true_err_ideal_lines_nm") for r in s])
            print(f"  {tag}: {len(s)} scans, estimated / true error median {np.nanmedian(q):.2f}, 5-95 % {np.nanquantile(q, .05):.2f} to {np.nanquantile(q, .95):.2f}")
