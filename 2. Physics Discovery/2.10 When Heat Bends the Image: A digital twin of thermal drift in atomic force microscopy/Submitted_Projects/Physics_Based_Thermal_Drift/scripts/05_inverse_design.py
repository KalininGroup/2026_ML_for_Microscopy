"""Crazy idea: use the twin to DESIGN the heating programme instead of waiting for drift to settle.

Programme family: ramp at rate r to T* + delta (overshoot), stay there t_o minutes, return to T*,
hold T*. The twin (sensor-driven model fed with the programme through the identified
setpoint->sensor lag) predicts the drift; we search for the programme that gets to a
"quiet" state (lateral drift < 2 px per frame in >= 95% of frame start times of the next 30 min) soonest after
ramp start. Then we check on the ground-truth instrument -- which has heater saturation,
hysteresis, temperature-dependent losses and hidden nodes the twin never saw -- whether the
twin-designed programme really beats the best plain ramp.
"""
import json
import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from afmtwin import plotstyle as ps  # noqa: E402
from afmtwin.programme import Programme  # noqa: E402
from afmtwin.reduced import programme_to_input  # noqa: E402
from afmtwin.truth import run_truth  # noqa: E402

FIG = ROOT / "figures"; RES = ROOT / "results"; DATA = ROOT / "data"
ps.apply()
FITS = pickle.load(open(DATA / "twin_fits.pkl", "rb"))
T_STAR = 40.0
FRAME = 128
QUIET_NM = 7.8   # 2 px per 128-s frame
QUIET_FRAC = 0.95
WINDOW = 30 * 60
PRE = 300.0
MAX_OVERSHOOT = 12.0


def make_prog(rate, delta, t_o_min, hold_min=60):
    t = [0, PRE]; T = [0, 0]
    now = PRE + (T_STAR + delta) / rate * 60
    t.append(now); T.append(T_STAR + delta)
    if delta > 0:
        now += t_o_min * 60; t.append(now); T.append(T_STAR + delta)
        now += max(delta / rate * 60, 1.0); t.append(now); T.append(T_STAR)
    h0 = now
    now += hold_min * 60; t.append(now); T.append(T_STAR)
    return Programme(f"r{rate}_d{delta}_o{t_o_min}", np.array(t, float), np.array(T, float), [(h0, now)])


def quiet_time(t, D):
    """Minutes after ramp start until >= 95% of the frames starting in the following 30 min
    have < 2 px lateral range (robust to stochastic drift)."""
    n = len(t)
    W = FRAME
    rng = np.full(n - W, np.inf)
    seg_max = np.lib.stride_tricks.sliding_window_view(D[:, :2], W, axis=0)
    r = np.hypot(*(seg_max.max(-1) - seg_max.min(-1)).T)
    rng[: len(r)] = r[: n - W]
    bad = rng >= QUIET_NM
    # last bad frame start before end of window search -> quiet afterwards
    for i0 in range(int(PRE), n - W - WINDOW, 15):
        if bad[i0:i0 + WINDOW].mean() <= 1 - QUIET_FRAC:
            return (i0 - PRE) / 60
    return np.nan


def twin_drift(prog):
    t = np.arange(0, prog.duration + 1, 1.0)
    fs = FITS["sensor"]
    u = programme_to_input(prog.setpoint(t), *FITS["input_model"])
    D = fs.predict(t, u)
    return t, D


def main():
    rows = []
    for rate in [2, 4, 8, 16, 32]:
        for delta in [0, 2, 4, 6, 8, 10, 12]:
            for t_o in ([0] if delta == 0 else [0, 1, 2, 4, 6, 10]):
                p = make_prog(rate, delta, t_o)
                t, D = twin_drift(p)
                rows.append(dict(rate=rate, delta=delta, t_o=t_o, twin_quiet_min=quiet_time(t, D)))
    plain = [r for r in rows if r["delta"] == 0]
    best_plain = min(plain, key=lambda r: np.nan_to_num(r["twin_quiet_min"], nan=1e9))
    best_any = min(rows, key=lambda r: np.nan_to_num(r["twin_quiet_min"], nan=1e9))
    print("best plain (twin):", best_plain); print("best overall (twin):", best_any)

    # ground truth check: all plain ramps + the top-8 twin-designed programmes, several seeds
    top = sorted([r for r in rows if r["delta"] > 0], key=lambda r: np.nan_to_num(r["twin_quiet_min"], nan=1e9))[:8]
    check = plain + top
    seeds = [300, 301, 302]
    for r in check:
        p = make_prog(r["rate"], r["delta"], r["t_o"])
        q, sat = [], []
        for s in seeds:
            tr = run_truth(p, seed=s)
            q.append(quiet_time(tr.t, tr.drift)); sat.append(bool(tr.P.max() >= 9.99))
        r["truth_quiet_min"] = float(np.nanmean(q)); r["truth_quiet_sd"] = float(np.nanstd(q))
        r["heater_saturated"] = any(sat)
    print(json.dumps(check, indent=0))
    json.dump(dict(grid=rows, checked=check, best_plain_twin=best_plain, best_twin=best_any),
              open(RES / "05_inverse_design.json", "w"), indent=1, default=float)

    # figure: twin vs truth quiet times + example trajectories
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.4))
    for r in check:
        c = ps.SERIES[0] if r["delta"] == 0 else ps.SERIES[1]
        axs[0].errorbar(r["twin_quiet_min"], r["truth_quiet_min"], yerr=r["truth_quiet_sd"], fmt="o", color=c,
                        mec="white", ms=6)
    lim = [0, max(np.nanmax([r["truth_quiet_min"] for r in check]), np.nanmax([r["twin_quiet_min"] for r in check])) + 2]
    axs[0].plot(lim, lim, color=ps.NEUTRAL, ls=":", lw=1)
    axs[0].set_xlabel("twin-predicted time to quiet (min)"); axs[0].set_ylabel("true time to quiet (min)")
    axs[0].set_title("Does the twin rank programmes correctly?\nblue: plain ramps, orange: twin-designed overshoots", fontsize=9)
    bp = min(plain, key=lambda r: np.nan_to_num(r["truth_quiet_min"], nan=1e9))
    bo = min(top, key=lambda r: np.nan_to_num(r["twin_quiet_min"], nan=1e9))
    for r, c, lab in [(bp, ps.SERIES[0], "best plain ramp"), (bo, ps.SERIES[1], "twin-designed overshoot")]:
        p = make_prog(r["rate"], r["delta"], r["t_o"])
        tr = run_truth(p, seed=300)
        W = FRAME
        sw = np.lib.stride_tricks.sliding_window_view(tr.drift[:, :2], W, axis=0)
        rr = np.hypot(*(sw.max(-1) - sw.min(-1)).T)
        axs[1].plot(tr.t[: len(rr)] / 60, rr, color=c, lw=1.2,
                    label=f"{lab}: {r['rate']} K/min, +{r['delta']} K for {r['t_o']} min (true quiet {r['truth_quiet_min']:.1f} min)")
    axs[1].axhline(QUIET_NM, color=ps.NEUTRAL, ls=":", lw=1)
    axs[1].set_yscale("log"); axs[1].set_ylim(0.3, 500); axs[1].set_xlim(0, 60)
    axs[1].set_xlabel("time (min)"); axs[1].set_ylabel("lateral range within a 128-s frame (nm)")
    axs[1].set_title("Ground truth: in-frame blur after the programme starts", fontsize=9)
    axs[1].legend(fontsize=6.5, loc="upper right")
    fig.tight_layout(); fig.savefig(FIG / "fig16_inverse_design.png"); plt.close(fig)


if __name__ == "__main__":
    main()
