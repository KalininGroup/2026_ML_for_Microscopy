"""Settling time constant of landing particles, per virus and per cell line.

The W = 40 window analysis could only say that settling finishes inside one
window. This resolves the decay itself: for every landing track, the squared
single-frame displacement is recorded against the number of frames since the
particle appeared, with no windowing at all, and

    d^2(k)  =  d2_inf  +  A * exp(-k / k0)

is fitted to the median over tracks. tau = k0 * dt is the settling time.

Design, and why:

* Balanced panel. Only landing tracks with at least PANEL localisations are
  used, and only their first PANEL points, so every track contributes a step at
  every lag k. Without this the composition of the average drifts with k and a
  decay appears from survivorship alone.
* True single-frame steps only (frame difference exactly 1); 71 % of tracks have
  gap-closed frames, and a gap-spanning step is not a one-frame displacement.
* Median, not mean: d^2 is heavy-tailed and a few mis-linked jumps would
  dominate a mean.
* The fit runs in FRAMES and is converted with each group's own track-weighted
  median frame interval, which is reported alongside, because dt varies between
  movies (0.0199-0.0498 s) and a time-domain bin would unbalance the panel.
* Residents (particles already on the surface) are fitted too, as the control:
  they should show no decay, so their amplitude should be consistent with zero.

Separating amplitude from rate is the point. Two viruses can settle to different
plateaus at the same rate, or to the same plateau at different rates; only the
second is a difference in settling kinetics. A and tau are therefore reported
separately, and the amplitude is also given relative to the plateau (A / d2_inf)
so that a virus with higher overall mobility is not credited with a bigger
transient for that reason alone.

    python settle_time.py

Writes out/settle_curves.csv, out/settle_fits.csv, out/fig14_settle_time.png.
"""
from __future__ import annotations

import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import curve_fit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import figures  # noqa: E402
import sarsfp  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

warnings.filterwarnings("ignore")
OUT = HERE / "out"
ROOT = HERE.parent
PANEL = 60            # localisations kept per track (balanced panel)
MIN_TRACKS = 150      # per group, to attempt a fit

GROUP = ["cell_line", "condition", "replicate"]


def collect() -> pd.DataFrame:
    """One row per (track, lag): squared single-frame displacement."""
    d = sarsfp.load(ROOT)
    tr = d.tracks
    tr = tr[tr["n_spots"] >= PANEL]
    keep = set(tr["track_id"])
    lab = tr.set_index("track_id")[["well_id", "experiment", "cell_line",
                                    "replicate", "variant", "virus_state",
                                    "in_land_analysis", "frame_interval_s"]]
    movies = pd.read_csv(ROOT / "metadata" / "movies.csv")
    movies = movies[movies["qc_pass"]]
    folders = pd.read_csv(ROOT / "metadata" / "wells.csv").set_index("well_id")["folder"]

    out = []
    for i, m in enumerate(movies.itertuples(), 1):
        p = ROOT / "wells" / folders[m.well_id] / "spots" / f"{m.movie_id}.parquet"
        sp = pd.read_parquet(p, columns=["track_id", "frame", "x", "y"])
        sp = sp[sp["track_id"].isin(keep)]
        if sp.empty:
            continue
        sp = sp.sort_values(["track_id", "frame"])
        g = sp.groupby("track_id", sort=False)
        sp = sp[g.cumcount() < PANEL]
        g = sp.groupby("track_id", sort=False)
        first = g["frame"].transform("min")
        nxt_f = g["frame"].shift(-1)
        dx = g["x"].shift(-1) - sp["x"]
        dy = g["y"].shift(-1) - sp["y"]
        step = pd.DataFrame({
            "track_id": sp["track_id"].to_numpy(),
            "k": (sp["frame"] - first).to_numpy(),          # frames since arrival
            "gap": (nxt_f - sp["frame"]).to_numpy(),
            "d2": (dx * dx + dy * dy).to_numpy(),
        })
        step = step[(step["gap"] == 1) & np.isfinite(step["d2"])]
        out.append(step)
        if i % 60 == 0:
            print(f"  {i}/{len(movies)} movies", flush=True)
    s = pd.concat(out, ignore_index=True)
    s = s.join(lab, on="track_id")
    s["condition"] = sarsfp.condition_label(s)
    return s


def curves(s: pd.DataFrame, by) -> pd.DataFrame:
    """Median d^2 per lag, and the track count behind each point."""
    g = s.groupby(list(by) + ["k"])
    c = g["d2"].median().rename("d2_med").reset_index()
    c["n_tracks"] = g["track_id"].nunique().to_numpy()
    return c


def _model(k, d2_inf, A, k0):
    return d2_inf + A * np.exp(-k / k0)


def fit_one(c: pd.DataFrame, dt: float) -> dict | None:
    c = c.sort_values("k")
    k = c["k"].to_numpy(float)
    y = c["d2_med"].to_numpy(float)
    ok = np.isfinite(y) & (k < PANEL - 1)
    k, y = k[ok], y[ok]
    if len(k) < 12:
        return None
    p0 = [y[-5:].mean(), max(y[0] - y[-5:].mean(), 1e-6), 5.0]
    try:
        p, cov = curve_fit(_model, k, y, p0=p0, maxfev=20000,
                           bounds=([0, 0, 0.3], [np.inf, np.inf, 60.0]))
    except Exception:
        return None
    perr = np.sqrt(np.diag(cov))
    res = y - _model(k, *p)
    ss = 1 - res.var() / y.var() if y.var() > 0 else np.nan
    return dict(d2_inf=p[0], A=p[1], k0=p[2], k0_se=perr[2],
                tau_s=p[2] * dt, tau_se_s=perr[2] * dt,
                A_over_inf=p[1] / p[0] if p[0] > 0 else np.nan,
                r2=ss, dt_s=dt, n_lags=len(k))


def fit_groups(s: pd.DataFrame, by=GROUP) -> pd.DataFrame:
    rows = []
    for key, g in s.groupby(list(by)):
        if g["track_id"].nunique() < MIN_TRACKS:
            continue
        dt = float(g.groupby("track_id")["frame_interval_s"].first().median())
        c = curves(g, by=by)
        f = fit_one(c, dt)
        if f is None:
            continue
        rec = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        rec.update(f)
        rec["n_tracks"] = int(g["track_id"].nunique())
        rec["dt_iqr_s"] = float(
            g.groupby("track_id")["frame_interval_s"].first().quantile(.75) -
            g.groupby("track_id")["frame_interval_s"].first().quantile(.25))
        rows.append(rec)
    return pd.DataFrame(rows)


def figure(cur: pd.DataFrame, fits: pd.DataFrame, out: Path):
    exps = [("Calu-3", "D1", "Calu-3 · day 1"), ("Calu-3", "D2", "Calu-3 · day 2"),
            ("LLC", "D1", "LLC · one day")]
    cols = {"Wuhan": figures.SLOT[0], "Omicron BA.1": figures.SLOT[1],
            "NL63 active": "#008a17", "NL63 inactive": "#6a4ce2"}
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.2))
    for ax, (cl, rep, title) in zip(axes, exps):
        hi = []
        for cond, c in cols.items():
            full = f"{cl} / {cond}"
            g = cur[(cur.cell_line == cl) & (cur.replicate == rep) &
                    (cur.condition == full)].sort_values("k")
            if g.empty:
                continue
            f = fits[(fits.cell_line == cl) & (fits.replicate == rep) &
                     (fits.condition == full)]
            dt = float(f.dt_s.iloc[0]) if len(f) else 1.0
            ax.plot(g.k * dt, g.d2_med, "o", ms=2.6, color=c, alpha=0.45, zorder=2)
            # the last few lags are carried by a handful of tracks and throw
            # single wild medians; scale on the body of the curve, not on those
            hi.append(float(g.d2_med.iloc[:int(len(g) * 0.9)].max()))
            if len(f):
                kk = np.linspace(0, g.k.max(), 200)
                ax.plot(kk * dt, _model(kk, f.d2_inf.iloc[0], f.A.iloc[0],
                                        f.k0.iloc[0]),
                        "-", color=c, lw=2.0, zorder=3,
                        label=f"{cond}  τ={f.tau_s.iloc[0]*1000:.0f} ms")
        if hi:
            ax.set_ylim(0, 1.18 * max(hi))
        ax.set_xlabel("time since the particle appeared / s")
        ax.set_title(title, fontsize=10)
        ax.legend(frameon=False, fontsize=8.5)
        figures._grid(ax, "y")
    for ax in axes:
        ax.set_ylabel("median single-frame d²  / µm²")
    fig.text(0.5, -0.03,
             f"Landing particles only, balanced panel: first {PANEL} localisations "
             "of every track with at least that many, true one-frame steps only. "
             "Points are medians over tracks; lines are the fitted exponential.",
             ha="center", fontsize=9, color=figures.INK2, style="italic")
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    print("->", out)


def main():
    print("collecting steps ...")
    s = collect()
    land = s[s.in_land_analysis]
    res = s[~s.in_land_analysis]
    print(f"{s.track_id.nunique():,} tracks "
          f"({land.track_id.nunique():,} landing, {res.track_id.nunique():,} resident)")

    cur = curves(land, GROUP)
    cur.to_csv(OUT / "settle_curves.csv", index=False)
    fits = fit_groups(land)
    fits["population"] = "landing"
    ctrl = fit_groups(res)
    ctrl["population"] = "resident"
    allf = pd.concat([fits, ctrl], ignore_index=True)
    allf.to_csv(OUT / "settle_fits.csv", index=False)

    cols = ["cell_line", "condition", "replicate", "n_tracks", "tau_s", "tau_se_s",
            "A", "d2_inf", "A_over_inf", "r2", "dt_s"]
    print("\n=== LANDING: settling fits ===")
    print(fits.sort_values(["cell_line", "replicate", "condition"])[cols]
          .round(4).to_string(index=False))
    print("\n=== RESIDENT (control: amplitude should be ~0) ===")
    print(ctrl.sort_values(["cell_line", "replicate", "condition"])
          [["cell_line", "condition", "replicate", "n_tracks", "tau_s", "A",
            "d2_inf", "A_over_inf", "r2"]].round(4).to_string(index=False))

    figure(cur, fits, OUT / "fig14_settle_time.png")
    return cur, allf


if __name__ == "__main__":
    main()
