"""Is the surviving virus signal a frame-interval artefact?

The frame interval is not constant across the plate. Within Calu-3 day 1 and
day 2 the Omicron wells were imaged faster than the Wuhan wells, on both days
and in the same direction. msd1 is the squared displacement over one frame and
Rg is the spread over a 40-frame window, so both grow with the frame interval
for anything that is not perfectly immobile. That makes the two descriptors
that survive the robustness screen exactly the two that a frame-interval
difference would move.

This script (1) reports the exposure design, (2) calibrates the empirical
dt-scaling of each descriptor inside a single condition on a single day that
happens to contain two frame intervals, and (3) asks how much of the observed
Omicron-vs-Wuhan gap that scaling already accounts for.

Writes out/dt_confound.csv.
"""
import numpy as np
import pandas as pd

import sarsfp

W = 40
DESC = ["msd1_um2", "Rg_um", "msd8_um2", "D_app_um2s"]
OUT = sarsfp.HERE / "out"


def table() -> pd.DataFrame:
    s = pd.read_parquet(sarsfp.HERE / "data" / f"spotfp_W{W}.parquet")
    d = sarsfp.load(sarsfp.LOCAL)
    t = d.tracks[["track_id", "movie_id", "well_id", "experiment", "cell_line",
                  "replicate", "variant", "virus_state", "qc_pass"]]
    s = s.merge(t, on="track_id", how="inner")
    s = s[s.qc_pass].copy()
    s["cond"] = np.where(s.variant == "NL63",
                         "NL63 " + s.virus_state.astype(str), s.variant)
    s["dt"] = s.frame_interval_s
    for c in DESC:
        s["log_" + c] = np.log10(s[c].where(s[c] > 0))
    return s


def design(s: pd.DataFrame) -> None:
    print("=== median frame interval (ms) per condition x day, by well ===")
    g = (s.groupby(["experiment", "cond", "well_id"])
           .agg(dt_ms=("dt", lambda x: 1000 * x.median()),
                n_tracks=("track_id", "size")).reset_index())
    print(g.to_string(index=False))


def calibrate(s: pd.DataFrame) -> pd.DataFrame:
    """Empirical d log(descriptor) / d log(dt), measured inside one condition.

    Calu-3 day 1 Wuhan was acquired at two frame intervals. Same virus, same
    day, same wells, so anything that moves between the two groups is the
    frame interval and not the biology.
    """
    w = s[(s.experiment == "240305_Calu3_D1") & (s.cond == "Wuhan (ancestral)")]
    w = w.assign(bin=np.where(w.dt < 0.028, "fast", "slow"))
    rows = []
    for c in DESC:
        col = "log_" + c
        med = w.groupby("bin")[col].median()
        dtm = w.groupby("bin")["dt"].median()
        if {"fast", "slow"} - set(med.index):
            continue
        dlog_dt = np.log10(dtm["slow"] / dtm["fast"])
        beta = (med["slow"] - med["fast"]) / dlog_dt
        rows.append(dict(descriptor=c, dt_fast_ms=1000 * dtm["fast"],
                         dt_slow_ms=1000 * dtm["slow"],
                         n_fast=int((w.bin == "fast").sum()),
                         n_slow=int((w.bin == "slow").sum()),
                         d_obs=med["slow"] - med["fast"],
                         dlog_dt=dlog_dt, beta=beta))
    return pd.DataFrame(rows)


def contrast(s: pd.DataFrame, cal: pd.DataFrame) -> pd.DataFrame:
    """Omicron vs Wuhan per Calu-3 day: observed gap vs dt-predicted gap."""
    beta = cal.set_index("descriptor").beta.to_dict()
    rows = []
    for exp in ["240305_Calu3_D1", "240313_Calu3_D2"]:
        e = s[s.experiment == exp]
        for c in DESC:
            col = "log_" + c
            # well is the unit of replication
            wl = e.groupby(["cond", "well_id"]).agg(v=(col, "median"),
                                                    dt=("dt", "median"))
            wl = wl.reset_index()
            o = wl[wl.cond == "Omicron BA.1"]
            u = wl[wl.cond == "Wuhan (ancestral)"]
            if o.empty or u.empty:
                continue
            obs = o.v.mean() - u.v.mean()
            dlog_dt = np.log10(o.dt.mean() / u.dt.mean())
            pred = beta.get(c, np.nan) * dlog_dt
            # between-well spread within condition, pooled: the yardstick
            sd = np.sqrt(np.mean([o.v.var(ddof=1), u.v.var(ddof=1)]))
            rows.append(dict(
                experiment=exp, descriptor=c,
                dt_omicron_ms=1000 * o.dt.mean(), dt_wuhan_ms=1000 * u.dt.mean(),
                obs=obs, dt_predicted=pred, residual=obs - pred,
                well_sd=sd, obs_over_sd=obs / sd if sd else np.nan,
                resid_over_sd=(obs - pred) / sd if sd else np.nan,
                pct_explained=100 * pred / obs if obs else np.nan))
    return pd.DataFrame(rows)


def main():
    s = table()
    design(s)
    cal = calibrate(s)
    print("\n=== dt-scaling calibrated inside Calu-3 D1 Wuhan (one virus, one day) ===")
    print(cal.to_string(index=False, float_format=lambda x: f"{x:9.4f}"))
    con = contrast(s, cal)
    print("\n=== Omicron vs Wuhan: observed gap vs what the frame interval predicts ===")
    print(con.to_string(index=False, float_format=lambda x: f"{x:9.4f}"))
    OUT.mkdir(exist_ok=True)
    con.to_csv(OUT / "dt_confound.csv", index=False)
    cal.to_csv(OUT / "dt_calibration.csv", index=False)
    print("\n->", OUT / "dt_confound.csv")


if __name__ == "__main__":
    main()
