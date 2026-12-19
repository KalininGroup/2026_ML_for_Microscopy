"""Explainable decision procedure: the microscopist's moves, with thresholds calibrated on synthetic sample-only series.

Order of the moves (each one can stop the procedure and give a reason):
 1. Material facts (README): UiO-66 only occurs as beam damage; Au, Si, SrTiO3 are never beam.
 2. Frame of reference: a defect that stays in detector coordinates (hot pixels, a column of different gain)
    -> instrument (detector).
 3. Undo the logged stage moves: if a different shift explains the frames much better, the log misses a move
    -> instrument (drift).
 4. Null test: once the stage is undone, are the frames the same specimen up to Poisson noise? (chi2 of the registered
    overlap, robust to a few pixels, plus shift-invariant power-spectrum and anisotropy changes). The thresholds are the
    q-quantile of synthetic sample-only series of the same specimen. Nothing beyond -> sample.
 5. Something changed. For a beam-resistant specimen -> instrument. Otherwise ask the physics whether the dose could
    damage it (knock-on above threshold for graphene, accumulated dose >= Dc/2 for radiolysis), and the time course
    whether it looks like a knob (one step, or an anisotropy change) or keeps going (dose):
      damage possible and no clear step -> beam; else -> instrument.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

NULL_STATS = ["chi_trim_max", "spec_chg_max", "spec_aniso_chg_max"]
RADIOLYSIS_Q = 1 - np.exp(-0.5)  # accumulated dose >= Dc/2 (declared; see docs/lab_notebook.md)


def group(sp: str) -> str:
    return sp


def calibrate(sim: pd.DataFrame, q: float = 0.99) -> dict:
    s = sim[sim.label == "sample"]
    thr = {"null": {}, "q": q}
    for sp, g in s.groupby("specimen"):
        thr["null"][sp] = {c: float(g[c].quantile(q)) for c in NULL_STATS}
    thr["far_gain"] = {sp: float(g["reg_far_gain_max"].quantile(q)) + 0.05 for sp, g in s.groupby("specimen")}
    thr["res_z"] = {sp: float(g["reg_res_max_z"].quantile(q)) for sp, g in s.groupby("specimen")}
    thr["col"] = {sp: float(g["det_col_persist"].quantile(0.999)) * 1.5 for sp, g in s.groupby("specimen")}
    thr["hot"] = 1.0
    # step detector for gr/bio changes: spike gap of instrument vs beam (midpoint of class medians on synthetic)
    gb = sim[sim.specimen.isin(["gr", "bio"])]
    thr["spike_gap"] = float(0.5 * (gb[gb.label == "instrument"]["tmp_spike_gap"].median()
                                    + gb[gb.label == "beam"]["tmp_spike_gap"].median()))
    thr["aniso_ratio"] = 3.0
    return thr


def decide(r: pd.Series, thr: dict, physics_first: bool = False) -> tuple[str, str]:
    sp = r["specimen"]
    if sp == "mof":
        return "beam", "material fact: UiO-66 only occurs as beam damage"
    if r["det_hot_max"] >= thr["hot"] or r["det_col_persist"] >= thr["col"].get(sp, 20):
        return "instrument", f"detector defect fixed in detector coordinates (hot px {int(r['det_hot_max'])}, column z {r['det_col_persist']:.1f})"
    if r["reg_far_gain_max"] >= thr["far_gain"].get(sp, 1) or r["reg_res_max_z"] >= thr["res_z"].get(sp, 99) * 1.5:
        return "instrument", f"unlogged drift (far-shift gain {r['reg_far_gain_max']:.2f}, residual {r['reg_res_max_z']:.1f} sigma)"
    nt = thr["null"].get(sp, {})
    exceed = {c: r[c] / nt[c] for c in NULL_STATS if c in nt and nt[c] > 0 and r[c] > nt[c]}
    damage = (r["pri_knockon_p"] > 0.5) or (r["pri_radiolysis_q"] >= RADIOLYSIS_Q)
    knob = (r["tmp_spike_gap"] > thr["spike_gap"] and bool(exceed)) or (
        "spec_aniso_chg_max" in exceed and exceed["spec_aniso_chg_max"] > thr["aniso_ratio"])
    if physics_first and damage and r["pri_beam_resistant"] < 0.5:
        # the null test cannot prove that a damaging dose did nothing at this signal-to-noise
        if knob:
            return "instrument", "step-like or anisotropy change on top of a damaging dose"
        return "beam", (f"damaging dose (knock-on p {r['pri_knockon_p']:.2f}, radiolysis q {r['pri_radiolysis_q']:.2f}) "
                        f"and no instrument signature")
    if not exceed:
        return "sample", "passes the null test: registered frames agree within synthetic sample-only limits"
    why = ", ".join(f"{c} x{v:.1f}" for c, v in exceed.items())
    if r["pri_beam_resistant"] > 0.5:
        return "instrument", f"change ({why}) in a beam-resistant specimen"
    if damage and not knob:
        return "beam", f"change ({why}) that keeps going, with a damaging dose (knock-on p {r['pri_knockon_p']:.2f}, radiolysis q {r['pri_radiolysis_q']:.2f})"
    if damage and knob:
        return "instrument", f"step-like change ({why}) despite a damaging dose"
    return "instrument", f"change ({why}) without a damaging dose"


def predict(df: pd.DataFrame, thr: dict, physics_first: bool = False):
    out = [decide(r, thr, physics_first) for _, r in df.iterrows()]
    return np.array([o[0] for o in out]), [o[1] for o in out]


def margin(r: pd.Series, thr: dict) -> float:
    """Confidence of the rules for one case: distance (natural-log ratio) to the closest threshold the decision
    procedure looks at. Small margin = a small change in a statistic would flip a move = low confidence.

    Statistics: the three null-test statistics vs their specimen thresholds; persistent column z vs its threshold;
    hot-pixel count vs 1 (as log((h + 0.5) / 1)); far-shift gain vs its threshold; registration residual vs 1.5x its
    threshold; and, for beam-sensitive specimens, accumulated dose / critical dose vs 0.5 and the temporal spike gap
    vs its threshold (already a log quantity, used as an absolute difference). UiO-66 (material fact) is infinite."""
    sp = r["specimen"]
    if sp == "mof":
        return float("inf")
    d = []
    nt = thr["null"].get(sp, {})
    for c in NULL_STATS:
        if c in nt and nt[c] > 0 and r[c] > 0:
            d.append(abs(np.log(r[c] / nt[c])))
    col = thr["col"].get(sp)
    if col and r["det_col_persist"] > 0:
        d.append(abs(np.log(r["det_col_persist"] / col)))
    d.append(abs(np.log((r["det_hot_max"] + 0.5) / 1.0)))
    fg = thr["far_gain"].get(sp)
    if fg and fg > 0:
        d.append(abs(np.log(max(r["reg_far_gain_max"], 1e-3) / fg)))
    rz = thr["res_z"].get(sp)
    if rz:
        d.append(abs(np.log(max(r["reg_res_max_z"], 1e-3) / (1.5 * rz))))
    if r["pri_beam_resistant"] < 0.5:
        if r["pri_dose_over_dc"] > 0:
            d.append(abs(np.log(r["pri_dose_over_dc"] / 0.5)))
        d.append(abs(r["tmp_spike_gap"] - thr["spike_gap"]))
    return float(min(d)) if d else float("inf")
