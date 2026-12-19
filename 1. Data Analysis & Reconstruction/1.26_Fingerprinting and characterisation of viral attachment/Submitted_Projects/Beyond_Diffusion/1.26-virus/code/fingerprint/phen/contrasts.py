"""Comparison regimes and movie-set construction (requests B3, B4, B6).

A regime is a restriction applied identically to both sides of a contrast
before any prevalence is computed. Restrictions exist only here: no movie is
ever removed from a dataset.

Sharing an acquisition setting is not the same as having the same setting
COMPOSITION. Where two sides share more than one setting, stratum-specific
regimes are emitted in addition to the pooled common-setting regime, so a
difference in the mix cannot masquerade as a biological effect.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import ACQ_SENSITIVITY


def _ids(movies: pd.DataFrame, cond: str) -> list:
    return list(movies.index[movies.cell_condition.astype(str) == cond])


def regimes_for(movies: pd.DataFrame, cond_a: str, cond_b: str) -> list[dict]:
    """Every supported comparison regime for one condition pair."""
    A0, B0 = _ids(movies, cond_a), _ids(movies, cond_b)
    mv = movies
    out = []

    def pack(name, a, b, note=""):
        sa = sorted(set(mv.setting.loc[a])) if a else []
        sb = sorted(set(mv.setting.loc[b])) if b else []
        return {"regime": name, "ids_a": a, "ids_b": b,
                "strata_used": "+".join(sorted(set(sa) & set(sb))),
                "settings_a": "+".join(sa), "settings_b": "+".join(sb),
                "regime_note": note}

    out.append(pack("all", A0, B0,
                    "complete available population; acquisition not matched"))

    shared = sorted(set(mv.setting.loc[A0]) & set(mv.setting.loc[B0])) if A0 and B0 else []
    a1 = [m for m in A0 if mv.setting[m] in shared]
    b1 = [m for m in B0 if mv.setting[m] in shared]
    out.append(pack("common_setting", a1, b1,
                    "restricted to the acquisition settings both sides share"))

    key = mv.setting.astype(str) + "|" + mv.acq_window.astype(str)
    sh2 = sorted(set(key.loc[A0]) & set(key.loc[B0])) if A0 and B0 else []
    out.append(pack("common_setting_window",
                    [m for m in A0 if key[m] in sh2],
                    [m for m in B0 if key[m] in sh2],
                    "restricted to shared setting x acquisition-window strata"))

    for day in ("D1", "D2"):
        ad = [m for m in A0 if mv.day[m] == day]
        bd = [m for m in B0 if mv.day[m] == day]
        out.append(pack(f"{day}_all", ad, bd,
                        f"within session {day} only; acquisition NOT matched, "
                        f"so a difference here may be biological or "
                        f"acquisition-related"))
        shd = sorted(set(mv.setting.loc[ad]) & set(mv.setting.loc[bd])) if ad and bd else []
        out.append(pack(f"{day}_common_setting",
                        [m for m in ad if mv.setting[m] in shd],
                        [m for m in bd if mv.setting[m] in shd],
                        f"within session {day} only, shared settings; removes "
                        f"between-session confounding"))

    # stratum-specific effects, one regime per shared setting
    for s in shared:
        out.append(pack(f"stratum_{s}",
                        [m for m in A0 if mv.setting[m] == s],
                        [m for m in B0 if mv.setting[m] == s],
                        f"single acquisition setting {s}; guards against a "
                        f"difference in setting composition"))
    return out


def acquisition_sensitivity_sets(movies: pd.DataFrame) -> list[dict]:
    """Within-D1 Wuhan S33-versus-S24 movie sets (request B6, final part).

    Exploratory only. In Calu3_D1_W2 the setting change coincides with the
    first-half / second-half imaging order, and in Calu3_D1_W1 it coincides
    with the t0 / 30-min acquisition window. This is an acquisition-sensitivity
    indicator, not a causal estimate of the setting's effect.
    """
    c = ACQ_SENSITIVITY
    base = movies[(movies.cell_condition.astype(str) == c["condition"])
                  & (movies.day == c["day"])]
    out = []
    scopes = [(w, base[base.well_id == w]) for w in c["wells"]]
    scopes.append(("pooled_W1_W2", base))
    for scope, sub in scopes:
        a = list(sub.index[sub.setting == c["setting_a"]])
        b = list(sub.index[sub.setting == c["setting_b"]])
        out.append({"scope": scope, "ids_a": a, "ids_b": b,
                    "setting_a": c["setting_a"], "setting_b": c["setting_b"],
                    "confounding": "imaging order (W2) and acquisition window (W1)"})
    return out


def day_pairs(movies: pd.DataFrame, cond_a: str, cond_b: str) -> dict:
    """Within-day regimes for the day-reproducibility analysis (request B4).

    Two variants are always produced and kept apart:

    ``common_setting``  both days restricted to the settings the two conditions
                        share on that day. The contrast is then acquisition
                        matched, but it may not exist at all - in the full
                        dataset Omicron D2 is S20-only while Wuhan D2 is
                        S24-only, so this variant is empty for that pair.
    ``all_movies``      every movie of that day. The contrast exists, but a
                        consistent direction across the two days is NOT
                        evidence of acquisition robustness when the two days
                        were recorded at different settings.
    """
    r = {d["regime"]: d for d in regimes_for(movies, cond_a, cond_b)}
    return {
        "common_setting": {"D1": r["D1_common_setting"], "D2": r["D2_common_setting"]},
        "all_movies": {"D1": r["D1_all"], "D2": r["D2_all"]},
    }
