"""Bond events from a bond-count path, and their match against a true path (07 § 10, WP9).

An event is a change of the bond count between two consecutive positions of one track; a change
of Δk counts as |Δk| events of the sign of Δk (binding +1, loss −1), placed at the frame of the
position after the change (the change happened somewhere in the interval since the previous
position, which spans more than one frame across a gap). Events are matched one-to-one within a
track and a sign, nearest in time first, within a tolerance of ``tol`` frames.

Not resolved per event, by construction of the problem: whether a loss was a release (koff) or a
cleavage (kdig). Only the movie-level share f = kdig/kloss is identifiable (07 § 7).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def change_events(track_id: np.ndarray, frame: np.ndarray, k: np.ndarray) -> pd.DataFrame:
    """Events of one path (rows sorted by track, then frame): columns track_id, frame, sign,
    one row per unit of change."""
    track_id, frame, k = map(np.asarray, (track_id, frame, k))
    same = track_id[1:] == track_id[:-1]
    dk = np.diff(k.astype(np.int64))
    idx = np.flatnonzero(same & (dk != 0))
    mult = np.abs(dk[idx])
    rows = np.repeat(idx + 1, mult)
    return pd.DataFrame({"track_id": track_id[rows], "frame": frame[rows],
                         "sign": np.sign(np.repeat(dk[idx], mult)).astype(np.int8)})


def match_events(true_ev: pd.DataFrame, pred_ev: pd.DataFrame, tol: int = 3) -> dict:
    """Precision, recall, F1 and timing error (frames; predicted − true) of predicted events
    against true ones, matched one-to-one within (track, sign), nearest first, |Δ| ≤ tol."""
    t = true_ev.reset_index(drop=True).assign(i=lambda d: np.arange(len(d)))
    p = pred_ev.reset_index(drop=True).assign(j=lambda d: np.arange(len(d)))
    cand = t.merge(p, on=["track_id", "sign"], suffixes=("_t", "_p"))
    cand["d"] = cand.frame_p - cand.frame_t
    cand = cand[cand.d.abs() <= tol]
    cand = cand.iloc[np.lexsort((cand.j.to_numpy(), cand.i.to_numpy(), cand.d.abs().to_numpy()))]
    used_t = np.zeros(len(t), bool)
    used_p = np.zeros(len(p), bool)
    d_ok = []
    for i, j, d in zip(cand.i.to_numpy(), cand.j.to_numpy(), cand.d.to_numpy()):
        if not used_t[i] and not used_p[j]:
            used_t[i] = used_p[j] = True
            d_ok.append(d)
    n_m = len(d_ok)
    prec = n_m / len(p) if len(p) else np.nan
    rec = n_m / len(t) if len(t) else np.nan
    f1 = 2 * prec * rec / (prec + rec) if n_m else 0.0
    d_ok = np.asarray(d_ok, float)
    return {"n_true": len(t), "n_pred": len(p), "n_match": n_m, "precision": prec, "recall": rec,
            "f1": f1, "timing_mae_frames": float(np.abs(d_ok).mean()) if n_m else np.nan,
            "timing_bias_frames": float(d_ok.mean()) if n_m else np.nan}


def event_metrics(track_id, frame, k_true, k_pred, tol: int = 3) -> list[dict]:
    """match_events for all events and for each sign (binding +1, loss −1)."""
    te = change_events(track_id, frame, k_true)
    pe = change_events(track_id, frame, k_pred)
    out = [{"events": "all", **match_events(te, pe, tol)}]
    for s, name in ((1, "binding"), (-1, "loss")):
        out.append({"events": name, **match_events(te[te.sign == s], pe[pe.sign == s], tol)})
    return out
