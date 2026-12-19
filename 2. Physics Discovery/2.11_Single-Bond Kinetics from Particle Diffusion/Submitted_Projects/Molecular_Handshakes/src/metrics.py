"""Bond-trace scores: exact share, mean absolute error, and single-event precision/recall."""
from __future__ import annotations

import numpy as np
import pandas as pd


def events(track_id, frame, bonds):
    """Bond changes between consecutive observed positions: (track, frame of change, sign)."""
    track_id, frame, bonds = map(np.asarray, (track_id, frame, bonds))
    same = track_id[1:] == track_id[:-1]
    d = np.diff(bonds.astype(int))
    k = np.flatnonzero(same & (d != 0))
    return pd.DataFrame(dict(track_id=track_id[k], frame=frame[k + 1], sign=np.sign(d[k]),
                             size=np.abs(d[k])))


def match_events(true, pred, tol=2):
    """Greedy one-to-one matching on track, sign and |frame difference| <= tol."""
    tp = 0
    pg = {k: g.frame.to_numpy() for k, g in pred.groupby(["track_id", "sign"])}
    for key, tt in true.groupby(["track_id", "sign"]):
        pp = pg.get(key)
        if pp is None:
            continue
        used = np.zeros(len(pp), bool)
        for f in tt.frame.to_numpy():
            dd = np.abs(pp - f).astype(float)
            dd[used] = np.inf
            i = int(np.argmin(dd))
            if dd[i] <= tol:
                used[i] = True
                tp += 1
    return dict(n_true=len(true), n_pred=len(pred), tp=tp,
                precision=tp / max(len(pred), 1), recall=tp / max(len(true), 1))


def score(track_id, frame, truth, pred, tol=2):
    truth, pred = np.asarray(truth), np.asarray(pred)
    r = dict(share_exact=float(np.mean(truth == pred)), mae=float(np.mean(np.abs(truth - pred))),
             within1=float(np.mean(np.abs(truth - pred) <= 1)))
    r.update(match_events(events(track_id, frame, truth), events(track_id, frame, pred), tol))
    return r
