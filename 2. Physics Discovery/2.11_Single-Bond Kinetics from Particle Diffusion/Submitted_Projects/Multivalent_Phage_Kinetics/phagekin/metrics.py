"""Evaluation metrics for bond-state inference (Stage 4).

Hard labels: exact accuracy, MAE, confusion matrix, per-state precision/recall/F1.
Events:      bond-gain (k_t > k_{t-1}) and bond-loss (k_t < k_{t-1}) events inside a track, matched
             one-to-one to true events of the same direction within +-tol frames (greedy by |dt|).
             Reports precision, recall, F1 and the mean |time error| of matched events.
Posteriors:  NLL = -mean log P(k_true), Brier = mean sum_k (p_k - 1[k=k_true])^2, reliability
             curve (confidence = max_k p_k) and expected calibration error (ECE).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def hard_metrics(k_pred, k_true, N):
    k_pred = np.asarray(k_pred); k_true = np.asarray(k_true)
    cm = np.zeros((N, N), int)
    np.add.at(cm, (k_true - 1, np.clip(k_pred, 1, N) - 1), 1)
    tp = np.diag(cm).astype(float)
    prec = tp / np.maximum(cm.sum(0), 1); rec = tp / np.maximum(cm.sum(1), 1)
    f1 = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    return dict(exact_acc=float(np.mean(k_pred == k_true)), mae=float(np.mean(np.abs(k_pred - k_true))),
                within1=float(np.mean(np.abs(k_pred - k_true) <= 1)),
                macro_f1=float(np.mean(f1[cm.sum(1) > 0])), cm=cm, prec=prec, rec=rec, f1=f1)


def _events(track, frame, k):
    same = np.r_[False, track[1:] == track[:-1]]
    d = np.r_[0, np.diff(k)]
    up = same & (d > 0); dn = same & (d < 0)
    return up, dn


def _match(tr_true, f_true, tr_pred, f_pred, tol):
    """Greedy one-to-one matching per track. Returns (n_matched, list of |dt|)."""
    if len(f_true) == 0 or len(f_pred) == 0:
        return 0, []
    dts = []
    df_t = pd.DataFrame({"tr": tr_true, "f": f_true})
    df_p = pd.DataFrame({"tr": tr_pred, "f": f_pred})
    gp = dict(tuple(df_p.groupby("tr")["f"]))
    for tr, ft in df_t.groupby("tr")["f"]:
        if tr not in gp:
            continue
        a = ft.to_numpy(); b = gp[tr].to_numpy()
        D = np.abs(a[:, None] - b[None, :])
        cand = np.argwhere(D <= tol)
        if not len(cand):
            continue
        order = np.argsort(D[cand[:, 0], cand[:, 1]], kind="stable")
        ua, ub = set(), set()
        for i, j in cand[order]:
            if i in ua or j in ub:
                continue
            ua.add(i); ub.add(j); dts.append(D[i, j])
    return len(dts), dts


def event_metrics(track, frame, k_pred, k_true, tol=3):
    track = np.asarray(track); frame = np.asarray(frame)
    out = {}
    up_t, dn_t = _events(track, frame, np.asarray(k_true))
    up_p, dn_p = _events(track, frame, np.asarray(k_pred))
    for name, mt, mp in (("gain", up_t, up_p), ("loss", dn_t, dn_p)):
        n, dts = _match(track[mt], frame[mt], track[mp], frame[mp], tol)
        P = n / max(mp.sum(), 1); R = n / max(mt.sum(), 1)
        out.update({f"{name}_n_true": int(mt.sum()), f"{name}_n_pred": int(mp.sum()),
                    f"{name}_precision": P, f"{name}_recall": R, f"{name}_f1": 2 * P * R / max(P + R, 1e-12),
                    f"{name}_time_err": float(np.mean(dts)) if dts else np.nan})
    return out


def prob_metrics(post, k_true, n_bins=10):
    post = np.asarray(post); k_true = np.asarray(k_true)
    p_true = post[np.arange(len(k_true)), k_true - 1]
    onehot = np.zeros_like(post); onehot[np.arange(len(k_true)), k_true - 1] = 1
    conf = post.max(1); hit = (post.argmax(1) + 1) == k_true
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges) - 1, 0, n_bins - 1)
    rel = pd.DataFrame({"b": b, "conf": conf, "hit": hit}).groupby("b").agg(conf=("conf", "mean"), acc=("hit", "mean"),
                                                                           n=("hit", "size"))
    ece = float(np.sum(rel["n"] * np.abs(rel["conf"] - rel["acc"])) / len(conf))
    return dict(nll=float(-np.mean(np.log(np.clip(p_true, 1e-12, 1)))),
                brier=float(np.mean(((post - onehot) ** 2).sum(1))), ece=ece, mean_conf=float(conf.mean()),
                reliability=rel)
