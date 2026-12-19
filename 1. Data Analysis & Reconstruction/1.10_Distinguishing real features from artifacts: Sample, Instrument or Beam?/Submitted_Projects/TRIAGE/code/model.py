"""The final model: softmax (multinomial logistic) regression "LR version A + kV + dose + per-material phase residual
+ Thon-ring ratio" (17 Dec: mean_ratio removed, ratio_osc added).

9 inputs per case (standardised with the training mean/sd), 3 classes, L2 penalty 3, balanced class weights:
  1 log1p(hot)                   detector hot pixels
  2 col >= 0.3                   new bad column (0/1)
  3 min(drift, 20) / 5           unlogged drift, px
  4 min(change, 1) * 5           biggest contrast change vs frame 0
  5 step_share                   one jump vs gradual
  6 knock-on flag                1 if graphene at > 86 kV (carbon knock-on threshold)
  7 dose z within material       (log10 dose - material mean) / material sd, stats from the training sim cases
  8 phase_resid / material ref   ref = median phase_resid of the SIM 'sample' cases of that material
  9 Thon-ring ratio z            (log ratio_osc - material mean) / material sd, stats from the training sim cases
Hard rule applied to the logits: MOF can only be beam. The Au / Si / SrTiO3 "never beam" rule is OFF (CRYSTAL_RULE below).
"""
import json
import numpy as np
from scipy.optimize import minimize

C = ['sample', 'instrument', 'beam']
CRYSTALS = ('au', 'si', 'sto')
KNOCKON_KV = {'gr': 86}
FEATURE_NAMES = ['log1p_hot', 'bad_column', 'drift', 'contrast_change', 'step_share',
                 'knockon_flag', 'dose_z_in_material', 'phase_resid_per_material', 'thon_ratio_z_in_material']


def dose_stats(rows):
    st = {}
    for s in sorted({r['specimen'] for r in rows}):
        v = np.log10([r['dose'] for r in rows if r['specimen'] == s]); st[s] = [float(v.mean()), float(v.std() + 1e-9)]
    return st


def phase_refs(rows):
    """Per-material reference: median phase_resid of the 'sample' cases (all cases if a material has no sample, e.g. MOF)."""
    ref = {}
    for s in sorted({r['specimen'] for r in rows}):
        v = [r['phase_resid'] for r in rows if r['specimen'] == s and r['origin'] == 'sample'] or \
            [r['phase_resid'] for r in rows if r['specimen'] == s]
        ref[s] = float(np.median(v))
    return ref


def log_ro(v): return float(np.log(max(v, 1e-4)))


def ratio_stats(rows):
    st = {}
    for s in sorted({r['specimen'] for r in rows}):
        v = np.array([log_ro(r['ratio_osc']) for r in rows if r['specimen'] == s]); st[s] = [float(v.mean()), float(v.std() + 1e-9)]
    return st


def x_of(r, dstats, prefs, rstats):
    knock = float(r['kV'] > KNOCKON_KV.get(r['specimen'], 1e9))
    m, sd = dstats[r['specimen']]; rm, rsd = rstats[r['specimen']]
    return [np.log1p(r['hot']), float(r['col'] >= 0.3), min(r['drift'], 20) / 5, min(r['change'], 1.0) * 5,
            r['step_share'], knock, (np.log10(r['dose']) - m) / sd, r['phase_resid'] / prefs[r['specimen']],
            (log_ro(r['ratio_osc']) - rm) / rsd]


# 18 Dec: the Au / Si / SrTiO3 'never beam' rule is switched OFF in the final model (user decision).
# With it on: dev 28/30 (92.4), NF3 271/300; off: dev 26/30 (89.1), NF3 247/300.
CRYSTAL_RULE = False


def mask_logits(S, rows):
    S = S.copy()
    for i, r in enumerate(rows):
        if r['specimen'] == 'mof': S[i, 0] = S[i, 1] = -1e9
        if CRYSTAL_RULE and r['specimen'] in CRYSTALS: S[i, 2] = -1e9
    return S


def softmax(S):
    S = S - S.max(1, keepdims=True); P = np.exp(S); return P / P.sum(1, keepdims=True)


class LRModel:
    def __init__(self, l2=3.0):
        self.l2 = l2

    # ---- training
    def fit(self, rows):
        self.dose_stats, self.phase_refs, self.ratio_stats = dose_stats(rows), phase_refs(rows), ratio_stats(rows)
        X = np.array([x_of(r, self.dose_stats, self.phase_refs, self.ratio_stats) for r in rows]); y = [r['origin'] for r in rows]
        self.mu, self.sd = X.mean(0), X.std(0) + 1e-9
        Z = (X - self.mu) / self.sd; n, d = Z.shape; k = len(C)
        Y = np.zeros((n, k)); idx = np.array([C.index(v) for v in y]); Y[np.arange(n), idx] = 1
        sw = Y @ (n / (k * np.maximum(Y.sum(0), 1)))                     # balanced class weights

        def f(p):
            W = p[:d * k].reshape(d, k); b = p[d * k:]
            S = Z @ W + b; S -= S.max(1, keepdims=True); P = np.exp(S); P /= P.sum(1, keepdims=True)
            loss = -(sw * np.log(P[np.arange(n), idx] + 1e-12)).sum() / n + self.l2 * (W ** 2).sum() / (2 * n)
            G = (P - Y) * sw[:, None] / n
            return loss, np.r_[(Z.T @ G + self.l2 * W / n).ravel(), G.sum(0)]
        res = minimize(f, np.zeros(d * k + k), jac=True, method='L-BFGS-B')
        self.W, self.b = res.x[:d * k].reshape(d, k), res.x[d * k:]
        return self

    # ---- inference
    def predict_proba(self, rows):
        X = np.array([x_of(r, self.dose_stats, self.phase_refs, self.ratio_stats) for r in rows])
        return softmax(mask_logits(((X - self.mu) / self.sd) @ self.W + self.b, rows))

    def predict(self, rows):
        P = self.predict_proba(rows); return [C[i] for i in P.argmax(1)], P

    # ---- readable export
    def to_json(self, path, extra=None):
        d = dict(model='softmax logistic regression, LR version A + kV + dose + per-material phase residual + Thon-ring ratio',
                 classes=C, features=FEATURE_NAMES, l2=self.l2,
                 standardise_mean=self.mu.tolist(), standardise_sd=self.sd.tolist(),
                 weights={f: dict(zip(C, map(float, w))) for f, w in zip(FEATURE_NAMES, self.W)},
                 intercepts=dict(zip(C, map(float, self.b))),
                 dose_stats_log10={k: dict(mean=v[0], sd=v[1]) for k, v in self.dose_stats.items()},
                 phase_resid_reference=self.phase_refs,
                 thon_ratio_stats_log={k: dict(mean=v[0], sd=v[1]) for k, v in self.ratio_stats.items()}, knockon_kv=KNOCKON_KV,
                 hard_rules={'mof': 'beam only', 'au/si/sto': 'never beam' if CRYSTAL_RULE else 'off (not used)'},
                 how_to_score='z = (x - mean) / sd on the standardised scale; logit_c = sum_f z_f * w[f][c] + b[c]; '
                              'apply hard rules (logit = -inf), softmax.', **(extra or {}))
        json.dump(d, open(path, 'w'), indent=2)


# ---- scoring (same as the organizers' score_origin.py)
def prf(y, p):
    out = {}
    for k in C:
        tp = sum(a == k and b == k for a, b in zip(y, p)); fp = sum(a != k and b == k for a, b in zip(y, p))
        fn = sum(a == k and b != k for a, b in zip(y, p))
        pr = tp / (tp + fp) if tp + fp else 0.0; rc = tp / (tp + fn) if tp + fn else 0.0
        out[k] = (pr, rc, 2 * pr * rc / (pr + rc) if pr + rc else 0.0)
    return out


def macro(y, p): return float(np.mean([v[2] for v in prf(y, p).values()]))


def official(rows, p):
    """Official-style score: mean of 100 x macro-F1 over all cases and over contested (graphene + protein) cases."""
    y = [r['origin'] for r in rows]; hard = [i for i, r in enumerate(rows) if r['specimen'] in ('gr', 'bio')]
    return 50 * (macro(y, p) + macro([y[i] for i in hard], [p[i] for i in hard]))
