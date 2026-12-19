"""Does a scale-free lead survive a shift better? Calibrate on mild-noise stacks, test on strong-noise stacks.

    python scripts/shift_robust_lead.py <path to ResolveFusion> <out dir>

Three versions of the lead of the top candidate over the second:
  raw      top - second (what the gate and section 1 use)
  z        (top - second) / standard deviation of the stack's 192 candidate scores
  top20    (top - second) / (top - 20th score): the lead as a share of the spread among the serious candidates
P(top pick right) is a logistic curve in log(lead), fitted on mild-noise stacks of calibration molecules and read on
strong-noise stacks of other molecules (4-fold over core families, 5 repeats), and the other way round as a control.
Reported: stated minus observed, expected calibration error, AUROC for right-versus-wrong, and the same curves applied
to the three measured control sets. Intervals: 2000 resamples of molecules.
"""
import importlib.util, json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
rf, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(); out.mkdir(parents=True, exist_ok=True)
spec = importlib.util.spec_from_file_location("osc", HERE / "open_set_confidence.py"); osc = importlib.util.module_from_spec(spec); spec.loader.exec_module(osc)
os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_data import FAM, IDS, N                 # noqa: E402
from fusion_model import read_cases                 # noqa: E402
import pandas as pd                                 # noqa: E402
rng = np.random.default_rng(3)
cases = [(j, rep, X[:, 7]) for j, rep, style, single, X in read_cases() if not style]
G = np.array([c[0] for c in cases]); REP = np.array([c[1] for c in cases]) % 2; S = np.stack([c[2] for c in cases]); M = len(cases)
def leads(S):
    s = -np.sort(-S, 1); raw = s[:, 0] - s[:, 1]
    return dict(raw=raw, z=raw / (S.std(1) + 1e-12), top20=raw / (s[:, 0] - s[:, 19] + 1e-12))
L = leads(S); right = S.argmax(1) == G
def folds(seed, K=4):
    fams = np.random.default_rng(seed).permutation(np.unique(FAM)); size = np.array([(FAM[G] == f).sum() for f in fams]); load = np.zeros(K); of = {}
    for q in np.argsort(-size):
        f = int(load.argmin()); of[fams[q]] = f; load[f] += size[q]
    return np.array([of[f] for f in FAM[G]])
def auc(sc, y):
    p, n = sc[y], sc[~y]; return float((p[:, None] > n[None]).mean() + .5 * (p[:, None] == n[None]).mean()) if len(p) and len(n) else np.nan
def ece(p, y, bins=5):
    e = np.quantile(p, np.linspace(0, 1, bins + 1)); b = np.clip(np.searchsorted(e, p, side="right") - 1, 0, bins - 1)
    return float(sum((b == q).mean() * abs(p[b == q].mean() - y[b == q].mean()) for q in range(bins) if (b == q).any()))
def boot(fn, idx_all):
    mol = np.unique(G[idx_all]); by = {m: idx_all[G[idx_all] == m] for m in mol}; v = []
    for _ in range(2000): v.append(fn(np.concatenate([by[m] for m in rng.choice(mol, len(mol))])))
    return [float(np.nanpercentile(v, 2.5)), float(np.nanpercentile(v, 97.5))]
res = {}
for direction, (src, dst) in dict(mild_to_strong=(0, 1), strong_to_mild=(1, 0), same_noise=(None, None)).items():
    for name, lead in L.items():
        P = np.zeros((5, M)); used = np.zeros(M, bool)
        for seed in range(5):
            fold = folds(seed)
            for f in range(4):
                ca = (fold == (f + 1) % 4) & ((REP == src) if src is not None else True); te = (fold == f) & ((REP == dst) if dst is not None else True)
                w = osc.fit(osc.lg(lead[ca]), right[ca].astype(float)); P[seed, te] = osc.sig(w, osc.lg(lead[te])); used |= te
        p = P.mean(0); idx = np.flatnonzero(used)
        res[f"{direction}/{name}"] = dict(n=int(len(idx)), stated=float(p[idx].mean()), observed=float(right[idx].mean()), gap=float(p[idx].mean() - right[idx].mean()),
                                         gap_ci95=boot(lambda i: p[i].mean() - right[i].mean(), idx), ece=ece(p[idx], right[idx]), ece_ci95=boot(lambda i: ece(p[i], right[i]), idx),
                                         auroc=auc(lead[idx], right[idx]), auroc_ci95=boot(lambda i: auc(lead[i], right[i]), idx))
# measured fields with curves fitted on all simulated stacks
ranks = pd.read_csv("fusion_results/ranks.csv", dtype={"field": str}); KNOWN = {"H2Pc": "H2Pc_ref", "PTCDA": "PTCDA_ref", "repeat": "H2Pc_ref"}; fields = []
W = {k: osc.fit(osc.lg(v), right.astype(float)) for k, v in L.items()}
for fname, g in ranks.groupby("field", sort=False):
    s = g.sort_values("Independent", ascending=False).Independent.values[None, :]; lf = leads(s)
    r = dict(field=fname, top=g.sort_values("Independent", ascending=False).candidate.iloc[0]); r.update({f"p_{k}": float(osc.sig(W[k], osc.lg(lf[k]))[0]) for k in L})
    r.update({f"lead_{k}_percentile_in_simulation": float((L[k] < lf[k][0]).mean()) for k in L})
    if fname in KNOWN: r["right"] = bool(r["top"] == KNOWN[fname])
    fields.append(r)
res["measured_fields"] = fields
(out / "shift_robust_lead.json").write_text(json.dumps(res, indent=1))
for k, v in res.items():
    if k != "measured_fields": print(f"{k:24s} n={v['n']} stated {100*v['stated']:.0f} observed {100*v['observed']:.0f} gap {100*v['gap']:+.1f} ({100*v['gap_ci95'][0]:+.1f} to {100*v['gap_ci95'][1]:+.1f}) ECE {100*v['ece']:.1f} ({100*v['ece_ci95'][0]:.1f}-{100*v['ece_ci95'][1]:.1f}) AUROC {v['auroc']:.3f} ({v['auroc_ci95'][0]:.3f}-{v['auroc_ci95'][1]:.3f})")
print(pd.DataFrame(fields).round(2).to_string(index=False))
