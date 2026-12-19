"""Open-set detection split into near and far unknowns.

    python scripts/near_far_unknowns.py <path to ResolveFusion> <pair_similarity.npy> <out dir>

An "unknown" here is a simulated stack whose true molecule has been removed from the library. It is NEAR if the
library still holds a close look-alike of it (high noise-free image similarity to its nearest other molecule, from
scripts/lookalike_difficulty.py) and FAR otherwise. For each quartile of that similarity: AUROC for telling the
truth-removed stacks of that quartile from all 384 truth-present stacks, using the lead (top minus second) and the
top score; and the share of truth-removed stacks whose lead exceeds the median truth-present lead ("confident and
wrong"). Intervals: 2000 resamples of molecules.
"""
import json, os, sys
from pathlib import Path
import numpy as np
rf, simp, out = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve(), Path(sys.argv[3]).resolve(); out.mkdir(parents=True, exist_ok=True)
os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_model import read_cases                 # noqa: E402
rng = np.random.default_rng(5)
cases = [(j, X[:, 7]) for j, rep, style, single, X in read_cases() if not style]
G = np.array([c[0] for c in cases]); S = np.stack([c[1] for c in cases]); M = len(G)
sim = np.load(simp).copy(); np.fill_diagonal(sim, -1); near = sim.max(1)[G]
def lead_top(S):
    s = -np.sort(-S, 1); return s[:, 0] - s[:, 1], s[:, 0]
lead_in, top_in = lead_top(S); Sr = S.copy(); Sr[np.arange(M), G] = -np.inf; lead_out, top_out = lead_top(Sr)
auc = lambda pos, neg: float((pos[:, None] > neg[None]).mean() + .5 * (pos[:, None] == neg[None]).mean())
def ci(fn, idx):
    mol = np.unique(G[idx]); by = {m: idx[G[idx] == m] for m in mol}; allm = np.unique(G); bya = {m: np.flatnonzero(G == m) for m in allm}; v = []
    for _ in range(2000):
        i = np.concatenate([by[m] for m in rng.choice(mol, len(mol))]); a = np.concatenate([bya[m] for m in rng.choice(allm, len(allm))]); v.append(fn(i, a))
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
edges = np.quantile(near, [0, .25, .5, .75, 1]); rows = []; ALL = np.arange(M); med = float(np.median(lead_in))
for q, name in enumerate(["far (most distinct quarter)", "second quarter", "third quarter", "near (closest look-alike quarter)"]):
    idx = np.flatnonzero((near >= edges[q]) & ((near <= edges[q + 1]) if q == 3 else (near < edges[q + 1])))
    f1 = lambda i, a: auc(lead_in[a], lead_out[i]); f2 = lambda i, a: auc(top_in[a], top_out[i]); f3 = lambda i, a: float((lead_out[i] > med).mean())
    rows.append(dict(band=name, similarity=[float(edges[q]), float(edges[q + 1])], n=int(len(idx)), auroc_lead=f1(idx, ALL), auroc_lead_ci95=ci(f1, idx), auroc_top=f2(idx, ALL), auroc_top_ci95=ci(f2, idx),
                     confident_and_wrong=f3(idx, ALL), confident_and_wrong_ci95=ci(f3, idx)))
res = dict(n=M, overall_auroc_lead=auc(lead_in, lead_out), overall_auroc_top=auc(top_in, top_out), median_lead_present=med, bands=rows)
(out / "near_far_unknowns.json").write_text(json.dumps(res, indent=1))
print(f"overall AUROC lead {res['overall_auroc_lead']:.3f} top {res['overall_auroc_top']:.3f}")
for r in rows: print(f"{r['band']:36s} n={r['n']:3d} AUROC lead {r['auroc_lead']:.2f} ({r['auroc_lead_ci95'][0]:.2f}-{r['auroc_lead_ci95'][1]:.2f}) top {r['auroc_top']:.2f} ({r['auroc_top_ci95'][0]:.2f}-{r['auroc_top_ci95'][1]:.2f}) confident-and-wrong {100*r['confident_and_wrong']:.0f} % ({100*r['confident_and_wrong_ci95'][0]:.0f}-{100*r['confident_and_wrong_ci95'][1]:.0f})")
