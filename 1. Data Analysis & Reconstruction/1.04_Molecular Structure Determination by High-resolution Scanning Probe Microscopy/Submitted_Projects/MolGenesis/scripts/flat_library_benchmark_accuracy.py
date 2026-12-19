"""Top-1 accuracy of the Independent stage on the regenerated simulated stacks, original library against flat library.
    python -P eval_flat_bench.py <original ResolveFusion> <copy with flat library and regenerated cache> <flat_all.json> <out json>"""
import json, sys
from pathlib import Path
import numpy as np
a, b, fj, outp = [Path(x) for x in sys.argv[1:5]]; rng = np.random.default_rng(7)
flat = set(json.loads(fj.read_text()).keys()) | {'H2Pc_ref'}; ids = [g['id'] for g in json.loads((a / 'catalog.json').read_text())]; N = len(ids)
def load(rf):
    G, ok, lead = [], [], []
    for j in range(N):
        for rep in range(2):
            with np.load(rf / 'fusion_cache' / f'{j:03d}_{rep}_0.npz') as q: s = q['free'].mean(0)
            o = np.argsort(-s); G.append(j); ok.append(o[0] == j); lead.append(float(s[o[0]] - s[o[1]]))
    return np.array(G), np.array(ok), np.array(lead)
def ci(ok, G, idx):
    mol = np.unique(G[idx]); by = {m: idx[G[idx] == m] for m in mol}; v = [ok[np.concatenate([by[m] for m in rng.choice(mol, len(mol))])].mean() for _ in range(2000)]
    return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
G, ok0, l0 = load(a); _, ok1, l1 = load(b); isflat = np.array([ids[j] in flat for j in G]); res = {}
for name, idx in dict(all=np.arange(len(G)), flattened_molecules=np.flatnonzero(isflat), untouched_molecules=np.flatnonzero(~isflat)).items():
    d = [ (ok1[i].mean() - ok0[i].mean()) for i in [np.concatenate([np.flatnonzero(G == m) for m in rng.choice(np.unique(G[idx]), len(np.unique(G[idx])))]) for _ in range(2000)] ]
    res[name] = dict(n_stacks=int(len(idx)), n_molecules=int(len(np.unique(G[idx]))), original=float(ok0[idx].mean()), original_ci95=ci(ok0, G, idx), flat=float(ok1[idx].mean()), flat_ci95=ci(ok1, G, idx), change=float(ok1[idx].mean() - ok0[idx].mean()), change_ci95=[float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))])
    print(name, res[name])
outp.write_text(json.dumps(res, indent=1))
