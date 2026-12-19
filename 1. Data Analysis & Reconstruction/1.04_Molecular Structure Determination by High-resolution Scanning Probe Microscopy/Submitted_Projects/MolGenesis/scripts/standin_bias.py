"""Is a repeated top family in the measured fields a finding, or a stand-in?

    python -P scripts/standin_bias.py <path to ResolveFusion>

Prints (1) which family wins in simulation when the true family is removed from the library, (2) the top candidate
per measured field, (3) the mean score per family over the 13 unknown measured fields and the families in their
top-5 lists. Used for the pentacene note in docs/confidence.md, section 7.
"""
import json, os, sys, numpy as np, pandas as pd
from pathlib import Path
from collections import Counter
rf = Path(sys.argv[1]).resolve(); os.chdir(rf); sys.path.insert(0, str(rf))
from fusion_data import FAM, IDS, N
from fusion_model import read_cases
cases = [(j, X[:, 7]) for j, rep, style, single, X in read_cases() if not style]
G = np.array([c[0] for c in cases]); S = np.stack([c[1] for c in cases]); M = len(G); FAM = np.array(FAM)
share = Counter(FAM); print('library share pentacene', share['pentacene'], '/', N)
# family removed: which family wins?
win = []
for i in range(M):
    s = S[i].copy(); s[FAM == FAM[G[i]]] = -np.inf; win.append(FAM[int(s.argmax())])
c = Counter(win); print('family-removed winners (top 8):', [(k, v, round(v / M, 3)) for k, v in c.most_common(8)])
nonp = [w for w, g in zip(win, G) if FAM[g] != 'pentacene']; print('pentacene wins among non-pentacene family-removed stacks:', sum(w == 'pentacene' for w in nonp), '/', len(nonp))
# by true family: who takes over
for fam in ['tetracene', 'anthracene', 'chrysene', 'perylene', 'terphenyl', 'pyrene', 'phenanthrene', 'H2Pc', 'PTCDA']:
    idx = [i for i in range(M) if FAM[G[i]] == fam]; print(fam, Counter(win[i] for i in idx).most_common(3))
r = pd.read_csv('fusion_results/ranks.csv', dtype={'field': str}); top = r.sort_values('Independent', ascending=False).groupby('field', sort=False).head(1)
print(top[['field', 'candidate']].to_string(index=False))
# mean score per candidate over measured unknown fields (hubness on real images)
unk = r[~r.field.isin(['H2Pc', 'PTCDA', 'repeat'])]; idf = dict(zip(IDS, FAM)); unk = unk.assign(fam=unk.candidate.map(idf))
m = unk.groupby('fam').Independent.mean().sort_values(ascending=False); print(m.round(3).head(8).to_string())
t5 = unk.sort_values('Independent', ascending=False).groupby('field').head(5); print('families in top-5 over 13 fields:', Counter(t5.fam).most_common(6))
