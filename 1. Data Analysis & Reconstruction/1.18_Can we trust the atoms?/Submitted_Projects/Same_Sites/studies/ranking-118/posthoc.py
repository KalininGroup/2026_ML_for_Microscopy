"""Post hoc, after scoring. (1) Real-only ranking with the error uncapped, as PROTOCOL.md words it; the locked code capped it at 2 px.
(2) Where the error floor comes from. Reads rows.json, writes posthoc.json. Usage: python -E -B posthoc.py"""
import json,collections
from pathlib import Path
import numpy as np
import rank118 as K
here=Path(__file__).resolve().parent;rows=[r for r in json.loads((here/'rows.json').read_text())['zhang']['rows'] if r['state']=='measurable' and r['kind']=='real']
NAMES=('evidence','confidence','margin','tool')
def gains(rs):
    L=np.array([r['err'] for r in rs]);rnd=L.mean();orc=K.aurc(-L,L);return [(rnd-K.aurc([r[n] for r in rs],L))/(rnd-orc) for n in NAMES]
by=collections.defaultdict(list)
for r in rows:by[r['block']].append(r)
ks=sorted(by);rng=np.random.default_rng(118);bt=np.array([gains([r for p in rng.choice(len(ks),len(ks)) for r in by[ks[p]]]) for _ in range(10000)])
g=gains(rows);d=np.array([r['enh_px']-r['ref_px'] for r in rows]);dr=np.array([r['raw_px']-r['ref_px'] for r in rows]);e=np.abs(d)
frac=lambda v:float(np.mean(np.abs(v-np.round(v))<1e-9))
out=dict(n=len(rows),uncapped_gain={n:dict(gain=float(g[k]),ci=[float(x) for x in np.quantile(bt[:,k],[.025,.975])]) for k,n in enumerate(NAMES)},above_cap=int((e>2).sum()),
    signed_smoothed_minus_reference_px=dict(mean=float(d.mean()),sd=float(d.std()),median=float(np.median(d))),signed_raw_minus_reference_px=dict(mean=float(dr.mean()),sd=float(dr.std())),
    reference_px=dict(median=float(np.median([r['ref_px'] for r in rows])),sd=float(np.std([r['ref_px'] for r in rows]))),
    smoothed_px=dict(sd=float(np.std([r['enh_px'] for r in rows])),share_of_squared_lengths_integer=frac(np.array([r['enh_px'] for r in rows])**2)))
(here/'posthoc.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
