"""Post hoc, after the results were seen. Per-frame AURC for each score and where the false spacings fall in the ranking. Usage: python -E -B posthoc.py"""
import json,collections
from pathlib import Path
import numpy as np
import ten118 as M
K=M.K;here=Path(__file__).resolve().parent;rows=[r for r in json.loads((here/'rows.json').read_text())['rows'] if r['state']=='measurable']
by=collections.defaultdict(list)
for r in rows:by[r['block']].append(r)
per={k:dict(n=len(v),false=sum(r['kind']=='false' for r in v),**{x:K.aurc([r[x] for r in v],K.loss(v)) for x in('evidence','confidence','margin')}) for k,v in sorted(by.items())}
L=np.array([r['kind']=='false' for r in rows]);out=dict(per_frame=per,frames_evidence_below_confidence=sum(p['evidence']<p['confidence'] for p in per.values()),frames_evidence_below_margin=sum(p['evidence']<p['margin'] for p in per.values()),false_in_lowest={})
for x in('evidence','confidence','margin','tool'):
    o=np.argsort([r[x] for r in rows],kind='stable');out['false_in_lowest'][x]={'10%':int(L[o[:int(round(.1*len(rows)))]].sum()),'20%':int(L[o[:int(round(.2*len(rows)))]].sum()),'of':int(L.sum())}
out['auc_false']={x:K.R.auc([-r[x] for r in rows],L) for x in('evidence','confidence','margin','tool')}
(here/'posthoc.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
