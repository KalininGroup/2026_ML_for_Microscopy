"""Post hoc, after the results were seen: is the ranking a border effect? ranking-118 excluded detections near the edge and this study did not.
Distance to the border is the smaller distance of the two raw endpoints to the image edge. Interior means at least one median spacing of the frame from the edge.
Usage: python -E -B border.py"""
import json,collections
from pathlib import Path
import numpy as np
import ten118 as M
K=M.K;here=Path(__file__).resolve().parent;src=json.loads((here/'rows.json').read_text());F=M.load();sp={f['frame']:f['median_raw_spacing_px'] for f in src['frames']}
raw={k:M.T.detect(img)['raw'] for k,(img,xy) in enumerate(F,1)};h,w=F[0][0].shape
def edge(p):return float(min(p[0],p[1],w-1-p[0],h-1-p[1]))
rows=[dict(r,border=min(edge(raw[r['block']][r['i']]),edge(raw[r['block']][r['j']]))) for r in src['rows'] if r['state']=='measurable']
for r in rows:r['interior']=bool(r['border']>=sp[r['block']])
L=np.array([r['kind']=='false' for r in rows]);names=('evidence','confidence','margin','border')
def cmp(sel,B=10000):
    by=collections.defaultdict(list)
    for r in sel:by[r['block']].append(r)
    ks=sorted(by);rng=np.random.default_rng(118);a={x:K.aurc([r[x] for r in sel],K.loss(sel)) for x in names};d=[]
    for _ in range(B):
        s=[r for p in rng.choice(len(ks),len(ks)) for r in by[ks[p]]];l=K.loss(s);e=K.aurc([r['evidence'] for r in s],l);d.append([e-K.aurc([r[x] for r in s],l) for x in('confidence','margin','border')])
    d=np.array(d);q=lambda v:[float(x) for x in np.quantile(v,[.025,.975])]
    return dict(n=len(sel),false=int(sum(r['kind']=='false' for r in sel)),no_ranking=float(K.loss(sel).mean()),aurc=a,
        evidence_minus={x:dict(diff=a['evidence']-a[x],relative=(a['evidence']-a[x])/a[x],ci=q(d[:,k])) for k,x in enumerate(('confidence','margin','border'))})
out=dict(false_spacings=int(L.sum()),false_not_interior=int(sum(r['kind']=='false' and not r['interior'] for r in rows)),real_not_interior=int(sum(r['kind']=='real' and not r['interior'] for r in rows)),
    auc_false={x:K.R.auc([-r[x] for r in rows],L) for x in ('evidence','confidence','margin','tool','border')},all=cmp(rows),interior=cmp([r for r in rows if r['interior']]))
(here/'border.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
