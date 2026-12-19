"""Post hoc diagnostic on the development blocks 1 and 2 only: is the short reading of nearest-neighbour spacings a selection effect?
For every real detection, all detected lattice neighbours are measured, and the nearest one is compared with the rest. Also the ranking on held-out rows with the offset removed.
Usage: python -E -B offset.py   (needs ZHANG118; writes offset.json)"""
import json,collections
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
import rank118 as K
R=K.R;T=K.T;here=Path(__file__).resolve().parent;get=R.frames();allp=[];nn=[];enh_all=[];enh_nn=[]
for b in(1,2):
    C=R.consensus(get,b);cols=C['cols'];med=np.median(cKDTree(cols).query(cols,k=2)[0][:,1])
    for k in C['test']:
        det=T.detect(C['imgs'][k]);raw=det['raw'];lab,col=R.label_sites(raw,C['shifts'][k],C);lk=T.links(raw,det['enh']);ok=np.nonzero(lab==1)[0]
        for i in ok:
            cand=[(j,np.hypot(*(cols[col[i]]-cols[col[j]]))) for j in ok if j!=i];cand=[(j,r) for j,r in cand if r<1.2*med]
            if len(cand)<2:continue
            d=np.array([np.hypot(*(raw[i]-raw[j]))-r for j,r in cand]);allp+=d.tolist();nn.append(d[np.argmin([np.hypot(*(raw[i]-raw[j])) for j,_ in cand])])
            if lk[i]>=0:
                e=[(np.hypot(*(det['enh'][lk[i]]-det['enh'][lk[j]]))-r,np.hypot(*(raw[i]-raw[j]))) for j,r in cand if lk[j]>=0]
                if len(e)>=2:enh_all+=[x for x,_ in e];enh_nn.append(e[int(np.argmin([y for _,y in e]))][0])
S=lambda v:dict(n=len(v),mean=float(np.mean(v)),sd=float(np.std(v)))
out=dict(development_blocks=[1,2],raw_all_lattice_neighbours=S(allp),raw_nearest_only=S(nn),smoothed_all_lattice_neighbours=S(enh_all),smoothed_nearest_only=S(enh_nn))
# held-out rows, offset removed: error measured from the median signed difference of each block
rows=[r for r in json.loads((here/'rows.json').read_text())['zhang']['rows'] if r['state']=='measurable' and r['kind']=='real'];by=collections.defaultdict(list)
for r in rows:by[r['block']].append(r)
for rs in by.values():
    m=np.median([r['enh_px']-r['ref_px'] for r in rs])
    for r in rs:r['c']=abs(r['enh_px']-r['ref_px']-m)
NAMES=('evidence','confidence','margin')
def gains(rs):
    L=np.array([r['c'] for r in rs]);rnd=L.mean();orc=K.aurc(-L,L);return [(rnd-K.aurc([r[n] for r in rs],L))/(rnd-orc) for n in NAMES]+[rnd]
ks=sorted(by);rng=np.random.default_rng(118);bt=np.array([gains([r for p in rng.choice(len(ks),len(ks)) for r in by[ks[p]]]) for _ in range(10000)]);g=gains(rows)
out['held_out_real_offset_removed']=dict(mean_error_px=g[3],gain={n:dict(gain=float(g[k]),ci=[float(x) for x in np.quantile(bt[:,k],[.025,.975])]) for k,n in enumerate(NAMES)})
(here/'offset.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
