"""After both registered runs, with no rule: the retrained ensemble on the unseen procedural test scenes, scored as in ensemble-118/posthoc.py.
Usage: python -E -B posthoc.py   (GPU). Writes posthoc.json."""
import sys,json
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'ensemble-118'))
import ens118 as E
import tally as T
T.ARMS=('starter','old','wide');old=E.load(ROOT/'ensemble-118'/'weights-synthetic.pt');new=E.load(HERE/'weights-wide.pt');which='synthetic'
im=T.rd(ROOT/'identity'/'inputs'/which/'images.npz');n=len(im['shape']);D={a:[] for a in T.ARMS}
for i in range(n):
    x=im['values'][im['cut'][i]:im['cut'][i+1]].reshape(im['shape'][i]).astype(float);A=E.arms(x,np.stack([E.norm(d) for d in E.apply(old,x)]),*E.DET);W=E.arms(x,np.stack([E.norm(d) for d in E.apply(new,x)]),*E.DET)
    for a,p in(('starter',A['starter']),('old',A['ensemble']),('wide',W['ensemble'])):D[a].append(np.asarray(p,float).reshape(-1,2))
det={}
for a in T.ARMS:
    det['%s_%s'%(which,a)]=np.concatenate(D[a]);det['%s_%s_cut'%(which,a)]=np.cumsum([0]+[len(p) for p in D[a]])
S,NE,SP=T.per_image(which,det);out=dict(images=n,reference_spacings=int(NE.sum()),table={a:T.row(S[a].sum(0),NE.sum()) for a in T.ARMS},note='run after both registered tests; no rule')
(HERE/'posthoc.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
