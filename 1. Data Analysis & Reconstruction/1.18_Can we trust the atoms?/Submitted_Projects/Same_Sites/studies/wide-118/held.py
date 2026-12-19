"""The retrained ensemble on the held-out repeated scans, once. Usage: python -E -B held.py   (GPU; ZHANG118 and VASUDEVAN118; writes held_sites.json)
Same frames, consensus columns, finder, cutoff and vote as ensemble-118/run.py; only the weights differ."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent;ROOT=HERE.parent;sys.path.insert(0,str(ROOT/'ensemble-118'))
import ens118 as E
lock=json.loads((HERE/'held.lock.json').read_text())
for f,h in lock['files'].items():assert hashlib.sha256((HERE/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
assert not (HERE/'held_sites.json').exists(),'the held-out run was already made'
old=E.load(ROOT/'ensemble-118'/'weights-synthetic.pt');new=E.load(HERE/'weights-wide.pt');prev=json.loads((ROOT/'ensemble-118'/'rows.json').read_text());out={}
for cohort,get,blocks in(('zhang',E.R.frames(),[(b,None) for b in range(3,20)]),('vasudevan',E.R.stack(),[(0,0)])):
    S=[]
    for b,first in blocks:
        C=E.R.consensus(get,b,first)
        for k in C['test']:
            img=C['imgs'][k];A=E.arms(img,np.stack([E.norm(D) for D in E.apply(old,img)]),*E.DET);mw=np.stack([E.norm(D) for D in E.apply(new,img)])
            W=E.arms(img,mw,*E.DET);t=E.site_table(dict(starter=A['starter'],old=A['ensemble'],wide=W['ensemble'],wide_no_vote=E.arms(img,mw,E.DET[0],0.)['ensemble']),C['shifts'][k],C);S.append(dict(t,block=b,frame=k))
        print(cohort,b,flush=True)
    # the starter and the first ensemble must reproduce the stored tables of ensemble-118, frame for frame
    P=prev[cohort]['sites'];assert len(P)==len(S) and all(p['block']==s['block'] and p['frame']==s['frame'] and p['starter']==s['starter'] and p['ensemble']==s['old'] for p,s in zip(P,S)),cohort+': differs from ensemble-118'
    out[cohort]=S
(HERE/'held_sites.json').write_text(json.dumps(out))
