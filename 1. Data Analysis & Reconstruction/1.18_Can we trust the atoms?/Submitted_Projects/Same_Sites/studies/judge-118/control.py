"""Control, run after the sealed test, no rule: the same judge with the starter's own detections (Gaussian filter of 1 px, cutoff 0.25) in place of
the ensemble's. If this does as well, the networks are not what makes the rule work.
Usage: python -E -B control.py   (ZHANG118, VASUDEVAN118 and the GPU). Writes control.json."""
import json
import numpy as np
import importlib.util
import judge118 as J
_s=importlib.util.spec_from_file_location('judge_tally',J.HERE/'tally.py');T=importlib.util.module_from_spec(_s);_s.loader.exec_module(T)   # score-118 has a tally.py too
Q=J.Q;E=J.E;R=J.R;S=J.S;SF=J.SF;CUT=J.CUT;TT=J.T
old=E.load(J.ROOT/'ensemble-118'/'weights-synthetic.pt');rows=[]
for cohort,get,b,first in [('zhang',R.frames(),b,None) for b in range(1,20)]+[('vasudevan',R.stack(),0,0)]:
    C=R.consensus(get,b,first)
    for k in C['test']:
        img=C['imgs'][k];shift=C['shifts'][k];base=Q.frame_a(img,shift,C,np.stack([E.norm(D) for D in E.apply(old,img)]))
        raw=SF.predict(img,0.,4,CUT)['xy'];s=SF.predict(img,1.,4,CUT);e,_=TT.pairs_of(raw);lk=TT.links(raw,s['xy']);lab,col=S.sites(raw,shift,C,R.MATCH,R.AMBIG);ds=J.reach(raw,SF.predict(img,1.,4,.25)['xy']);n=0
        for i,j in e:
            L=float(np.hypot(*(raw[i]-raw[j])))
            if L<=TT.LINK or (lk[i]>=0 and lk[j]>=0):continue
            if lab[i]<0 or lab[j]<0:continue
            d=base[n];n+=1;rows.append(dict(cohort=cohort,block=b,frame=int(k),real=d['real'],cutoff_loss=d['cutoff_loss'],starter=float(max(ds[i],ds[j]))))
    print(cohort,b,flush=True)
def part(D):
    D=[r for r in D if r['cutoff_loss']];real=np.array([r['real'] for r in D],bool);w=np.array([r['starter'] for r in D])
    return dict(cutoff_losses=len(D),real=int(real.sum()),spurious=int((~real).sum()),kept_real=int(((w<=T.RADIUS)&real).sum()),cleared_spurious=int(((w>T.RADIUS)&~real).sum()),
                radius_curve=[dict(radius=x,kept=round(T.shares(w<=x,real)[0],4),cleared=round(T.shares(w<=x,real)[1],4)) for x in T.GRID])
out=dict(note='run after the sealed test; no rule',pilot=part([r for r in rows if r['cohort']=='zhang' and r['block']<3]),zhang=part([r for r in rows if r['cohort']=='zhang' and r['block']>=3]),vasudevan=part([r for r in rows if r['cohort']=='vasudevan']))
(J.HERE/'control.json').write_text(json.dumps(out,indent=1));print(json.dumps(out,indent=1))
