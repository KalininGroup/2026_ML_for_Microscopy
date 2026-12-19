"""Reconstruct archived paths. The trace information and labels never enter the policy."""
import json,gzip,sys,csv,os
from pathlib import Path
import numpy as np,pandas as pd
D=Path(__file__).parent
C=D.parent/'Blind calibration 325'
sys.path.insert(0,str(C))
from environment import loadmodel,run,decode,tune_focus,sha,P,E
from calibration import policy
from evaluate import check
from increment import cost
stages={24:'focus',45:'network',47:'stig',48:'refocus',51:'finish',53:'late',63:'probe',65:'undo',73:'return'}
def analyze(folder):
    check();net,m=loadmodel()
    rows=[]
    for p in sorted(folder.glob('*.jsonl')):
        with gzip.open(p.with_suffix('.csv.gz'),'rt')as f:
            bank={tuple(int(a[k])for k in ('j','i','z','x','y')):np.array([float(a['f'+str(i)])for i in range(19)])for a in csv.DictReader(f)}
        for line in p.read_text().splitlines():
            r=json.loads(line)
            if r['rule'] not in ['agreement','flip','auto','plain']:continue
            log=[]
            def get(pos,i):
                parent=sys._getframe(1)
                while parent and parent.f_code!=tune_focus.__code__:parent=parent.f_back
                phase=stages[parent.f_lineno]if parent else 'prefix'
                f=bank[r['j'],i,*pos]
                log.append((phase,f[17],f[0]))
                return f
            got=run(tuple(r['start']),get,net,m,r['rule'],policy)
            assert all(got[k]==r[k]for k in ['path','exact','requests','end'])
            seq=np.cumsum([r['start']]+decode(r['path']),axis=0)
            q=r['paid'];hits=np.where((seq[q:]==0).all(1))[0]+q
            why='never'if not len(hits)else 'exact' if r['exact']else 'left'
            last=int(hits[-1])if len(hits)else None
            out=dict(field=r['field'],mag=r['mag'],arm=r['rule'],j=r['j'],group='primary'if r['j']<16 else 'mixed',status=why,
                n=len(log),hitcount=len(hits),first=int(hits[0]+1)if len(hits)else None,last=last+1 if len(hits)else None)
            if why=='left':
                s=np.array([i[1:]for i in log[q:]])
                pre=seq[-1]
                target=np.argmax(s,axis=0)
                finalstart=len(log)-sum(i[0]=='return' for i in log)
                out.update(stage=log[last+1][0],affordable=cost(tuple(pre),(0,0,0),2)<=25-len(log),
                 weak_picks_hit=int(q+target[0]in hits),multi_picks_hit=int(q+target[1]in hits),
                 first_weak_rise=log[last+1][1]>log[last][1],final_weak_rise=log[-1][1]>log[last][1],final_ms_rise=log[-1][2]>log[last][2],
                 returned=finalstart<len(log),axis='zxy'[np.argmax(abs(seq[last+1]))],remaining=25-len(log))
            rows.append(out)
    frame=pd.DataFrame(rows);assert len(frame)==768
    frame.to_csv(D/'departures.csv',index=False)
    t=frame[(frame.group=='primary')&(frame.mag==250000)&(frame.status=='left')]
    print(pd.crosstab(t.arm,t.stage).to_string())
    print(t[['affordable','weak_picks_hit','multi_picks_hit','first_weak_rise','final_weak_rise','final_ms_rise','returned']].astype(int).groupby(t.arm).sum().to_string())
    print(t[t.arm=='agreement'][['field','j','first','last','stage','axis','n','remaining']].to_string(index=False))
if __name__=='__main__':analyze(C/'records')

