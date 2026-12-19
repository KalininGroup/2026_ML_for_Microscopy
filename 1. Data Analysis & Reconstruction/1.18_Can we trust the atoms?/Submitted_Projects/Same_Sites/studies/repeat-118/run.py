"""Sealed run. Usage: python -E -B run.py   (needs ZHANG118 and VASUDEVAN118; writes rows.csv and blocks.json)"""
import json,csv,hashlib,sys
from pathlib import Path
import numpy as np
import repeat118 as R
here=Path(__file__).resolve().parent;lock=json.loads((here/'protocol.lock.json').read_text())
for f,h in lock['files'].items():assert hashlib.sha256((here/f).read_bytes()).hexdigest()==h,f+' changed after the lock'
S=json.loads((here/'pilot.json').read_text())['width_px'];F=('cohort','block','frame','real','evidence','tool','margin','confidence','length','agreement','returns');rows=[];blocks=[]
def do(cohort,get,b,first=None):
    try:C=R.consensus(get,b,first)
    except Exception as e:blocks.append(dict(cohort=cohort,block=b,scored=False,reason='truth failed: '+type(e).__name__));return
    info=dict(cohort=cohort,block=b,reference_frames=len(C['ref']),test_frames=len(C['test']),dropped=C['dropped'],nodes=C['nodes'],confirmed=len(C['cols']),margin=round(C['margin'],2))
    info['scored']=bool(len(C['ref'])>=15 and len(C['test'])>=3 and len(C['cols'])>=.95*C['nodes'])
    if info['scored']:
        n=ex=0
        for k in C['test']:
            r,_=R.score_frame(C['imgs'][k],C['shifts'][k],C,S);n+=len(r)
            for q in r:
                if q['excluded']:ex+=1
                else:rows.append(dict(q,cohort=cohort,block=b,frame=k,real=int(q['real'])))
        info.update(candidates=n,excluded=ex)
    blocks.append(info);print(info,flush=True)
z=R.frames()
for b in range(3,20):do('zhang',z,b)
do('vasudevan',R.stack(),0,0)
with (here/'rows.csv').open('w',newline='') as f:
    w=csv.DictWriter(f,F,extrasaction='ignore');w.writeheader();w.writerows(rows)
(here/'blocks.json').write_text(json.dumps(blocks,indent=1))
