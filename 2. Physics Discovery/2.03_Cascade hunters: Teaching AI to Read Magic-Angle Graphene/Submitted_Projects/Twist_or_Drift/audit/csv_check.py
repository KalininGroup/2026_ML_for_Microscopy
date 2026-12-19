"""Validate the exact CSVs against the pinned challenge split and score dev."""
from pathlib import Path
import csv, json, hashlib, sys, os, numpy as np
from compare_predictions import read,by_id
from cascade_hunters.score import score,report
import cascade_hunters as ch
def assess(path,split):
    ids=set(ch.pseudo_ids(split))
    assert split in ['dev','test']
    assert len(ids)==dict(dev=60,test=240)[split]
    rows=read(path);by_id(rows,ids)
    other='dev' if split=='test' else 'test'
    assert not set(rows).intersection(ch.pseudo_ids(other))
    result={'rows':len(rows),'sha256':hashlib.sha256(Path(path).read_bytes()).hexdigest(),'split':split,'complete':True}
    cols=list(rows.values())[0].keys()
    result['header']=list(cols)
    for k in cols:
        if k!='id':
            v=np.array([float(r[k]) for r in rows.values()])
            result[k]=[float(v.min()),float(v.max())]
    assert all(.99<=float(r['theta'])<=1.11 and 3.99<=float(r['eps'])<=10.01 and .69<=float(r['w0w1'])<=.91 for r in rows.values())
    if split=='dev':
        result['metrics']=score(rows,ch.dev_answers());print(report(result['metrics']))
    return result
if __name__=='__main__':
    d,t=assess(sys.argv[1],'dev'),assess(sys.argv[2],'test')
    assert d['header']==t['header']
    out={'dev':d,'test':t}
    Path(sys.argv[3]).write_text(json.dumps(out,indent=2,sort_keys=True)+'\n')
    print(d['rows'],t['rows'],t['sha256'])
