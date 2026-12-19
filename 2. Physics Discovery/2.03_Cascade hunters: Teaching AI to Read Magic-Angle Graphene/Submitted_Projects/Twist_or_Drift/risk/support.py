"""Post hoc control. Drop an entire acquisition block if one endpoint falls beyond support."""
import numpy as np
from pathlib import Path
import json,argparse,hashlib
from stats import compute,BG

def measure(folder):
    src=folder/'test/scores.csv.gz'
    log=json.loads((folder/'test/audit.json').read_text())
    assert hashlib.sha256(src.read_bytes()).hexdigest()==log['score_sha256']
    d=np.genfromtxt(src,names=True,delimiter=',')
    group=((d['source']*8+d['rep'])*4+d['drift']).astype(int)
    ix=np.lexsort((d['code'],d['render'],group))
    assert np.array_equal(group[ix],np.repeat(np.arange(3072),16))
    assert np.array_equal((8*d['render']+d['code'])[ix],np.tile(np.arange(16),3072))
    clean=np.bincount(group,weights=(d['outside']>0).astype(int))==0
    use=d[clean[group]]
    assert len(np.unique(use['source']))==96 and len(np.unique(use['family']))==24
    assert (use['outside']==0).all()
    for i in range(4):assert len(np.unique(use['family'][use['drift']==i]))==24
    cuts=json.loads((folder/'locked.json').read_text())['cuts']
    rec=compute(use,cuts)
    ans=dict(all_blocks=len(clean),clean_blocks=int(clean.sum()),source_count=rec['sources'],
        outside_pairs=int((d['outside']>0).sum()),retained=len(use),by_drift=np.bincount(np.where(clean)[0]%4).tolist(),
        limit=rec['success'],standard={},equal_drift={})
    for key in ('native','uniform'):
        ans['standard'][key]={}
        ans['equal_drift'][key]={}
        for name in BG:
            q=rec[key][name]
            ans['standard'][key][name]=dict(auc=q['auc']['mean'],
                **{i:{k:v for k,v in m.items() if k not in ('by_family',)} for i,m in q['safer'].items()})
            ans['equal_drift'][key][name]={i:float(np.mean([b[name]['safer'][i]['mean']for b in rec[key+'_drift']]))for i in ('tpr','fpr')}
    return ans
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path);p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    res=measure(a.folder);dst=a.folder/'supported.json'
    if a.verify or dst.is_file():assert res==json.loads(dst.read_text())
    else:dst.write_text(json.dumps(res,allow_nan=False,indent=2,sort_keys=True)+'\n')
    print(res['clean_blocks'],res['limit'],res['standard']['native']['both'],flush=True)
