"""Replay all starts under the fixed policy family. One table is loaded per volume."""
from pathlib import Path
import csv,gzip,hashlib,os,sys,json
from concurrent.futures import ProcessPoolExecutor
from signals import WORK,FOLDS,VOLS,HERE,read,np,DATESPLIT
from replay import replay,encode

def models_for(v,fold):
    out=[]
    for ext in ['','_augmented','_scalar','_seed2','_seed3']:
        with np.load(WORK/'models'/('fold%d%s.npz'%(fold,ext))) as m:
            assert v not in m['train'] and set(m['train'])==set(FOLDS[fold]['train'])
            out.append(dict(m))
    return out

def cases(v):
    with open(HERE/'starts.csv',newline='') as f:
        return [r for r in csv.DictReader(f) if r['volume']==v]

def trial_seed(case,rep):
    return int.from_bytes(hashlib.sha256(('native325|'+str(rep)+'|'+case).encode()).digest()[:8],'big')

def work(v):
    rows=cases(v)
    fold=int(rows[0]['outer_fold'])
    models=models_for(v,fold)
    held=next(m for m in DATESPLIT if v in m['val'])
    with np.load(WORK/'models'/('fold%d.npz'%held['fold'])) as model:
        assert set(model['train'])==set(held['train'])
        date_model=[dict(model)]
    table=read(v)
    config=json.loads((HERE/'plan.json').read_text())
    target=WORK/'runs'/(v+'.csv.gz')
    if target.exists():raise FileExistsError(target)
    count=0
    with gzip.open(target.with_suffix('.partial'),'wt',newline='') as stream:
        writer=None
        for arm in config['arms']:
            for cap in config['caps']:
                for rep in range(config['random_repeats'] if arm=='random' else 1):
                    for case in rows:
                        start=tuple(int(case[k]) for k in ('z','x','y'))
                        if arm=='date':
                            stats,path=replay(table,start,cap,'learned',date_model,trial_seed(case['case_id'],rep))
                        else:
                            stats,path=replay(table,start,cap,arm,models,trial_seed(case['case_id'],rep))
                        record=dict(z=start[0],x=start[1],y=start[2],cap=cap,arm=arm,rep=rep,**stats,path=encode(path))
                        if writer is None:
                            writer=csv.DictWriter(stream,fieldnames=list(record))
                            writer.writeheader()
                        writer.writerow(record)
                        count+=1
    target.with_suffix('.partial').replace(target)
    return v,count

if __name__=='__main__':
    from lock import verify
    verify()
    (WORK/'runs').mkdir(exist_ok=True)
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','5'))) as pool:
        for record in pool.map(work,VOLS):print(record,flush=True)

