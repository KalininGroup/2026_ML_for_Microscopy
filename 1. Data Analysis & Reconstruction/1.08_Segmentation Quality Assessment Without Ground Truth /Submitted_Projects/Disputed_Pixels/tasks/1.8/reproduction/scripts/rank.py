"""Fit on development groups only. Prediction consumes feature rows, never evaluation keys."""
import argparse,csv,json
from functools import lru_cache
from pathlib import Path
import numpy as np
from scipy.stats import rankdata
from sklearn.ensemble import ExtraTreesRegressor
from features import ROOT,inventory,split

def dump_csv(path,rows,keys=None):
    rows=list(rows)
    path.parent.mkdir(parents=True,exist_ok=True)
    with path.open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=keys or list(rows[0]));writer.writeheader();writer.writerows(rows)

def get_features(rec):
    return json.loads((ROOT/'cache/features'/rec[0]/(rec[1]+'.json')).read_text())

def target(ds,case):
    return json.loads((ROOT/'cache/targets'/ds/(case+'.json')).read_text())

def matrix(rows):
    x=np.array([[r['f'][k] for k in sorted(r['f'])] for r in rows])
    return np.column_stack([x,rankdata(x,axis=0)/len(rows)])

@lru_cache(None)
def fit(ds,excluded):
    records=[r for r in inventory().values() if r[0]==ds and split(ds,r[1],r[-1])=='development' and r[-1]!=excluded]
    if not records: return None,[]
    X=[];Y=[]
    for rec in records:
        rows=get_features(rec)['rows'];truth=target(ds,rec[1])
        y=np.array([truth[r['id']] for r in rows])
        # Normalize the target across alternatives of the same volume.
        if ds!='sem': y=(y-y.min())/max(np.ptp(y),1e-8)
        X.append(matrix(rows));Y.extend(y)
    m=ExtraTreesRegressor(n_estimators=192,min_samples_leaf=2 if ds=='sem' else 1,
                          max_features=.7,random_state=1801,n_jobs=1)
    return m.fit(np.vstack(X),Y),[r[1] for r in records]

def predict(data,method,reverse=False):
    rows=data['rows'][::-1] if reverse else data['rows']
    ds=data['dataset'];base=np.array([r['f']['support'] for r in rows])
    model,used=(None,[]) if method=='baseline' else fit(ds,data['group'] if data['split']=='development' else '')
    if model is not None:
        x=np.ascontiguousarray(matrix(rows),dtype=np.float32)
        # Each sklearn regression tree consumes float32 and returns a scalar leaf mean.
        # Evaluate once per tree so votes and the ensemble share the same outputs.
        votes=np.stack([tree.tree_.predict(x).reshape(len(x)) for tree in model.estimators_])
        score=votes.sum(axis=0)/len(votes)
        if ds!='sem': votes=None
    else: score=base;votes=None
    ordered=sorted(range(len(rows)),key=lambda i:(-score[i],rows[i]['digest'],rows[i]['id']))
    top,second=ordered[:2];span=max(float(np.ptp(score)),1e-8)
    margin=float(score[top]-score[second])
    uncertainty=1-margin/span
    if votes is not None:
        # Split each tree's vote across exact top ties.
        leaders=votes==votes.max(axis=1,keepdims=True)
        uncertainty=(uncertainty+1-float((leaders[:,top]/leaders.sum(1)).mean()))/2
    return [dict(candidate=rows[i]['id'],rank=j+1,score=float(score[i]),baseline_score=float(base[i]),
                 digest=rows[i]['digest']) for j,i in enumerate(ordered)],float(uncertainty),float(margin),used

def run(stage,method):
    records=inventory()
    out=ROOT/('review' if stage=='first' else 'results')/method
    scores=[];queue=[];sem=[];recipes={};cases=[]
    for rec in records.values():
        ds,case,image,paths,group=rec;part=split(ds,case,group)
        if stage=='first' and part!='development' and case!='WL001':continue
        d=get_features(rec)
        rows,u,gap,used=predict(d,method)
        assert predict(d,method,True)==(rows,u,gap,used)
        assert group not in {records[c][-1] for c in used}
        assert set(paths)=={r['candidate'] for r in rows} and len(paths)==len(rows)
        assert all(r['score']>=s['score'] for r,s in zip(rows,rows[1:]))
        fold=ds+'/'+(group if part=='development' else 'all-development')
        recipes[fold]=used;cases.append((ds,case,len(rows)))
        for r in rows:
            scores.append(dict(dataset=ds,case=case,split=part,group=group,fit=fold,**r))
        if ds=='sem':
            sem.extend(dict(image_id=case,rank=r['rank'],slot=r['candidate'],mask=paths[r['candidate']].relative_to(SEM_PATH),
                            predicted_proofread=int(r['rank']==1)) for r in rows)
        else:
            dump_csv(out/'submissions'/ds/(case+'.csv'),[{'file':r['candidate']} for r in rows])
        with np.load(ROOT/'cache/features'/ds/(case+'.npz')) as bank:
            mp=bank[rows[0]['candidate']]
        maximum=np.unravel_index(mp.argmax(),mp.shape)
        folder=out/'maps'/ds;folder.mkdir(parents=True,exist_ok=True)
        np.savez_compressed(folder/(case+'.npz'),risk=mp,z=d['z'],shape=d['shape'],selected=rows[0]['candidate'])
        queue.append(dict(dataset=ds,case=case,split=part,selected=rows[0]['candidate'],uncertainty=u,
                          top_gap=gap,region_z=d['z'][maximum[0]],region_grid_y=int(maximum[1]),
                          region_grid_x=int(maximum[2]),peak_risk=float(mp[maximum])))
    dump_csv(out/'scores.csv',scores);dump_csv(out/'sem_rankings.csv',sem)
    queue.sort(key=lambda r:(r['dataset'],-r['uncertainty'],r['case']))
    for ds in ('cryo','placenta','sem'):
        for i,r in enumerate(r for r in queue if r['dataset']==ds): r['priority_within_dataset']=i+1
    dump_csv(out/'review_queue.csv',queue)
    (out/'training_cases.json').write_text(json.dumps(recipes,indent=2))
    print(stage,method,'cases',len(cases),'candidates',len(scores))

from extract import SEM as SEM_PATH
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('stage',choices=['first','all']);p.add_argument('method',choices=['baseline','learned'])
    a=p.parse_args();run(a.stage,a.method)
