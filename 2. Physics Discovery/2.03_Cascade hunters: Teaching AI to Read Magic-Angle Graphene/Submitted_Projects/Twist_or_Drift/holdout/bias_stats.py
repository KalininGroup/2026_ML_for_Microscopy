"""Recompute paired reference differences, their transfer and the comparison with published angles."""
from pathlib import Path
import numpy as np
import csv,hashlib,argparse,json

def read(f):return json.loads(f.read_text())
def sha(f):return hashlib.sha256(f.read_bytes()).hexdigest()
def save(f,data,verify):
    if verify or f.exists():assert data==read(f),f
    else:f.write_text(json.dumps(data,allow_nan=False,sort_keys=True,indent=2)+'\n')

def extract(root):
    rows=[]
    hashes=[]
    for i in range(5):
        path=root/'calibrate'/f'panel{i}.json'
        data=read(path)
        assert [d['rep']for d in data]==list(np.repeat(np.arange(64),5))
        assert [d['arm']for d in data]==['ipt','qmc','LMF','HF','HF2']*64
        assert data[0]['checked'] and all(d['params']==[1.05,6.,.8]for d in data)
        x=np.array([d['mean']for d in data]).reshape(64,5,3)
        rows.append(x)
        hashes.append(sha(path))
    X=np.stack(rows)
    assert np.isfinite(X).all()
    return X,hashes

def lock(root,verify):
    X,h=extract(root)
    raw={'primary':X[:,:,0]-X[:,:,1],'assigned':np.array([1.05,6.,.8])-X[:,:,1],
         'HF':X[:,:,2]-X[:,:,3],'HF2':X[:,:,2]-X[:,:,4]}
    offsets={k:dict(delta=x.mean(1).tolist(),se=(x.std(1,ddof=1)/8.).tolist(),
              even=x[:,::2].mean(1).tolist(),odd=x[:,1::2].mean(1).tolist())for k,x in raw.items()}
    packet=dict(input_sha=h,offsets=offsets,estimated=X.mean(1).tolist(),seed=912605,per_geometry=64)
    save(root/'locked.json',packet,verify)
    return offsets

def sealed(root):
    assert (root/'locked.sha256').read_text().split()[0]==sha(root/'locked.json')
    return {k:np.asarray(p['delta']) for k,p in lock(root,True).items()}

def estimate(root,table,choi,verify):
    o=sealed(root)
    recs=list(csv.DictReader(table.open()))
    assert sha(table)=='13e1ac60f066a090c76c7d51150d3fc9a5c4aa0119c2597ac8c0878771663327'
    scans=['/'.join([r['dataset'],r['panel']])for r in recs]
    assert scans==['wong2020/fig1c_low_res','wong2020/fig1c_high_res','oh2021/fig1c','oh2021/fig1d']
    p=read(choi)
    z=np.array([[float(r[k])for k in ('theta','eps','w0w1')]for r in recs]+[p['results'][p['primary']]['estimate']['mean']])
    out=dict(original=z.tolist(),half=(z+o['primary']/2).tolist(),primary=(z+o['primary']).tolist(),
             assigned=(z+o['assigned']).tolist())
    for name,q in [('low',-.01),('high',.01)]:out[name]=(z+o['assigned']+[q,0.,0.]).tolist()
    packet=dict(estimate=out,scans=scans+['choi2021natphys/fig4a'],table=sha(table),choi=sha(choi),lock=sha(root/'locked.json'))
    save(root/'forecasts.json',packet,verify)
    return packet

def compare(root,verify):
    # This function is called only after forecasts.json was written and the calibration sealed.
    d=read(root/'forecasts.json')
    assert d['lock']==sha(root/'locked.json')
    theta=np.array([1.06,1.06,1.13,1.13,1.06])
    shots={}
    for k,v in d['estimate'].items():
        z=np.array(v)
        er=abs(z[:,0]-theta)
        outside=(z<np.array([1.,4.,.7])-1e-10)|(z>np.array([1.10,10.,.90])+1e-10)
        pair=abs(z[[0,2],0]-z[[1,3],0])
        shots[k]=dict(error=er.tolist(),mae=float(er[:4].mean()),by_device=er[:4].reshape(2,2).mean(1).tolist(),
                       span=pair.tolist(),avg_span=float(pair.mean()),outside=outside.tolist())
    base=shots['original'];test=shots['primary']
    rules=dict(beats_sealed=test['mae']<base['mae'],beats_constant=test['mae']<.045,
        devices=all(x<=y+1e-12 for x,y in zip(test['by_device'],base['by_device'])),span=test['avg_span']<=base['avg_span']+1e-12)
    out=dict(labels=theta.tolist(),mae_constant=.045,results=shots,criteria=rules,passes=all(rules.values()),forecasts=sha(root/'forecasts.json'))
    print('Primary',test,'criteria',rules)
    save(root/'comparison.json',out,verify)

def check(root,verify):
    offsets=sealed(root)
    arms=['HF','HF2']
    cases=[]
    for j in range(4):
        rows=read(root/'check'/f'panel{j}.json')
        assert [row['arm']for row in rows]==arms*85
        assert [row['rep']for row in rows]==list(np.repeat(np.arange(85),2))
        pts=np.array([r['params'] for r in rows]).reshape(-1,2,3)
        assert np.all(pts[:,0]==pts[:,1])
        if j:assert np.array_equal(pts[:,0],P)
        P=pts[:,0]
        cases.append(np.array([r['mean'] for r in rows]).reshape(-1,2,3))
    assert np.unique(P,axis=0).shape==(85,3)
    keys,inv=np.unique(P[:,1:],axis=0,return_inverse=True)
    F=(np.arange(len(keys))[:,None]==inv).astype(float)
    rng=np.random.default_rng(912607)
    idx=rng.integers(0,len(F),size=(20000,len(F)))
    denom=F.sum(1)[idx].sum(1)[:,None]
    X=np.stack(cases)
    allrows={}
    for u,name in enumerate(arms):
        raw=abs(X[:,:,u]-P).mean(0)
        alt=abs(X[:,:,u]+offsets[name][:4,None,:]-P).mean(0)
        samples=(F@(raw-alt))[idx].sum(1)/denom
        limits=np.percentile(samples,[2.5,97.5],axis=0)
        allrows[name]=dict(raw=raw.mean(0).tolist(),corrected=alt.mean(0).tolist(),
                         gain=(raw-alt).mean(0).tolist(),limits=limits.tolist(),n_angles_better=int(sum(raw[:,0]>alt[:,0])))
    out=dict(families=len(keys),n=len(P),panels=4,constant=float(abs(P[:,0]-1.05).mean()),seed=912607,
        models=allrows,success=all(v['limits'][0][0]>0 for v in allrows.values()))
    print('Control',out)
    save(root/'generalization.json',out,verify)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--table',type=Path,default=Path('real_predictions.csv'))
    p.add_argument('--choi',type=Path,default=Path('results/choi/locked.json'))
    p.add_argument('--verify',action='store_true')
    p.add_argument('--stage',choices=('forecast','compare','check','all'),default='all')
    a=p.parse_args()
    if a.stage in ('forecast','all'):estimate(a.folder,a.table,a.choi,a.verify)
    if a.stage in ('compare','all'):compare(a.folder,a.verify)
    if a.stage in ('check','all'):check(a.folder,a.verify)
