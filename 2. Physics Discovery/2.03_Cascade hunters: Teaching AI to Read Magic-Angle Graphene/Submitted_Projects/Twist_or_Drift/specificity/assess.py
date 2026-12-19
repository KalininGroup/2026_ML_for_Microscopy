"""Fit operating points on the development cube and apply them once to unseen materials."""
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from scipy.optimize import minimize_scalar
import io,csv,gzip,json,argparse
from materials import (FIELDS,CLASSES,load_blocks,sha,dump)
from stats_origin import analyze,cut,auc

def read(f):return json.loads(f.read_text())

def scales(L,y):
    # Positive scales tune the conversion to log odds, never the classes or logits.
    def nll(log):
        a=L*np.exp(log)
        return float(np.mean(logsumexp(a,axis=1)-a[np.arange(len(y)),y]))
    opt=minimize_scalar(nll,method='bounded',bounds=(-5,5))
    assert opt.success and np.isfinite(opt.fun)
    return float(np.exp(opt.x))

def checked(path,ds):
    ref=read(path.with_suffix('.json'))
    assert ref['hash']==sha(path)
    assert ref.get('input',ref.get('source_sha'))==ds
    with np.load(path,allow_pickle=False) as z:
        return {k:z[k] for k in z.files},ref

def scores(a,which,key,lock):
    model_info=lock['models']
    training=a.stage=='dev'
    config=lock['rules'].setdefault(which,{}) if training else lock['rules'][which]
    data_id=sha(a.root/a.stage/'complete.json')
    f,details=checked(a.fits/a.stage/(which+'.npz'),data_id)
    w,verify=checked(a.pred/a.stage/(which+'.npz'),data_id)
    for k,item in verify['checks'].items():
        if training:model_info[k]=item['weights']
        assert model_info[k]==item['weights']
    meta,obs=load_blocks(a.root,a.stage,('origin','material','drift','render','rep','extent','extent0'))
    assert len(verify['checks'])==12
    n=len(f['cost'])
    assert n==verify['n']==4*len(obs['origin'])
    y=np.arange(n)%4
    idx=np.arange(n)//4
    src=obs['origin'][idx]
    ds=np.array(meta['ordered_labels'])[src]
    renderer=obs['render'][idx]
    native=renderer==0
    outside=obs['extent0'][idx,0]+obs['extent'][idx,y,key,0]
    assert (obs['material'][idx,y]==src).sum()==n//4
    # Decoding starts here. The cost and logit arrays are frozen upstream.
    S=dict(registered=f['matched'])
    top={}
    cost=f['cost']
    def margin(M):return M[:,1]-np.max(M[:,[0,2,3]],axis=1)
    def odds(M):return M[:,1]-logsumexp(M[:,[0,2,3]],axis=1)
    S['physical']=margin(-cost)
    top['physical']=np.argmin(cost,axis=1)
    S['vs_other']=np.min(cost[:,2:],axis=1)-cost[:,1]
    if training:config['scale']=scales(-cost[native],y[native])
    S['calibrated']=odds(-cost*config['scale'])
    S['vs_stable']=cost[:,0]-cost[:,1]
    logits={k:np.mean(v.astype(float),axis=0) for k,v in w.items()}
    for key2 in ('local','context','target'):
        S[key2]=odds(logits[key2]);top[key2]=np.argmax(logits[key2],axis=1)
    for suffix in ('','_swapped'):
        z=(logits['local'+suffix]+logits['context'+suffix])*.5
        S['learned'+suffix]=odds(z)
        top['learned'+suffix]=z.argmax(1)
    for i in range(4):
        S['seed%d'%i]=odds(.5*(w['local'][i].astype(float)+w['context'][i].astype(float)))
    assert np.isfinite(np.stack(list(S.values()))).all()
    if training:
        config['threshold']={k:cut(y[native],z[native]) for k,z in S.items()}
    tau=config['threshold']
    assert set(S)==set(tau)
    # Negative control: permute the 4 labels independently within each matched block.
    scrambled=np.random.default_rng(912407).permuted(y.reshape(-1,4),axis=1).ravel()
    permutation={k:auc(scrambled==1,S[k]) for k in ('registered','learned','physical','target')}
    hh=dict(field=which,observations=n,source=data_id,
            permutation_check=permutation,max_logit_change=max(t['max_abs'] for t in verify['checks'].values()),
            reordered_decision_changes=sum(t['decision_changes'] for t in verify['checks'].values()),
            decisions_checked=12*n,physical=details['hash'],logits=verify['hash'])
    head=['field','source','theta100','eps10','ratio100','target','rep','drift','render','change','outside']
    head+=['s_'+k for k in S]+['t_'+k for k in S]+['p_'+k for k in top]
    out=io.StringIO(newline='')
    wr=csv.writer(out,lineterminator='\n');wr.writerow(head)
    for i,(r,j) in enumerate(zip(idx,y)):
        row=[which,src[i],*ds[i],obs['material'][r,j],obs['rep'][r],obs['drift'][r],renderer[i],j,int(outside[i])]
        row+=[float(S[k][i]) for k in S]+[float(tau[k]) for k in S]+[int(top[k][i]) for k in top]
        wr.writerow(row)
    path=a.out/a.stage/(which+'.csv.gz')
    path.write_bytes(gzip.compress(out.getvalue().encode(),mtime=0))
    hh['table_sha256']=sha(path)
    return hh

def main(a):
    target=a.out/a.stage
    target.mkdir(parents=True,exist_ok=True)
    label=a.out/'locked.json'
    if a.stage=='dev':lock=dict(rules={},models={},classes=CLASSES)
    else:
        lock=read(label)
        assert read(a.root/a.stage/'design.json')['lock_sha256']==sha(label)
    details={k:scores(a,k,i,lock) for i,k in enumerate(FIELDS)}
    assert len(lock['models'])==24
    if a.stage=='dev':
        if label.exists():assert read(label)==json.loads(json.dumps(lock))
        else:dump(label,lock)
    out,primary=analyze(target)
    dump(target/'controls.json',details)
    dump(target/'results.json',out)
    dump(target/'primary.json',primary)
    print(primary)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','fits','pred','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=['dev','test'],required=True)
    main(p.parse_args())
