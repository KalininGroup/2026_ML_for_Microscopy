"""Operating points, calibration checks and classification for joint perturbations."""
from combinations import BITS,load_data,sha,dump
from stats_origin import cut
from stats_mixed import report,METHODS
import argparse,io,gzip,csv,json
from pathlib import Path
import numpy as np
from scipy.special import logsumexp

def read(f):return json.loads(f.read_text())

def odds(M,which):
    if M.shape[1]==8:
        select=BITS[:,which].astype(bool)
    else:
        assert M.shape[1]==4
        select=np.arange(4)==which+1
    return logsumexp(M[:,select],axis=1)-logsumexp(M[:,~select],axis=1)

def run(a):
    t=a.stage
    folder=a.out/t;folder.mkdir(exist_ok=True,parents=True)
    label=a.out/'locked.json'
    meta,D=load_data(a.root,t,('origin','material','drift','render','rep','extent','extent0'))
    ph=read(a.fits/t/'check.json')
    ck=read(a.nets/(t+'_logits.json'))
    assert ck['input']==ph['input']==sha(a.root/t/'complete.json')
    assert ck['output']==sha(a.nets/(t+'_logits.npz'))
    assert ph['output']==sha(a.fits/t/'loss.npy')
    hashes={k:v['hash'] for k,v in ck['checks'].items()}
    assert len(hashes)==16
    if t=='test':
        assert sha(label)==meta['lock']
        locked=read(label)
        assert hashes==locked['weights']
    else:
        locked=dict(weights=hashes,cuts={})
    physical=np.load(a.fits/t/'loss.npy',allow_pickle=False)
    n=len(physical)
    assert n==8*len(D['origin'])
    y=np.arange(n)%8;idx=np.arange(n)//8
    render=D['render'][idx]
    src=D['origin'][idx]
    params=np.asarray(meta['ordered_labels'])[src]
    assert np.array_equal(np.array(meta['ordered_labels'])[D['material'][idx,y]]!=params,BITS[y].astype(bool))
    family=params[:,1]*100+params[:,2]
    outside=D['extent0'][idx,0]+D['extent'][idx,y,0]
    scores={};flags={};pred={}
    with np.load(a.nets/(t+'_logits.npz'),allow_pickle=False) as nets:
        for kind in ('mixed','single'):
            M=np.concatenate([nets[kind+'_'+arm].astype(float) for arm in ('local','context')]).mean(0)
            assert M.shape==(n,8 if kind=='mixed' else 4) and np.isfinite(M).all()
            values=np.column_stack([odds(M,j) for j in range(3)])
            flags[kind]=(values>0).astype(int);scores[kind]=values[:,0]
            p=np.argmax(M,axis=1)
            pred[kind]=p if kind=='mixed' else np.array([0,1,2,4])[p]
    p=physical.argmin(1)
    pred['physical']=p
    flags['physical']=BITS[p]
    scores['physical']=physical[:,::2].min(1)-physical[:,1::2].min(1)
    if t=='dev':
        use=render==0
        for k,z in scores.items():locked['cuts'][k]=cut(y[use]%2,z[use])
        if label.exists():assert read(label)==locked
        else:dump(label,locked)
    table=io.StringIO(newline='')
    wr=csv.writer(table,lineterminator='\n')
    cols=['source','target','family','rep','drift','render','code','outside']
    for k in METHODS:
        cols.extend(['s_'+k,'c_'+k,'p_'+k]+[k+'_flag'+str(j) for j in range(3)])
    wr.writerow(cols)
    for i,(r,j) in enumerate(zip(idx,y)):
        row=[src[i],D['material'][r,j],family[i],D['rep'][r],D['drift'][r],render[i],j,int(outside[i])]
        for k in METHODS:row.extend([float(scores[k][i]),locked['cuts'][k],pred[k][i],*flags[k][i]])
        wr.writerow(row)
    path=folder/'estimates.csv.gz'
    path.write_bytes(gzip.compress(table.getvalue().encode(),mtime=0))
    results=report(path)
    dump(folder/'results.json',results)
    dump(folder/'check.json',dict(pairs=n,estimates=sha(path),source=ck['input'],weights=hashes,
        decisions=16*n,reordering_changes=sum(r['changed'] for r in ck['checks'].values()),
        max_logit_delta=max(r['max_abs'] for r in ck['checks'].values())))
    print(results['native']['contrast'])
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('root','nets','fits','out'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--stage',choices=['dev','test'],required=True)
    run(p.parse_args())
