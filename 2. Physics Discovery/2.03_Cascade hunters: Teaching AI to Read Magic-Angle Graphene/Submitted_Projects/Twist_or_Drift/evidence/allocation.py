"""Exact four-region Shapley attribution and a second combinatorial implementation."""
from pathlib import Path
import math,itertools,sys,json,argparse
import numpy as np
REGIONS=('near_central','near_outer','interior_central','interior_outer')
def allocate(f):
    v=np.zeros(4)
    for order in itertools.permutations(range(4)):
        s=0
        for i in order:
            new=s|(1<<i)
            v[i]+=f[new]-f[s]
            s=new
    v/=24.
    # Check subset size formula and efficiency separately.
    u=np.array([sum((f[s+2**i]-f[s])/(4*math.comb(3,s.bit_count()))
                          for s in range(16) if not (s>>i)&1) for i in range(4)])
    assert abs(v.sum()-f[15])<1.e-12 and max(abs(v-u))<1.e-12 and abs(f[0])<1e-14
    return dict(contributions=v.tolist(),total=float(f[15]),margin=f.tolist(),
                deletion_deltas=[float(f[15]-f[15-2**i]) for i in range(4)])

def calculate(train,test,labels):
    answers=[]
    idx=np.arange(16)
    for fold in range(3):
        data=train[:,fold,:];valid=test[:,fold,:]
        i=data[:,15].argmin()
        same=labels[:,0]==labels[i,0]
        winners=np.where(same[:,None],data,np.inf).argmin(0)
        rivals=np.where(~same[:,None],data,np.inf).argmin(0)
        def explain(x):return allocate(x[rivals,idx]-x[winners,idx])
        tr=explain(data);te=explain(valid)
        assert i==winners[-1] and tr['total']>=0.
        assert not np.any(same[rivals])
        answers.append(dict(best=labels[i].tolist(),competitor=labels[rivals[-1]].tolist(),
                    winner_ids=winners.tolist(),rival_ids=rivals.tolist(),
                    full=train[i,fold,-1].item(),other=test[i,fold,-1].item(),
                    without_angles=labels[data[:,[14,13,11,7]].argmin(0),0].tolist(),
                    train=tr,test=te))
    a=np.mean([v['test']['margin'] for v in answers[1:]],axis=0)
    return dict(full=answers[0],folds=answers[1:],heldout_mean=allocate(a))

def summarize(folder,verify):
    answer={'regions':REGIONS,'panels':{}}
    for cmd in ('main','tight','wide'):
        parts={};meta=[];records=[]
        for i in range(4):
            with np.load(folder/(cmd+str(i)+'.npz'),allow_pickle=False) as t:
                a=json.loads(str(t['meta']))
                assert a['condition']==cmd and a['all_materials_error']<5.e-8
                meta.append(a)
                if i==0:labels=t['labels']
                assert np.array_equal(t['labels'],labels)
                assert t['train'].shape==t['test'].shape==(86,3,16)
                records.append(np.stack([t['train'],t['test']]))
                parts[a['panel']]=calculate(*records[i],labels)
        for k,name in enumerate(('Wong_joint','Oh_joint')):
            avg=np.mean(records[2*k:2*k+2],axis=0)
            parts[name]=calculate(*avg,labels)
        leads=[];held_won=[]
        for r in list(parts.values())[:4]:
            for q in (r['full']['train'],r['heldout_mean']):
                x=q['contributions']
                leads.append(REGIONS[int(np.argmax(x))] if max(x)>0 else None)
            held_won.extend([f['test']['total']>0 for f in r['folds']])
        answer['panels'][cmd]=dict(answers=parts,leaders=leads,consistent=len(set(leads))==1 and leads[0]!=None,
                                    heldout_wins=sum(held_won),heldout_n=len(held_won))
        print(cmd,'heldout wins',sum(held_won),'of',len(held_won),'consistent',answer['panels'][cmd]['consistent'])
    txt=json.dumps(answer,indent=2,sort_keys=True,allow_nan=False)+'\n'
    f=folder/'summary.json'
    if verify:assert json.loads(txt)==json.loads(f.read_text())
    else:f.write_text(txt)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    summarize(a.folder,a.verify)
