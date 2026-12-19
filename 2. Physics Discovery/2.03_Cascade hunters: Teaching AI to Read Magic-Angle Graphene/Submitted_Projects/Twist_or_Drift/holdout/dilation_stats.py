"""One-vote-per-device model selection with held-out blocks and scales."""
from pathlib import Path
import numpy as np
import argparse,json,hashlib
def compute(train,test,labels,names,common,lockin):
    sets={'Wong':[0,1],'Oh':[2,3],'Choi':[lockin]}
    result={}
    for d,scans in sets.items():
        curves={}
        for i,name in enumerate(names):
            tr=train[i][scans]
            te=test[i][scans]
            which=tr.mean(0).argmin(0)[None,:].repeat(len(scans),axis=0) if common else tr.argmin(1)
            assert which.shape==(len(scans),3)
            row=np.arange(len(scans))[:,None];f=np.arange(3)[None,:]
            trainloss=tr[row,which,f].mean(0);testloss=te[row,which,f].mean(0)
            curves[name]=dict(train=trainloss.tolist(),test=testloss.tolist(),
                       points=labels[which].tolist(),loss=float(testloss[1:].mean()))
        result[d]=dict(curves=curves)
    scales=[k for k in names if k!='split']
    assert scales==['base']+[str(s) for s in range(95,44,-5)]
    for d,x in result.items():
        curves=x['curves'];base=curves['base']
        reserved=[v for u,v in result.items() if u!=d]
        cost={s:float(np.mean([v['curves'][s]['loss'] for v in reserved])) for s in scales}
        best=min(scales,key=lambda s:cost[s])
        chosen=[min(scales,key=lambda s:curves[s]['train'][h]) for h in range(3)]
        assert len(reserved)==2
        x['other_device_loss']=cost
        x['arms']={}
        for name,choice in [('other',[best]*3),('train',chosen)]+[(s,[s]*3) for s in names]:
            vals=np.array([curves[s]['test'][j] for j,s in enumerate(choice)])
            delta=base['test'][1:]-vals[1:]
            x['arms'][name]=dict(scales=choice,loss=float(vals[1:].mean()),gain=float(delta.mean()),
                         gains=delta.tolist(),full=[p[0] for p in curves[choice[0]]['points']])
    return result

def analyze(dst,verify):
    file=dst/'design.json'
    names=json.loads(file.read_text())['sequence']
    train=[];test=[]
    for i,k in enumerate(names):
        with np.load(dst/(k+'.npz'),allow_pickle=False) as t:
            assert str(t['design'])==hashlib.sha256(file.read_bytes()).hexdigest()
            if i==0:labels=t['labels'];materials=t['names']
            assert np.array_equal(t['labels'],labels) and np.array_equal(t['names'],materials)
            train.append(t['train']);test.append(t['test'])
    train=np.array(train);test=np.array(test)
    assert train.shape==test.shape==(13,6,86,3)
    result={k:compute(train,test,labels,names,common,lockin)
           for k,common,lockin in [('shared',True,4),('rms',True,5),('separate',False,4)]}
    passed=True
    for k,u in list(result.items()):
        for d,r in u.items():
            a=r['arms']['other']
            print(k,d,a['scales'][0],round(a['gain'],6),flush=True)
            passed=passed and (a['gain']>=.01 if k=='shared' else a['gain']>0)
    result['success']=bool(passed)
    file=dst/'summary.json'
    if verify:assert json.loads(file.read_text())==result
    else:file.write_text(json.dumps(result,indent=2,sort_keys=True,allow_nan=False)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('folder',type=Path)
    p.add_argument('--verify',action='store_true')
    a=p.parse_args()
    analyze(a.folder,a.verify)
