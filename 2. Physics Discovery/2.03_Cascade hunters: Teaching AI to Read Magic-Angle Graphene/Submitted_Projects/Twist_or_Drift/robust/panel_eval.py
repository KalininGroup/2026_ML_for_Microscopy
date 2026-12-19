"""Apply the 32 fixed CNNs. The inference stage has no measured target angles."""
from panel_stage import (np,Path,argparse,freeze,geometry,cols,source,json,ACTUAL,digest,Library,
                         time,save,datetime,SEEDS)
from analyze_real import add_grid,eligibility
from bias_control import synth,catalogue
from chreal.panels import PANELS,load_panel
from chreal.realfit import select
from itertools import product
from predict import neural
from types import SimpleNamespace
import torch

def cube(a):
    points=list(product((101,103,105,107),range(45,96,10),(75,85)))
    common=[]
    for arm,path in (('LMF',a.cube),('HF2',a.hf2)):
        assert len(json.loads((path/'verification.json').read_text()))==48
        lab=Library(names=[])
        keys={}
        for f in sorted(path.glob('*/finished.json')):
            d=json.loads(f.read_text())
            ix=points.index(tuple(round(d[k]*m)for k,m in zip(('theta','eps','w0w1'),(100,10,100))))
            assert ix not in keys
            if arm=='HF2':assert json.loads((f.parent/'projection.json').read_text())['field']==arm
            err=add_grid(lab,f.parent,'gpu')
            good=err or eligibility(lab.items[-1])
            keys[ix]=None if not good['eligible'] else lab.cascade(len(lab)-1)
        assert len(keys)==48
        common.append(keys)
    for i,point in enumerate(points):
        if all(d[i] is not None for d in common):
            for r in range(4):
                for d,name in zip(common,('LMF','HF2')):
                    yield i,r,name,d[i],(np.asarray(point)/[100,10,100]).tolist()

def plan(a):
    recipes=[]
    for i,r,name,c,q in cube(a):
        recipes.append((['cube',i,r,name,q],c,[912642,i,r]))
    for stage,seed in (('calibrate',912605),('check',912606)):
        cfg=SimpleNamespace(**vars(a));cfg.out=a.bias;cfg.stage=stage
        for i,k,c,pt in catalogue(cfg):
            recipes.append(([stage,i,0,k,pt],c,[seed,i]))
    return recipes

def run(a):
    freeze(a)
    begin=time.monotonic()
    queue=plan(a)
    labels=Library().labels()
    evidence=dict(protocol=digest(Path(__file__).with_name('PANELS.md').read_bytes()),
        weights=digest((a.record/'locked.json').read_bytes()),parameters=labels.tolist(),
        examples=[r for r,_,_ in queue],methods=ACTUAL,seeds=SEEDS,geometry=[],measured=[],
        bias=digest((a.bias/'locked.json').read_bytes()))
    a.record.mkdir(exist_ok=True,parents=True)
    for j in range(4):
        p,b,g,nu,S=geometry(j)
        idx=cols(j,len(g))
        real=load_panel(*PANELS[j])
        b0,g0,x0,_=select(real)
        np.testing.assert_array_equal(b0,b)
        np.testing.assert_array_equal(g0,g)
        evidence['geometry'].append([len(b),len(g),idx.tolist()])
        evidence['measured'].append('/'.join(PANELS[j]))
        x=np.empty((len(queue)+1,len(b),len(idx)),np.float32)
        for t,(r,c,seed) in enumerate(queue):
            v=synth(p,j,g,b,c,[seed[0],j,*seed[1:]])
            x[t]=v[:,idx]
        x[-1]=x0[:,idx]
        assert np.isfinite(x).all()
        scores=[]
        for name in ACTUAL:
            fn,_=neural(SimpleNamespace(method=name,fov=j,models=source(a,j),device=a.device))
            outputs=fn(x)
            assert outputs.shape==(4,len(queue)+1,86)
            assert np.isfinite(outputs).all()
            scores.append(outputs)
            del fn
            torch.cuda.empty_cache()
        out=a.record/f'logits{j}.npz'
        block=np.stack(scores)
        if out.exists():
            with np.load(out,allow_pickle=False) as data:np.testing.assert_allclose(data['scores'],block,atol=2e-5,rtol=2e-5)
        else:
            with out.with_suffix('.partial').open('wb')as f:np.savez_compressed(f,scores=block)
            out.with_suffix('.partial').replace(out)
        print(j,len(x),round(time.monotonic()-begin,2),flush=True)
    dest=a.record/'design.json'
    if dest.exists():assert evidence==json.loads(dest.read_text())
    else:save(dest,evidence)
    hashes={p.name:digest(p.read_bytes())for p in [dest]+[a.record/f'logits{j}.npz'for j in range(4)]}
    receipt=a.record/'forecasts.json'
    if receipt.exists():assert hashes==json.loads(receipt.read_text())['files']
    else:save(receipt,dict(files=hashes,utc=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print(digest(receipt.read_bytes()),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('old','out','record','cube','hf2','bias','ipt','fields','thermal','reference'):
        p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='2')
    run(p.parse_args())
