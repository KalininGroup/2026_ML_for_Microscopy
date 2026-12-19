"""Matched 23,040-pair training sets on familiar coordinates, with and without LMF."""
from pathlib import Path
import numpy as np
import sys,os,time,argparse,json,hashlib
ROOT=Path(__file__).resolve().parents[1]
for part in ('src','study','extension','specificity','interaction'):sys.path.insert(0,str(ROOT/part))
from contrast import plan,load_set
from combinations import corners,generate
from materials import Library,interpolate,UNIFORM,TheoryCascade,sha,dump

def training(a):
    pts=[(t,e,r)for t,e,r,f in plan() if f=='HF']
    label=np.array([(t,e*10,r*10)for t,e,r in pts])
    lib=Library(names=[])
    ix=[];arms=('LMF','HF2')
    q={mode:{} for mode in arms}
    for i,pt in enumerate(pts):
        meta,items=load_set(lib,a.thermal,a.fields,pt)
        if not all(v['eligible'] for v in meta.values()):continue
        ix.append(i)
        for tag in arms:q[tag][i]=lib.cascade(lib.names.index(items[tag]['name']))
    ix=np.array(ix);C=corners(label[ix]);choices={int(ix[i]):ix[c] for i,c in C.items()}
    assert len(choices)==67 and len(ix)==85
    data={}
    for arm in arms:
        native=q[arm]
        common={i:TheoryCascade(m.w,UNIFORM,*interpolate(m,UNIFORM),m.meta) for i,m in native.items()}
        data[arm]=(native,common)
    return choices,data,label

def schedule(C,seed=912620):
    rng=np.random.default_rng(seed)
    N=2880
    sources=np.concatenate([rng.permutation(list(C)) for _ in range((N+len(C)-1)//len(C))])[:N]
    assert np.ptp(np.unique(sources,return_counts=True)[1])<=1
    # Allocate all 2 x 4 x 2 design cells equally. Avoid a link to the source ordering.
    cells=np.concatenate([rng.permutation(16) for _ in range(N//16)])
    seq=[]
    for i,(idx,c) in enumerate(zip(sources,cells)):
        order=np.random.default_rng(np.random.SeedSequence([seed,i,int(idx),12])).permutation(8)
        rep=8*i+int(np.flatnonzero(order==c%8)[0])
        seq.append((int(idx),rep,int(c//8),int(c%8)))
    return seq

def run(a):
    t0=time.monotonic()
    C,data,labels=training(a)
    seq=schedule(C)
    info=dict(seed=912620,labels=labels.tolist(),source=list(C),order=seq,
              directions=[len(q)for q in C.values()],paired=2880,plan=sha(Path(__file__).with_name('RESCUE.md')))
    out=[a.out/v/'train'for v in ('mixed','only')]
    for d in out:
        d.mkdir(exist_ok=True,parents=True)
        if (d/'design.json').exists():assert json.loads((d/'design.json').read_text())==info
        else:dump(d/'design.json',info)
    for k in range(48):
        files=[d/('rep%03d.npz'%k)for d in out]
        if all(f.is_file() for f in files):continue
        rows=[[],[]]
        for i,rep,mode,z in seq[60*k:60*(k+1)]:
            def sample(model):
                r=next(generate(912620,rep,i,C[i],data[model],True))
                assert r['render']*4+r['drift']==z
                return r
            y=sample('HF2');x=sample('LMF') if mode==0 else y
            for key in ('material','seeds','drift','render','origin'):assert np.array_equal(x[key],y[key])
            rows[0].append(x);rows[1].append(y)
        for file,lst in zip(files,rows):
            batch={key:np.stack([b[key] for b in lst]) for key in ('survey','target')}
            assert all(np.isfinite(v).all() for v in batch.values())
            tmp=file.with_suffix('.partial.npz')
            np.savez(tmp,**batch)
            tmp.replace(file)
        print(k+1,'of 48',round(time.monotonic()-t0,1),flush=True)
    for d in out:
        files=sorted(d.glob('rep*.npz'));assert len(files)==48
        dump(d/'complete.json',{f.name:sha(f)for f in files})

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('fields','thermal','out'):p.add_argument('--'+k,type=Path,required=True)
    run(p.parse_args())
