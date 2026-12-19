"""Balanced interventions on the corners of complete local cubes."""
from materials import (select,SEED,DRIFTS,REGIMES,FIELDS,draw,axes,exposure,GATE_IDS,audit_extent,
                       Path,argparse,np,json,time,sha,dump)
from itertools import product
REPS=dict(train=48,dev=3,test=6)
BITS=(np.arange(8)[:,None]>>np.arange(3)[None,:])&1
STEP=np.array([2,20,10])

def corners(P):
    keys={tuple(p):k for k,p in enumerate(P)}
    d={}
    for i,source in enumerate(P):
        choices=[]
        for signs in product([-1,1],repeat=3):
            block=np.array(source)[None,:]+STEP[None,:]*np.array(signs)[None,:]*BITS
            ids=[keys.get(tuple(p)) for p in block]
            if None not in ids:
                assert len(set(ids))==8 and ids[0]==i
                choices.append(ids)
        if choices:d[i]=np.array(choices)
    return d

def labels(P):
    delta=np.abs(np.array(P)[None,:,:]-np.array(P)[:,None,:])
    return ((delta[:,:,None,:]==(BITS*STEP)[None,None,:,:]).all(-1)).transpose(2,0,1)

def generate(seed,rep,idx,choices,materials,train):
    rng=np.random.default_rng(np.random.SeedSequence([seed,rep,int(idx)]))
    targets=choices[rng.integers(len(choices))]
    v=rng.uniform(-.375,.375);g=rng.uniform(-.015,.015)
    sv,sg=rng.choice([-1.,1.],size=2)
    p0=draw(rng);p1=draw(rng)
    p0.update(V_cnp=v,dV_per_nu=9.5*(1+g))
    noise=rng.integers(1,2**32-1,size=(33,),dtype=np.uint64)
    assert len(set(noise))==33
    z=int(np.random.default_rng(np.random.SeedSequence([seed,rep//8,int(idx),12])).permutation(8)[rep%8])
    for h in ([z//4] if train else [0,1]):
        items=materials[h]
        S=exposure(items[idx],p0,noise[0],True)
        xout=audit_extent(items[idx],p0,axes('wide')[1])
        for r,(dv,dg) in enumerate(REGIMES.values()):
            if train and r!=z%4:continue
            p1.update(V_cnp=v+dv*sv,dV_per_nu=9.5*(1+g+dg*sg))
            seeds=noise[1+8*r:9+8*r]
            T=np.stack([exposure(items[q],p1,t,False)[:,GATE_IDS[1]] for q,t in zip(targets,seeds)])
            audit=np.array([audit_extent(items[q],p1,axes('both33')[1]) for q in targets])
            yield dict(survey=S,target=T,origin=idx,material=targets,rep=rep,drift=r,
                       render=h,extent=audit,extent0=xout,seeds=np.r_[noise[0],seeds])

def run(a):
    t0=time.time();meta,_,_,materials=select(a.stage,a.grid)
    points=meta['ordered_labels']
    C=corners(points)
    E=labels(points)
    if a.stage=='test':
        assert a.lock and a.lock.exists()
        meta.update(lock=sha(a.lock))
    else:assert len(C)==len(points)
    meta.update(valid=list(C),seed=SEED[a.stage]+20,directed_choices=[len(c) for c in C.values()],
                types=BITS.tolist(),reps=REPS[a.stage],fields=['both33'])
    folder=a.out/a.stage
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/'design.json'
    if file.exists():assert json.loads(file.read_text())==json.loads(json.dumps(meta))
    else:dump(file,meta)
    print(a.stage,'complete sources',len(C),'directions',sum(meta['directed_choices']),flush=True)
    dig={}
    for j in range(meta['reps']):
        f=folder/('rep%03d.npz'%j)
        if not f.exists():
            blocks=[b for i,c in C.items() for b in generate(meta['seed'],j,i,c,materials,a.stage=='train')]
            Y={k:np.stack([b[k] for b in blocks]) for k in blocks[0]}
            assert len(Y['origin'])==len(C)*(1 if a.stage=='train' else 8)
            assert np.all(E[np.arange(8)[None,:],Y['origin'][:,None],Y['material']])
            assert Y['target'].shape[1:]==(8,81,33)
            if a.check:
                ix=next(iter(C))
                q=next(generate(meta['seed'],j,ix,C[ix],materials,a.stage=='train'))
                assert all(np.array_equal(Y[k][0],v) for k,v in q.items())
            with f.with_suffix('.partial').open('wb') as stream:np.savez(stream,**Y)
            f.with_suffix('.partial').replace(f)
        dig[f.name]=sha(f)
        print(f,round(time.time()-t0,2),flush=True)
        if a.check:return
    dump(folder/'complete.json',dig)

def load_data(root,stage,keys):
    folder=root/stage
    meta=json.loads((folder/'design.json').read_text())
    digests=json.loads((folder/'complete.json').read_text())
    assert len(digests)==REPS[stage]
    arrays={}
    for j,(path,s) in enumerate(sorted(digests.items())):
        assert sha(folder/path)==s
        with np.load(folder/path,allow_pickle=False) as z:
            for k in keys:
                v=z[k];m=len(v)
                if j==0:arrays[k]=np.empty((len(digests)*m,)+v.shape[1:],dtype=v.dtype)
                arrays[k][j*m:(j+1)*m]=v
    return meta,arrays

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=list(SEED),required=True)
    p.add_argument('--grid',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--lock',type=Path)
    run(p.parse_args())
