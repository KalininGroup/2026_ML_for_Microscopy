"""Fresh matched measurements for four physical counterfactuals.

Input generation is kept separate from score extraction. A block always
contains a single survey, the four possible targets and both gate spans.
"""
from pathlib import Path
import numpy as np
import sys, time, argparse, itertools, json, hashlib, os
ROOT=Path(__file__).resolve().parents[1]
for d in ('src','study','extension','robust'):
    sys.path.insert(0,str(ROOT/d))
from pairs import draw,axes,REGIMES,Grid,make_pseudo
from continuous import audit_extent,interpolate,render_rows
from cascade_hunters._pseudoexp import TheoryCascade
from analyze_real import Library,add_grid,eligibility,dump

SEED=dict(train=912401,dev=912402,test=912403)
COUNTS=dict(train=96,dev=3,test=6)
DRIFTS=list(REGIMES)
FIELDS=('bias33','both33')
SUPPORTS=('native','uniform')
CLASSES=('stable','theta','epsilon','ratio')
UNIFORM=np.arange(-18,19)/5.
BIAS=np.linspace(-75.,75.,301)
GATES=np.unique(np.r_[axes('bias33')[1],axes('both33')[1]])
ENERGY_IDS=np.searchsorted(BIAS,axes('bias33')[0])
GATE_IDS=np.stack([np.searchsorted(GATES,axes(k)[1]) for k in FIELDS])
assert np.array_equal(BIAS[ENERGY_IDS],axes('both33')[0])
for k,ix in zip(FIELDS,GATE_IDS):
    assert np.array_equal(GATES[ix],axes(k)[1])
    assert np.array_equal(axes('wide')[0][::2],axes(k)[0])
assert len(GATES)==57

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def coordinates(stage):
    theta=range(100,109,2) if stage=='train' else range(101,108,2)
    eps=range(45,96,10) if stage=='test' else range(40,101,20)
    ratio=(75,85) if stage=='test' else (70,80,90)
    return list(itertools.product(theta,eps,ratio))

def adjacency(P,delta=(2,20,10)):
    # P uses units 0.01 degree, 0.1 dielectric constant and 0.01 ratio
    change=np.abs(np.asarray(P)[:,None]-np.asarray(P)[None,:])
    edges=[np.eye(len(P),dtype=bool)]
    for v in np.diag(delta):
        edges.append((change==v).all(axis=2))
    E=np.stack(edges,axis=1)
    assert np.all(E.sum(axis=-1)<=2) and (E.sum(axis=1)<=1).all()
    return E

def select(stage,grid=None):
    need=coordinates(stage)
    A=Library(wcrop=110,names=None if stage=='train' else [])
    refused=[]
    key=lambda d: tuple(int(round(d[k]*m)) for k,m in zip(('theta','eps','w0w1'),(100,10,100)))
    if stage!='train':
        for f in sorted(grid.glob('*/finished.json')):
            d=json.loads(f.read_text())
            if key(d) in need:
                err=add_grid(A,f.parent,'gpu')
                if err:refused.append(err)
    info={}
    for i,it in enumerate(A.items):
        index=key(it)
        if index not in need:continue
        row=eligibility(it)
        if stage=='train':assert row['eligible']
        assert index not in info
        info[index]=(i,row)
    assert set(need)==set(info)|{key(k) for k in refused}
    labels=[k for k in need if k in info and info[k][1]['eligible']]
    mat=[A.cascade(info[k][0]) for k in labels]
    uni=[TheoryCascade(q.w,UNIFORM,*interpolate(q,UNIFORM),q.meta) for q in mat]
    E=adjacency(labels)
    valid=np.nonzero(E.any(-1).all(1))[0]
    meta=dict(stage=stage,seed=SEED[stage],reps=COUNTS[stage],ordered_labels=labels,
              fields=FIELDS,drifts=DRIFTS,types=CLASSES,support=SUPPORTS,
              valid=valid.tolist(),missing=refused,
              screen=[dict(label=k,**info[k][1]) for k in need if k in info],
              directed_choices=E[valid].sum((0,2)).tolist(),uniform_support=UNIFORM.tolist())
    return meta,valid,E,(mat,uni)

def exposure(m,p,rng_seed,survey):
    branch=axes('wide')[1] if survey else GATES
    th,pp=render_rows(m,p,branch)
    z=make_pseudo(th,pp,grid=Grid(BIAS,branch),rng=np.random.default_rng(rng_seed),
                  clip_gate=False,noise=True,max_nu_gap=.151)['didv']
    assert z.shape==(301,len(branch)) and np.isfinite(z).all()
    return (z[70:231] if survey else z[ENERGY_IDS]).astype(np.float32)

def generate(seed,rep,idx,E,materials,train):
    rng=np.random.default_rng(np.random.SeedSequence([seed,rep,int(idx)]))
    choices=np.array([rng.choice(np.flatnonzero(row)) for row in E[idx]])
    assert choices[0]==idx and len(set(choices))==4
    v=rng.uniform(-.375,.375);g=rng.uniform(-.015,.015)
    sv,sg=rng.choice([-1.,1.],size=2)
    p0=draw(rng);p1=draw(rng)
    p0.update(V_cnp=v,dV_per_nu=9.5*(1+g))
    noise=rng.integers(1,2**32-1,size=(17,),dtype=np.uint64)
    assert len(set(noise))==17
    # Training uses balanced assignments, varied by both repeat and source.
    # Within each eight repeats all four drifts occur on both renderers.
    seq=np.random.default_rng(np.random.SeedSequence([seed,rep//8,int(idx),12])).permutation(8)
    z=int(seq[rep%8])
    for h in ([z//4] if train else [0,1]):
        items=materials[h]
        S=exposure(items[idx],p0,noise[0],True)
        xout=audit_extent(items[idx],p0,axes('wide')[1])
        for r,(dv,dg) in enumerate(REGIMES.values()):
            if train and r!=z%4:continue
            p1.update(V_cnp=v+dv*sv,dV_per_nu=9.5*(1+g+dg*sg))
            seeds=noise[1+4*r:5+4*r]
            targets=np.stack([exposure(items[q],p1,t,False) for q,t in zip(choices,seeds)])
            audit=np.array([[audit_extent(items[q],p1,axes(field)[1]) for field in FIELDS] for q in choices])
            yield dict(survey=S,target=targets,origin=idx,material=choices,rep=rep,drift=r,
                       render=h,extent=audit,extent0=xout,seeds=np.r_[noise[0],seeds])

def run(a):
    t0=time.time()
    meta,which,E,materials=select(a.stage,a.grid)
    if a.stage=='test':
        assert a.lock and a.lock.exists(),'Supply fitted model lock for the new cube'
        meta['lock_sha256']=sha(a.lock)
    print(a.stage,'labels',len(meta['ordered_labels']),'sources',len(which),'edges',meta['directed_choices'])
    folder=a.out/a.stage
    folder.mkdir(exist_ok=True,parents=True)
    tag=folder/'design.json'
    if tag.exists():assert json.loads(tag.read_text())==json.loads(json.dumps(meta))
    else:dump(tag,meta)
    digests={}
    for j in range(meta['reps']):
        f=folder/('rep%03d.npz'%j)
        if not f.exists():
            blocks=[s for i in which for s in generate(meta['seed'],j,i,E,materials,a.stage=='train')]
            if a.check:
                r=next(generate(meta['seed'],j,which[0],E,materials,a.stage=='train'))
                assert all(np.array_equal(z,blocks[0][k]) for k,z in r.items())
            Y={k:np.stack([b[k] for b in blocks]) for k in blocks[0]}
            assert len(Y['origin'])==len(which)*(1 if a.stage=='train' else 8)
            assert np.all(E[Y['origin'][:,None],np.arange(4)[None,:],Y['material']])
            assert np.array_equal(Y['target'][:,:,:,GATE_IDS[0,::4]],Y['target'][:,:,:,GATE_IDS[1,:9]])
            with f.with_suffix('.partial').open('wb') as stream:np.savez(stream,**Y)
            f.with_suffix('.partial').replace(f)
        digests[f.name]=sha(f)
        print(f,round(time.time()-t0,2),flush=True)
        if a.check:return
    dump(folder/'complete.json',digests)

def load_blocks(root,stage,keys):
    folder=root/stage
    meta=json.loads((folder/'design.json').read_text())
    digests=json.loads((folder/'complete.json').read_text())
    assert len(digests)==COUNTS[stage]
    arrays={k:[] for k in keys}
    for path,s in sorted(digests.items()):
        assert sha(folder/path)==s
        with np.load(folder/path,allow_pickle=False) as z:
            for k in keys:arrays[k].append(z[k])
    return meta,{k:np.concatenate(v) for k,v in arrays.items()}

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--stage',choices=list(SEED),required=True)
    p.add_argument('--grid',type=Path)
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--check',action='store_true')
    p.add_argument('--lock',type=Path)
    run(p.parse_args())
