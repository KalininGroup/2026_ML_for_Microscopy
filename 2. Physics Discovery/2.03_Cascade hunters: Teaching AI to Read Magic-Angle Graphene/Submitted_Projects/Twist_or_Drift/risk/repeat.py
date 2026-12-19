"""One survey and its two counterfactual retest strategies, scoring untouched networks."""
from measure import (inputs,inference,models,setup,sha,dump,combinations,BITS,
                     argparse,Path,json,np,hashlib)
from combinations import draw,REGIMES,axes,exposure,GATE_IDS,audit_extent
SEED=912482
STRATEGIES=('initial','fresh','noise')
def instrument(rng):
    v=rng.uniform(-.375,.375);g=rng.uniform(-.015,.015)
    sv,sg=rng.choice([-1.,1.],size=2)
    a=draw(rng);b=draw(rng)
    a.update(V_cnp=v,dV_per_nu=9.5*(1+g))
    return a,[dict(b,V_cnp=v+dv*sv,dV_per_nu=9.5*(1+g+dg*sg)) for dv,dg in REGIMES.values()]
def generate(rep,i,corners,material):
    rng=np.random.default_rng(np.random.SeedSequence([SEED,rep,i]))
    targets=corners[rng.integers(len(corners))]
    first=instrument(rng)
    fresh=instrument(rng)
    noise=rng.integers(1,2**32-1,size=(3,33),dtype=np.uint64)
    assert len(np.unique(noise))==noise.size
    for m,(a,views) in enumerate((first,fresh,first)):
        S=exposure(material[i],a,noise[m,0],True)
        outside0=audit_extent(material[i],a,axes('wide')[1])[0]
        if m==0:initial=S
        else:assert not np.array_equal(S,initial)
        for g,b in enumerate(views):
            Y=np.stack([exposure(material[j],b,noise[m,1+8*g+k],False)[:,GATE_IDS[1]]
                        for k,j in enumerate(targets)])
            extent=[outside0+audit_extent(material[j],b,axes('both33')[1])[0] for j in targets]
            yield S,Y,targets,extent

def run(a):
    dev=setup(a.device)
    lock=json.loads(a.lock.read_text())
    assert lock['plan']==sha(Path(__file__).with_name('REPEAT.md'))
    nets=models(dev,a.models,lock)
    directory=a.out
    directory.mkdir(exist_ok=True,parents=True)
    spec,pairs,mat=inputs(a.grid)
    P=np.array(spec['ordered_labels'])
    assert sorted(pairs)==list(range(96))
    meta=dict(labels=P.tolist(),drift=list(REGIMES),seed=SEED,lock=sha(a.lock),order=STRATEGIES)
    dump(directory/'design.json',meta)
    for rep in range(8):
        dest=directory/('trial%d.npz'%rep)
        check=dest.with_suffix('.json')
        if check.exists():
            assert dest.exists() and sha(dest)==json.loads(check.read_text())['sha256']
            continue
        rows=[r for i in range(len(P)) for r in generate(rep,i,pairs[i],mat[0])]
        X,Y,targets,excess=(np.stack(z) for z in zip(*rows))
        del rows
        targets=targets.reshape(96,3,4,8)
        assert np.all(targets==targets[:,:1,:1,:])
        assert np.array_equal(np.abs(P[targets[:,0,0]]-P[:,None,:]),np.broadcast_to(BITS*combinations.STEP,(96,8,3)))
        excess=excess.reshape(96,3,4,8)
        assert np.array_equal(excess[:,0],excess[:,2])
        scores=[];errors=[]
        for i in range(0,len(X),384):
            z,err=inference(X[i:i+384],Y[i:i+384],nets,dev,rep*3+i//384)
            scores.append(z);errors.append(err)
        out=np.concatenate(scores).reshape(96,3,4,8)
        with dest.with_suffix('.partial').open('wb') as h:
            np.savez_compressed(h,scores=out,targets=targets[:,0,0],outside=excess)
        dest.with_suffix('.partial').replace(dest)
        dump(check,dict(sha256=sha(dest),n=out.size,permutation=max(errors),
                        maps=[hashlib.sha256(np.ascontiguousarray(x).tobytes()).hexdigest() for x in (X,Y)]))
        print(rep,out.size,max(errors),flush=True)
        del X,Y
        if a.first:return

if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('models','lock','out','grid'):p.add_argument('--'+k,type=Path,required=True)
    p.add_argument('--device',default='2')
    p.add_argument('--first',action='store_true')
    run(p.parse_args())
