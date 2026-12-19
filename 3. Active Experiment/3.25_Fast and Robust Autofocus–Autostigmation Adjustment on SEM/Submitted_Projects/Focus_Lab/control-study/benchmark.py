"""Paired image autofocus in SEM-FASTGym, all policies using the public simulator interface."""
from pathlib import Path
import sys,json,os,csv,time,hashlib
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).parent.resolve()))
import numpy as np
from optics import base,source,ds,image_features,hashed
from learn import fit,partitions,pair
from controls import parameters,counts,ong,maps
from sem_fastgym import evaluate_controller
from sem_fastgym.simulator import SEMSimulator
from sem_fastgym.benchmark import _sample_starts

def step(sim,delta,record):
    prev=np.array(sim.rel_pos)
    vector=tuple(int(s) for s in delta)
    sim.step(*vector)
    observed=tuple(int(v) for v in np.asarray(sim.rel_pos)-prev)
    record.append([vector,observed])
    return not sim.done

def axis(i,k):
    return tuple(k if i==j else 0 for j in range(3))

def run(sim,model,method,cache):
    path=[]
    def look():
        im=sim.image
        key=hashed(im)
        if key not in cache:cache[key]=image_features(im)
        return cache[key]
    def move(v):return step(sim,v,path)
    def score():
        xx,yy=look()[:2]
        return np.exp(xx)+np.exp(yy)
    if method!='gradient':
        trees,affine,signs=model
        for cycle in range(2 if method=='hybrid' else (16 if method=='ong' else 5)):
            if sim.steps_remaining<3:break
            # At the two-pixel margin these probes may leave the recorded grid.
            anchor=np.array(sim.rel_pos)
            if not move((-1,0,0)):return path
            left=sim.image
            if not move(anchor+np.array((1,0,0))-sim.rel_pos):return path
            right=sim.image
            if method=='map':
                key=('map',hashed(left),hashed(right))
                if key not in cache:cache[key]=maps(left,right)
                feat=cache[key]
                action=-np.rint(feat@affine).astype(int).clip(-3,3) if feat is not None else np.zeros(3,int)
            elif method=='ong':
                def sector(image):
                    key=('ong',hashed(image))
                    if key not in cache:cache[key]=counts(image)
                    return cache[key]
                action=np.array(ong(sector(left),sector(right),signs))
            else:
                pred=trees(pair(image_features(left),image_features(right)))
                action=-np.rint(pred).astype(int).clip(-3,3)
            # Restore from the last probe, every diagonal or return consumes one image.
            if not move(anchor+action-sim.rel_pos):return path
            if not np.any(action):break
    if method in ('hybrid','gradient'):
        while not sim.done:
            improved=False
            for j in range(3):
                if sim.steps_remaining<4:
                    sim.stop();return path
                origin=np.array(sim.rel_pos)
                best=score();best_step=0
                for inc in (-1,1):
                    if not move(origin+axis(j,inc)-sim.rel_pos):return path
                    value=score()
                    if value>best:
                        best=value;best_step=inc
                if best_step!=1 and not move(origin+axis(j,best_step)-sim.rel_pos):return path
                improved=improved or bool(best_step)
            if not improved:break
    sim.stop()
    return path

def worker(job):
    key,folder=job
    dest=Path(folder)
    allowed,test=partitions()[key]
    model=(fit(allowed),*parameters(allowed))
    methods=['learned','hybrid','map','ong']+([] if key.startswith('day') else ['gradient'])
    logs=[]
    for v in test:
        seed=32515+int(v[-2:])
        cache={}
        for condition,margin in [('clamp',None),('open',2)]:
          for m in methods:
            trace=[]
            def ctl(sim):
                path=run(sim,model,m,cache)
                assert sim.done and len(path)+1==sim.result.steps
                trace.append(path)
            s=evaluate_controller(ctl,ds,volumes=[v],seed=seed,open_world_margin=margin,max_steps=50,max_starts_per_volume=32)
            for x,t in zip(s['episodes'],trace,strict=True):
                logs.append(dict(split=key,condition=condition,method=m,**x,path=t))
    with (dest/(key+'.jsonl')).open('x') as out:
        for x in logs:out.write(json.dumps(x,separators=(',',':'))+'\n')
    print(key,len(logs),'episodes',flush=True)

if __name__=='__main__':
    from frozen import validate
    validate()
    dest=Path(sys.argv[1]).resolve()
    dest.mkdir(exist_ok=False,parents=True)
    split=partitions()
    with (dest/'splits.json').open('x') as f:json.dump(split,f,indent=2)
    with ProcessPoolExecutor(max_workers=5) as pool:list(pool.map(worker,[(k,dest)for k in split]))
