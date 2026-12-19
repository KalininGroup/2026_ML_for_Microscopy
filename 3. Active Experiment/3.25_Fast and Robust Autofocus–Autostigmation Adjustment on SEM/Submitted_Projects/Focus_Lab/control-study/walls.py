"""Paired clamp stress test. Only the environment sees the absolute position and chosen face."""
from pathlib import Path
import sys,os,hashlib,json,gzip
from concurrent.futures import ProcessPoolExecutor
base=Path(__file__).parent.resolve()
repo=Path(os.environ.get('TRAVEL_ROOT',base.parent)).resolve()
screen=repo/'benchmark/screen'
sys.path[:0]=[str(base),str(screen)]
from screen import Strategies,af,sub,mv
from sem_fastgym import SEMSimulator
import numpy as np
ds=Path(os.environ.get('SEM_DATA','sem_fastgym_v1')).resolve()
vols=[17,18,19,24,26,31,35,37]
class Wall:
    def __init__(self,sim,start,axis,side,d):
        self.sim=sim;self.start=start;self.axis=axis;self.side=side;self.d=d
    def step(self,*request):
        vec=list(request)
        j=self.axis
        target=self.start[j]+self.sim.rel_pos[j]+vec[j]
        if self.side*target>self.d:
            vec[j]-=target-self.side*self.d
        return self.sim.step(*vec)
    def __getattr__(self,key):
        if key not in ('image','rel_pos','done','stop','outcome'):raise AttributeError(key)
        return getattr(self.sim,key)

def placebo(r,sim,seed):
    rng=np.random.default_rng(seed)
    builder=af.ObservationBuilder(r.actor.meta)
    prev=delta=forced=None
    trace=[]
    while not sim.done:
        obs=builder.build(r.feature(sim.image),last_action=prev,step_delta=delta)
        pred=r.actor.act(obs)
        act=pred if forced is None else forced
        did=int(forced is not None)
        forced=None
        if act==r.actor.stop_action:
            sim.stop();break
        before=sim.rel_pos
        _,done,_=sim.step(*r.moves[act])
        if done and sim.outcome=='truncated':break
        delta=sub(sim.rel_pos,before)
        trace.append((pred,act,delta,did))
        if not any(delta) and not done:
            other=[i for i,v in enumerate(r.moves[act]) if v==0]
            forced=r.index[mv(int(rng.choice(other)),int(rng.choice([-1,1])))]
        prev=act
    return trace

def worker(job):
    n,out=job
    v='vol_%02d'%n
    runner=Strategies()
    sim=SEMSimulator(ds,volume_ids=[v],max_steps=50,open_world_margin=None,seed=325)
    orig=screen/'pilot-run'/v
    # Compare every original unmodified request, executed move and terminal event before using a new wall.
    for m in ['actor','reverse','retry']:
        archive=[json.loads(line) for line in (orig/('clamp-'+m+'.jsonl')).read_text().splitlines()]
        assert len(archive)==64
        starts=[tuple(r['start_offset']) for r in archive]
        for r,start in zip(archive,starts):
            sim.reset(volume_id=v,start=start)
            trace=runner.policy(Wall(sim,start,0,1,4),m)
            assert json.loads(json.dumps(trace))==r['path'] and r['outcome']==sim.outcome and r['steps']==sim.steps,(v,m,start)
    with gzip.open(out/(v+'.jsonl.gz'),'xt',encoding='utf8') as f:
        for j in range(3):
            for side in (-1,1):
                for i,start in enumerate(starts):
                    if start[j]*side>0:continue
                    for distance in (0,1,2,4):
                        for m in ('actor','reverse','placebo'):
                            sim.reset(volume_id=v,start=start)
                            wall=Wall(sim,start,j,side,distance)
                            trace=placebo(runner,wall,325000+1000*j+100*(1+side)+i) if m=='placebo' else runner.policy(wall,m)
                            assert sim.done and sim.steps==len(trace)+1
                            x=dict(axis=j,side=side,distance=distance,method=m,**sim.result.to_dict(),path=trace)
                            f.write(json.dumps(x,separators=(',',':'))+'\n')
    print(v,'verified and scored',flush=True)
if __name__=='__main__':
    assert __debug__
    receipt=json.loads((base/'Wall-lock.json').read_bytes())
    for name,value in receipt['scripts'].items():
        target=base/'walls.py' if name=='walls.py' else repo/name
        assert hashlib.sha256(target.read_bytes()).hexdigest()==value
    out=Path(sys.argv[1]).resolve();out.mkdir(exist_ok=False,parents=True)
    with ProcessPoolExecutor(max_workers=4) as pool:list(pool.map(worker,[(v,out) for v in vols]))
