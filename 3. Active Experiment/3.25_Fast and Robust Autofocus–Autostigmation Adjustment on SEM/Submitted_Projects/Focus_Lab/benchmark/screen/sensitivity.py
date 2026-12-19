"""Post-hoc sensitivity to the classical step schedule. Uses previously screened images."""
from pathlib import Path
import sys,os,datetime,itertools,hashlib,json,csv
home=Path(__file__).parent.resolve()
sys.path.insert(0,str(home))
import screen as sc
class Wide(sc.Strategies):
 def __init__(self):self.gcache={}
 def classical(self,sim):
    # Same gradient score. Use symmetric 2, 2, 1 probes over three complete cycles.
    trace=[]
    ids={sc.mv(ax,step):1+4*ax+i for ax in (0,1,2) for i,step in enumerate([-2,-1,1,2])}
    def move(d):
        pos=sim.rel_pos
        _,done,_=sim.step(*d)
        if not (done and sim.outcome=='truncated'):
            trace.append((ids[d],ids[d],sc.sub(sim.rel_pos,pos),0))
        return done
    for stride in (2,2,1):
        for j in (0,1,2):
            assert sim.steps_remaining>=5
            center=sim.rel_pos
            best=self.gradient(sim.image);step=None
            for d in (sc.mv(j,-stride),sc.mv(j,stride)):
                if move(d):return trace
                z=self.gradient(sim.image)
                actual=sc.sub(sim.rel_pos,center)
                if any(actual) and z>best:
                    best=z;step=actual
                if any(actual) and move(sc.sub(center,sim.rel_pos)):return trace
                assert sim.rel_pos==center
            if step and move(step):return trace
    sim.stop()
    return trace
def oracle(xyz,clamp):
    x=list(xyz)
    for s in (2,2,1):
        for k in range(3):
            reach=[x[k]-s,x[k]+s]
            if clamp:reach=[min(4,max(-4,v)) for v in reach]
            assert min(reach)>=-6 and max(reach)<=6
            x[k]=min([x[k]]+reach,key=abs)
    return sum(map(abs,x))==0
def run(v):
 sc.Strategies=Wide
 sc.process(v,ds,out,64,['open','clamp'],['gradient'],50,325)
ds=Path(os.environ.get('SEM_DATA',str(home.parent/'sem_fastgym_v1')))
out=home/'sensitivity'
if __name__=='__main__':
 assert all(oracle(s,clamp) for s in itertools.product(range(-4,5),repeat=3) for clamp in (True,False))
 cfg=json.loads((home/'Pilot.json').read_text())
 if len(sys.argv)>1:run(sys.argv[1])
 else:
    out.mkdir()
    sc.save(out/'note.json',dict(time=sc.now(),script=sc.sha(__file__),original=sc.sha(home/'screen.py'),question='Is the classical ranking stable to replacing the infeasible one-step schedule by 2,2,1 on the same starts? Post hoc. Same 50 cap, official outcomes, two environments, equal-volume success against original actor. Crossing in either environment weakens ranking stability. This comparison cannot validate an unseen performance claim.'))
    def job(v):sc.subprocess.run([sys.executable,'-I','-B',__file__,v],check=True)
    with sc.concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:list(pool.map(job,cfg['volumes']))
    sc.save(out/'complete.json',dict(time=sc.now()))
