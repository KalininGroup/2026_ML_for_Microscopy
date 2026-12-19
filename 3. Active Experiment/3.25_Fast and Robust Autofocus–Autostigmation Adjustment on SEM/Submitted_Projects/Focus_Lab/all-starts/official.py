"""Independent replay on the native simulator, from actual image arrays. Cache by exact pixel bytes."""
from pathlib import Path
import numpy as np,sys,json,os,csv,gzip,hashlib
from concurrent.futures import ProcessPoolExecutor
w=Path(__file__).parent
repo=Path(os.environ['TSROOT'])
base=repo/'control-study'
os.environ['TRAVEL_ROOT']=str(repo)
ds=w.parent/'sem_fastgym_v1'
os.environ['SEM_DATA']=str(ds)
sys.path.insert(0,str(base))
from learn import partitions,fit,pair
from optics import image_features
from sem_fastgym import evaluate_controller
def controller(sim,mode,trees,seen,learned):
    def features():
        pic=sim.image; raw=pic.tobytes()
        if raw not in seen:seen[raw]=image_features(pic)
        return seen[raw]
    def score():
        e=features()
        return np.logaddexp(e[::4],e[1::4]).mean() if mode.endswith('scale') else np.exp(e[0])+np.exp(e[1])
    def at(p):
        sim.step(*(int(a-b) for a,b in zip(p,sim.rel_pos)))
    def trial(anchor,j,d):
        a=list(anchor);a[j]+=d;at(a)
    if mode.startswith('hybrid'):
        for _ in range(2):
            c=tuple(sim.rel_pos)
            trial(c,0,-1);lo=features()
            trial(c,0,1);hi=features()
            signature=(lo.tobytes(),hi.tobytes())
            if signature not in learned:learned[signature]=-np.rint(trees(pair(lo,hi))).astype(int).clip(-3,3)
            a=learned[signature]
            at([int(v)+int(d)for v,d in zip(c,a)])
            if not any(a):break
    while True:
        changed=False
        for j in [0,1,2]:
            if sim.steps_remaining<4:sim.stop();return
            origin=tuple(sim.rel_pos)
            value=score();best=0
            for k in (-1,1):
                trial(origin,j,k)
                q=score()
                if q>value:best=k;value=q
            if best!=1:trial(origin,j,best)
            if best:changed=True
        if not changed:sim.stop();return
def worker(d):
    train,test=partitions()[d];trees=fit(train)
    expected={}
    modes=['scale','hybrid_scale','hybrid','gradient']
    with gzip.open(w/'sem'/(d+'.csv.gz'),'rt') as f:
        for x in csv.DictReader(f):
            if x['policy']in modes:
                expected[x['volume'],x['policy'],tuple(int(x[k])for k in ('z','x','y'))]=(tuple(int(x[k])for k in ('end_z','end_x','end_y')),int(x['images']))
    reports=[]
    for vol in test:
        pixels={};learned={}
        for m in modes:
            def fn(sim):controller(sim,m,trees,pixels,learned)
            r=evaluate_controller(fn,ds,volumes=[vol],max_steps=50,open_world_margin=None,max_starts_per_volume=None,seed=32515+int(vol[-2:]))
            n=0
            for rec in r['episodes']:
                k=(vol,m,tuple(rec['start_offset']))
                final=(tuple(rec['final_offset']),rec['steps'])
                assert expected.pop(k)==final,(k,final)
                assert rec['outcome']==('success' if final[0]==(0,0,0) else 'wrong_stop')
                n+=rec['success']
            reports.append(dict(date=d,volume=vol,policy=m,n=len(r['episodes']),correct=n))
        print(vol,'verified',len(pixels),flush=True)
    assert not expected
    (w/'native'/(d+'.json')).write_text(json.dumps(reports,indent=2))
    return sum(x['n']for x in reports)
if __name__=='__main__':
    (w/'native').mkdir(exist_ok=False)
    with ProcessPoolExecutor(max_workers=4)as pool:total=sum(pool.map(worker,sorted(k for k in partitions() if k.startswith('day'))))
    assert total==4*25346
    print('Native end positions, outcomes and steps match for',total)
