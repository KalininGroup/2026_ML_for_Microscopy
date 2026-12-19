"""Replay a fixed subset on raw SEM-FASTGym frames with no descriptor cache."""
import sys,os,gzip,csv,json
from concurrent.futures import ProcessPoolExecutor
from signals import np,UP,DATA,WORK,FOLDS,VOLS,one,read
sys.path.insert(0,str(UP))
from sem_fastgym import SEMFastGym
from sem_fastgym.actions import MOVES
from controller import control
from run import cases,models_for
from replay import decode,Exit
MAP={(('Z','X','Y').index(axis),step):int(action) for action,(axis,step) in MOVES.items()}
def check(v):
    samples=cases(v)[:16]
    ordered=[tuple(int(r[c]) for c in ('z','x','y')) for r in samples]
    models=models_for(v,int(samples[0]['outer_fold']))
    saved={}
    arms=['learned','classical','learned_axis']
    with gzip.open(WORK/'runs'/(v+'.csv.gz'),'rt') as s:
        for r in csv.DictReader(s):
            if r['cap']!='25' or r['arm'] not in arms:continue
            t=tuple(int(r[c]) for c in ('z','x','y'))
            if t in ordered:saved[r['arm'],t]=r
    grid=read(v)
    m=len(grid)//2
    total=0
    checks=0
    for name in arms:
        axis=name.endswith('_axis')
        g=SEMFastGym(DATA,volume_id=v,max_steps=25,open_world_margin=2,action_mode='discrete13' if axis else 'delta_box')
        try:
            for start in ordered:
                record=saved[name,start]
                img,_=g.reset(seed=325,options={'start':start})
                pos=np.array(start)
                actual=[]
                def observe(im):
                    nonlocal checks
                    f=one(im)
                    np.testing.assert_allclose(f,grid[tuple(pos+m)],rtol=1e-6,atol=1e-5)
                    checks+=1
                    return f
                def move(d):
                    actual.append(d)
                    if axis:
                        k=next(i for i,t in enumerate(d) if t)
                        act=MAP[k,d[k]]
                    else:act=np.array([i/2 for i in d]+[-1],dtype=np.float32)
                    frame,_,term,trunc,_=g.step(act)
                    assert not trunc
                    pos[:]+=d
                    if term:raise Exit()
                    return observe(frame)
                try:
                    control(observe(img),move,25,name,models)
                    g.step(0 if axis else np.array([0,0,0,1],np.float32))
                except Exit:pass
                assert actual==decode(record['path']), (v,start,name)
                assert g.sim.steps==int(record['requests']) and g.sim.result.outcome==record['outcome']
                total+=1
        finally:g.close()
    return v,dict(n=total,frames=checks)
if __name__=='__main__':
    with ProcessPoolExecutor(int(os.environ.get('WORKERS','4')))as p:
        results={}
        for v,r in p.map(check,VOLS):
            print(v,r,flush=True)
            results[v]=r
    (WORK/'reports').mkdir(exist_ok=True)
    (WORK/'reports/raw_check.json').write_text(json.dumps(results,indent=2))

