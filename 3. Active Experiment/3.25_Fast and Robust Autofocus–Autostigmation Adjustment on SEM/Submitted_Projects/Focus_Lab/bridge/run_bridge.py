"""Seeded official 50-acquisition diagnostic. Set SEM_DATA to the V1.0 dataset."""
import os,sys,json,hashlib,datetime,csv,gzip,argparse,itertools
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
P=Path(__file__).resolve().parent
R=P.parent
SCREEN=R/'benchmark'/'screen'
UP=SCREEN/'evidence'/'upstream'
sys.path[:0]=[str(R),str(SCREEN)]
import screen as S
from sem_fastgym.benchmark import _sample_starts
from limit_guard import Bounds
import numpy as np

def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def now():return datetime.datetime.now().astimezone().isoformat()
def guarded(sim,actor,bounds):
    build=S.af.ObservationBuilder(actor.actor.meta)
    prev=delta=None
    trace=[]
    blocks=0
    while not sim.done:
        obs=build.build(actor.feature(sim.image),last_action=prev,step_delta=delta)
        pred=actor.actor.act(obs)
        if pred==actor.actor.stop_action:
            sim.stop()
            break
        before=sim.rel_pos
        proposal=actor.moves[pred]
        applied=bounds.step(before,proposal,outside='clip')
        diff=int(applied!=proposal)
        blocks+=diff
        if not any(applied):
            sim.stop()
            return trace,blocks,int(pred)
        act=actor.index[applied]
        _,done,_=sim.step(*applied)
        if done and sim.outcome=='truncated':break
        delta=S.sub(sim.rel_pos,before)
        assert delta==applied
        trace.append((int(pred),int(act),delta,diff))
        prev=act
    return trace,blocks,None


def evaluate(item):
    dest,v=item
    n=16
    seed=32500+int(v[-2:])
    runner=S.Strategies()
    reference=None
    records=[]
    for label,margin in [('open',2),('strict',0),('clamp',None)]:
        for arm in ('actor','guard','gradient'):
            paths=[]
            starts=[]
            def run(sim):
                if not starts:
                    coords=sim.start_offsets(v)
                    starts.extend(_sample_starts(coords,n,np.random.default_rng(seed)))
                q=starts[len(paths)]
                if arm=='guard':
                    axes=list(zip(*sim.start_offsets(v)))
                    box=Bounds(tuple(min(a)-x for a,x in zip(axes,q)),tuple(max(a)-x for a,x in zip(axes,q)))
                    path,blocks,last=guarded(sim,runner,box)
                else:
                    path=runner.policy(sim,'actor') if arm=='actor' else runner.classical(sim)
                    blocks,last=0,None
                assert sim.done and len(path)+1==sim.result.steps<=50
                assert tuple(sim.result.start_offset)==tuple(q)
                paths.append(dict(path=path,blocks=blocks,blocked_stop=last))
            result=S.evaluate_controller(run,Path(os.environ['SEM_DATA']),volumes=[v],seed=seed,
                     max_steps=50,open_world_margin=margin,max_starts_per_volume=n)
            episodes=result['episodes']
            assert len(episodes)==len(paths)==n
            keys=[tuple(x['start_offset']) for x in episodes]
            if reference is None:reference=keys
            assert keys==reference and len(set(keys))==n
            assert abs(result['exact_success']-sum(z['success'] for z in episodes)/n)<1e-10
            for z,t in zip(episodes,paths):
                records.append(dict(**z,**t,arm=arm,condition=label))
    with gzip.GzipFile(filename=str(dest/(v+'.json.gz')),mode='xb',mtime=0) as f:
        f.write(json.dumps(records,separators=(',',':'),default=int).encode())
    return v


if __name__=='__main__':
    if not __debug__:raise SystemExit('Enable assertions')
    a=argparse.ArgumentParser()
    a.add_argument('out',type=Path)
    opt=a.parse_args()
    p=opt.out.resolve()
    p.mkdir(exist_ok=False)
    files=[P/'Protocol.md',Path(__file__),R/'limit_guard'/'guard.py',SCREEN/'screen.py',
           UP/'scripts'/'afas_rl_v2.py',*sorted((UP/'sem_fastgym').rglob('*.py')),
           UP/'sem_fastgym'/'data'/'oob_beam_fits_v1.json',*sorted((UP/'pretrained'/'plain47_64_64_32').glob('*.*'))]
    S.save(p/'lock.json',dict(at=now(),sha256={x.relative_to(R).as_posix():sha(x) for x in files},
         python=sys.version.split()[0],numpy=np.__version__,onnxruntime=S.onnxruntime.__version__,opencv=S.cv2.__version__))
    with (R/'control-study'/'volumes.csv').open(encoding='utf-8-sig',newline='') as f:
        vs=[row['volume_id'] for row in csv.DictReader(f)]
    assert len(set(vs))==40
    with ProcessPoolExecutor(max_workers=3) as pool:
        for v in pool.map(evaluate,[(p,v) for v in vs]):
            print(v,now(),flush=True)
    S.save(p/'done.json',dict(finished=now(),files={q.name:sha(q) for q in sorted(p.glob('*'))}))

