"""Run one sealed comparison. Provide a new output directory. No raw-data access required."""
import argparse, csv, hashlib, itertools, json, os, platform, sys
from datetime import datetime
from fractions import Fraction
from pathlib import Path
from statistics import mean

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
WINDOW = REPO/'diagnostics'/'Window 325'
os.environ['TRAVEL_ROOT'] = str(REPO)
for key in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS'):
    os.environ[key] = '1'
sys.path[:0] = [str(HERE), str(WINDOW), str(REPO/'auditor')]
import kernel as K
import geometry
import motion as M
import learn
import cv2, numba, numpy as np, sklearn, scipy

VOLS = M.vols
DATES = M.days
CELLS = [tuple(map(int, row)) for row in K.GRID]
SOURCES = [HERE/name for name in ('run.py','kernel.py','prepare.py','preregistration.json','scores.npz')]
SOURCES += [REPO/'PREREGISTRATION_325_EQUALTUNING.md',REPO/'auditor'/'geometry.py']
SOURCES += [WINDOW/name for name in ('frames.py','motion.py','tune.py','recorded.json')]
SOURCES += [REPO/'margin-study'/f for f in ('policy.py','efficient.py')]
SOURCES += [REPO/'control-study'/f for f in ('optics.py','learn.py','volumes.csv')]
SOURCES += [M.features(v) for v in VOLS]
EMPTY = np.zeros((64,64,3), dtype=np.int16)
STATS = ('exact','requests','travel','guards','exact_fixed')


def now(): return datetime.now().astimezone().isoformat()
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p, v):
    with p.open('x',encoding='utf8') as f:
        json.dump(v,f,indent=2,allow_nan=False)


def inputs():
    reg = json.loads((HERE/'preregistration.json').read_text(encoding='utf-8-sig'))
    assert sha(REPO/'PREREGISTRATION_325_EQUALTUNING.md') == reg['sha256']
    checks = json.loads((WINDOW/'recorded.json').read_bytes())['checks']
    assert len(VOLS) == len(checks) == 40 and len(DATES) == 7
    assert {r['v']:r['feature_sha256'] for r in checks} == {v:sha(M.features(v)) for v in VOLS}
    assert sorted(VOLS) == sorted(M.meta)
    return {p.relative_to(REPO).as_posix():sha(p) for p in SOURCES}


def seal(out):
    manifest = inputs()
    versions = {m.__name__:m.__version__ for m in (np,sklearn,numba,scipy,cv2)}
    out.mkdir(exist_ok=False)
    save(out/'lock.json',dict(at=now(),sha256=manifest,versions=versions,python=platform.python_version(),
         dates=M.date, arms=K.ARMS, scores=K.SCORES, steps=K.MENUS, metrics=STATS))


def coords(k,r):
    return M.sub(r,k),(M.sub(M.Z,k),M.sub((3,3,3),k))


def original(k,r,score,jumps,mode,first):
    start,bounds=coords(k,r)
    ep=M.Recorded(start,bounds,score,jumps,trace=True)
    rec=M.call(ep,M.bounded,('search','learn','probe')[mode],K.MENUS[first-1],(M.Z,M.Z))
    assert rec[-1] in (0,1) and len(ep.path)==rec[3] and 1<=rec[3]<=25
    assert all(ep.allows(x) for x in ep.path)
    exact=int(rec[:3]==M.Z)
    path=[(x[0]+r[0])*16+(x[1]+r[1])*4+x[2]+r[2] for x in ep.path]
    return (exact,rec[3],rec[5],rec[7],int(exact and not rec[7])),path


def preflight():
    audit=geometry.audit(geometry.placements('balanced',4),25)
    assert audit['observations']==64 and audit['cases']==4096 and audit['blind_stop']==1/64<=.02
    assert audit['blind_visit']==25/64 and audit['support_mass']=={64:1.0}
    assert np.array_equal(K.INDEX, np.array([[(r[0]-k[0]+3)*49+(r[1]-k[1]+3)*7+r[2]-k[2]+3 for r in CELLS] for k in CELLS]))
    for mode,step in itertools.product(range(3),range(1,4)):
        rows,paths=K.batch(np.ones((64,64)),EMPTY,mode,step)
        assert np.all(paths==paths[0:1]) and (rows[:,:,0].sum(axis=0)==1).all()
    rng=np.random.default_rng(325)
    test=rng.integers(0,20,size=343).astype(float)
    jumps=rng.integers(-3,4,size=(343,3),dtype=np.int16)
    q=list(itertools.product(range(-3,4),repeat=3))
    scores=dict(zip(q,test))
    data=dict(zip(q,map(M.vec,jumps)))
    tested=0
    for mode,step in itertools.product(range(3),range(1,4)):
        rows,paths=K.batch(test[K.INDEX],jumps[K.INDEX],mode,step)
        for ki,k in enumerate(CELLS):
            for ri,r in enumerate(CELLS):
                expect,trace=original(k,r,scores,data,mode,step)
                assert tuple(rows[ki,ri])==expect and paths[ki,ri,:len(trace)].tolist()==trace
                tested+=1
    return dict(audit=audit,constant_trajectories=9*4096,artificial_reference_paths=tested)


def score_cache():
    out={}
    with np.load(HERE/'scores.npz',allow_pickle=False) as pack:
        assert sorted(pack.files)==VOLS
        for v in VOLS:
            grid=pack[v]
            h=M.half(v)
            assert grid.shape==(4,2*h+1,2*h+1,2*h+1) and np.isfinite(grid).all()
            a=grid[:,h-3:h+4,h-3:h+4,h-3:h+4].reshape(4,-1)
            out[v]=np.ascontiguousarray(a[:,K.INDEX])
            x=M.read(v)
            for i,q in enumerate(itertools.product(range(-3,4),repeat=3)):
                assert a[3,i]==float(np.logaddexp(x[q][0::4],x[q][1::4]).mean())
    return out


def train(exclude):
    tr=[v for v in VOLS if M.date[v] not in exclude]
    assert set(map(M.date.get,tr))==set(DATES)-set(exclude)
    model=learn.train(tr)
    model.n_jobs=1
    return model,tr


def corrections(v,model):
    _,cmd=M.build(M.read(v),model)
    grid=np.full((343,3),99,dtype=np.int16)
    for i,q in enumerate(itertools.product(range(-3,4),repeat=3)):
        if q in cmd:
            grid[i]=cmd[q]
    arr=grid[K.INDEX]
    assert (abs(arr[:,16:48])<=3).all()
    return arr


def sweep(scores,cmd,mode):
    totals=np.empty((12,5),dtype=np.int64)
    for index in range(12):
        a,b=divmod(index,3)
        rows,_=K.batch(scores[a],cmd,mode,b+1)
        totals[index]=rows.sum((0,1))
    return totals


def select(candidates,allowed,held):
    # All volumes contribute 4,096 cases. Use fractions for exact tie-breaking.
    def key(i):
        def avg(j):
            return mean(mean(Fraction(int(candidates[v][i,j]),4096) for v in VOLS
                             if M.date[v]==d) for d in DATES if d!=held)
        return -avg(0),avg(1),i
    return min(allowed,key=key)


def run(out):
    lock=json.loads((out/'lock.json').read_bytes())
    assert inputs()==lock['sha256'] and lock['dates']==M.date
    if (out/'START.json').exists():
        raise SystemExit('Existing run. Use a fresh directory.')
    save(out/'START.json',dict(time=now(),lock=sha(out/'lock.json')))
    checks=preflight()
    cache=score_cache()
    save(out/'preflight.json',dict(at=now(),**checks))
    print('Geometry, feature and reference checks passed',now(),flush=True)
    static={a:{v:sweep(cache[v],EMPTY,a) for v in VOLS} for a in (0,2)}
    print('Classical and zero-command grids complete',now(),flush=True)
    inner={d:{} for d in DATES}
    fits=[]
    for d,e in itertools.combinations(DATES,2):
        model,tr=train({d,e})
        fits.append(dict(held=[d,e],training=tr))
        for test,val in [(d,e),(e,d)]:
            for v in VOLS:
                if M.date[v]==val:
                    assert v not in tr
                    inner[test][v]=sweep(cache[v],corrections(v,model),1)
        print('Inner',d,e,now(),flush=True)
    with (out/'candidates.csv').open('x',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(['outer','validation','volume','mode','index',*STATS])
        for held in DATES:
            for mode,data in [(0,static[0]),(1,inner[held]),(2,static[2])]:
                for v in VOLS:
                    if held==M.date[v]:continue
                    for i,row in enumerate(data[v]):
                        wr.writerow([held,M.date[v],v,mode,i,*row])
    chosen={}
    for d in DATES:
        assert set(inner[d])=={v for v in VOLS if M.date[v]!=d}
        chosen[d]=[select(src,range(9 if arm==3 else 0,12),d)
                   for arm,src in enumerate((static[0],inner[d],static[2],static[0]))]
    save(out/'choices.json',dict(at=now(),dates=chosen,sha256=sha(out/'candidates.csv')))
    dest=out/'receipts'
    dest.mkdir()
    for d in DATES:
        model,tr=train({d})
        fits.append(dict(held=[d],training=tr))
        for v in VOLS:
            if M.date[v]!=d:continue
            cmd=corrections(v,model)
            chosen_ids=chosen[d]+[chosen[d][1]]*2
            arms=[]
            for mode,index in zip([0,1,2,0,0,2],chosen_ids):
                scale,j=divmod(index,3)
                rec,path=K.batch(cache[v][scale],cmd if mode==1 else EMPTY,mode,j+1)
                if mode!=1:
                    np.testing.assert_array_equal(rec.sum((0,1)),static[mode][v][index])
                arms.append((rec,path))
            outcomes,paths=map(np.stack,zip(*arms))
            np.testing.assert_array_equal(outcomes[1,:,list(range(16))+list(range(48,64))],outcomes[4,:,list(range(16))+list(range(48,64))])
            with (dest/(v+'.npz')).open('xb') as f:
                np.savez_compressed(f,records=outcomes,paths=paths,commands=cmd,choices=chosen_ids)
        print('Outer',d,now(),flush=True)
    assert inputs()==lock['sha256']
    save(out/'done.json',dict(at=now(),fits=fits,files={p.relative_to(out).as_posix():sha(p)
         for p in sorted(out.rglob('*')) if p.is_file()}))


if __name__=='__main__':
    if not __debug__:raise SystemExit('Assertions required')
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('action',choices=['seal','run'])
    arg.add_argument('out',type=Path)
    opt=arg.parse_args()
    (seal if opt.action=='seal' else run)(opt.out)

