"""Seal once. Replay all baselines before evaluating a single new arm."""
from pathlib import Path
import argparse, csv, datetime, hashlib, json, os, platform, subprocess, sys
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EQ = REPO/'equal_tuning'
sys.path.insert(0,str(HERE))
import search as S

ARMS = ('classical','ranked','random_diagonal','random_unseen')
CAPS = (25,15)


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def now():
    return datetime.datetime.now().astimezone().isoformat()


def load(p):
    return json.loads(p.read_bytes())


def save(p, data):
    with p.open('x',encoding='utf8',newline='\n') as f:
        json.dump(data,f,indent=2,allow_nan=False)


def manifest():
    files = [HERE/name for name in ('Protocol.md','run.py','search.py','verify.py')]
    files += [EQ/'scores.npz',EQ/'verify.py',EQ/'kernel.py',REPO/'control-study/volumes.csv']
    files += [EQ/'results'/name for name in ('decision.json','done.json','lock.json','choices.json','candidates.csv')]
    files += sorted((EQ/'results/receipts').glob('vol_*.npz'))
    return {p.relative_to(REPO).as_posix():sha(p) for p in files}


def seal(out):
    out.mkdir(exist_ok=False)
    save(out/'lock.json',dict(at=now(),sha256=manifest(),numpy=np.__version__,python=platform.python_version(),
        arms=ARMS,caps=CAPS,metrics=['branches','hits','requests','travel','guards','first_improvements']))


def details():
    with (REPO/'control-study/volumes.csv').open(encoding='utf-8-sig',newline='') as f:
        meta={r['volume_id']:r['acquired_date'] for r in csv.DictReader(f)}
    assert len(meta)==40 and len(set(meta.values()))==7
    picks=load(EQ/'results/choices.json')['dates']
    assert all(picks[date][0]==10 for date in meta.values())
    assert meta==load(EQ/'results/lock.json')['dates']
    return meta


def windows(scores):
    """The evaluator maps a local request to an image. Hide the label from the controller."""
    h=len(scores)//2
    assert np.isfinite(scores).all() and scores.shape==(2*h+1,)*3
    for xyz in S.GRID:
        box=scores[tuple(slice(h-j,h-j+4) for j in xyz)]
        assert box.shape==(4,4,4)
        yield box.ravel().tolist().__getitem__


def length(path):
    return sum(S.TRAVEL[a][b] for a,b in zip(path,path[1:]))


def original_check(meta, cache):
    n=0
    for v in meta:
        with np.load(EQ/'results/receipts'/(v+'.npz'),allow_pickle=False) as f:
            rec=f['records'][0].tolist()
            paths=f['paths'][0].tolist()
            assert int(f['choices'][0])==10
        for t,read in enumerate(windows(cache[v][3])):
            for start in range(64):
                _,path,g=S.baseline(read,start,25)
                hit=path[-1]==t
                assert paths[t][start]==path+[-1]*(25-len(path)),(v,t,start)
                assert [hit,len(path),length(path),g,hit and not g]==rec[t][start],(v,t,start)
                n+=1
    assert n==163840
    return n


def evaluate(read,t,start,cap):
    seen,path,guard=S.baseline(read,start,cap)
    before=length(path)
    hit=int(path[-1]==t)
    base=[1,hit,len(path),before,int(guard),0]
    options=S.eligible(seen,path,guard,cap)
    if not options:
        return [base]*4, -1, path, path
    chosen=min(options)[1]
    pool={q for loss,q in options}
    # The evaluator enumerates all independent random choices. No branch sees another's scores.
    diag=[0]*6
    any_point=[0]*6
    best_path=ranked=None
    for q,val in enumerate(seen):
        if val is not S.UNSEEN:
            continue
        p,g,up=S.probe(read,seen,path,q,cap)
        assert not hit or p[-1]==t
        assert len(path)<len(p)<=cap and p[:len(path)]==path
        stats=[1,int(p[-1]==t),len(p),before+length(p[len(path)-1:]),int(g),int(up)]
        if q==chosen:
            ranked,best_path=stats,p
        for j,a in enumerate(stats):
            any_point[j]+=a
            if q in pool:diag[j]+=a
    assert diag[0]==len(options) and ranked and best_path
    return [base,ranked,diag,any_point],chosen,path,best_path


def volume(scores,cap,dest):
    rec=np.zeros((64,64,4,6),dtype=np.int16)
    pick=np.full((64,64),-1,dtype=np.int8)
    paths=np.full((64,64,2,cap),-1,dtype=np.int8)
    for t,read in enumerate(windows(scores)):
        for start in range(64):
            rows,q,a,b=evaluate(read,t,start,cap)
            rec[t,start]=rows
            pick[t,start]=q
            for arm,path in enumerate((a,b)):
                paths[t,start,arm,:len(path)]=path
    with dest.open('xb') as f:np.savez_compressed(f,records=rec,pick=pick,paths=paths)


def run(out):
    assert not (out/'START.json').exists()
    assert manifest()==load(out/'lock.json')['sha256']
    save(out/'START.json',dict(at=now(),lock=sha(out/'lock.json')))
    subprocess.run([sys.executable,'-I','-B',str(EQ/'verify.py')],cwd=REPO,check=True)
    meta=details()
    with np.load(EQ/'scores.npz',allow_pickle=False) as cache:
        n=original_check(meta,cache)
        save(out/'baseline.json',dict(at=now(),checked=n,mismatches=0))
        print('Baseline matched',n,flush=True)
        for cap in CAPS:
            sub=out/str(cap)
            sub.mkdir()
            for v in meta:
                volume(cache[v][3],cap,sub/(v+'.npz'))
                if int(v[-2:])%10==0:print(cap,v,now(),flush=True)
    assert manifest()==load(out/'lock.json')['sha256']
    files={p.relative_to(out).as_posix():sha(p) for p in sorted(out.rglob('*')) if p.is_file()}
    save(out/'done.json',dict(at=now(),files=files))


if __name__=='__main__':
    if not __debug__:raise SystemExit('Run without -O')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['seal','run'])
    parser.add_argument('out',type=Path)
    args=parser.parse_args()
    (seal if args.action=='seal' else run)(args.out.resolve())

