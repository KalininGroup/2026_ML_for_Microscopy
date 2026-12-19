"""Independently replay every selected arm with the archived Python controller."""
import sys, os, json, argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import run as R
import numpy as np


def repeat(arg):
    root,day=arg
    vols=[v for v in R.VOLS if R.M.date[v]==day]
    allowed=sorted(set(R.VOLS)-set(vols))
    fitted=R.learn.train(allowed)
    fitted.n_jobs=1
    n=0
    with np.load(R.HERE/'scores.npz',allow_pickle=False) as scores:
        for v in vols:
            h=R.M.half(v)
            coords=list(itertools.product(range(-h,h+1),repeat=3))
            functions=[dict(zip(coords,s.ravel())) for s in scores[v]]
            multi,cmd=R.M.build(R.M.read(v),fitted)
            assert functions[3]==multi
            with np.load(root/'receipts'/(v+'.npz'),allow_pickle=False) as rec:
                paths=rec['paths']
                outcomes=rec['records']
                actions=rec['commands']
                menu=rec['choices']
            for ki,k in enumerate(R.CELLS):
                for ri,r in enumerate(R.CELLS):
                    if 0 < r[0] < 3:
                        assert cmd[R.M.sub(r,k)]==tuple(actions[ki,ri])
                    for u,mode in enumerate((0,1,2,0,0,2)):
                        scale,step=divmod(int(menu[u]),3)
                        a,p=R.original(k,r,functions[scale],cmd,mode,step+1)
                        assert tuple(outcomes[u,ki,ri])==a,(v,ki,ri,u,a)
                        assert paths[u,ki,ri].tolist()==p+[-1]*(25-len(p)),(v,ki,ri,u,p)
                        n+=1
    return (day,n)


if __name__=='__main__':
    if not __debug__: raise SystemExit('Assertions required')
    arg=argparse.ArgumentParser(description=__doc__)
    arg.add_argument('out',type=Path)
    arg.add_argument('--workers',type=int,default=2)
    a=arg.parse_args()
    digest=R.sha(a.out/'done.json')
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        counts=dict(pool.map(repeat,[(a.out,d) for d in R.DATES]))
    assert sum(counts.values())==6*163840
    receipt=dict(at=R.now(),done_sha256=digest,paths=counts,total=sum(counts.values()),
                 checker_sha256=R.sha(Path(__file__)),mismatches=0)
    print(receipt)
    dest=a.out/'reference_paths.json'
    if not dest.exists(): R.save(dest,receipt)

