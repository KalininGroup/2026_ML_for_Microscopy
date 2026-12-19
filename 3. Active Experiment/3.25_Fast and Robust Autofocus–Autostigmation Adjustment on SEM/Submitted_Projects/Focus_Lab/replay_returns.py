"""Read-only PPO return replay. Install focus/requirements.txt. No PPO weights required."""
from pathlib import Path
import sys, os, argparse, csv, math
from concurrent.futures import ProcessPoolExecutor
ROOT=Path(__file__).resolve().parent
STUDIES=ROOT/'studies'
ROB=STUDIES/'Robustness 325'

def replay(volume):
    # The archived analysis imports these environment variables at module load.
    # This path only reads feature grids, policy outputs and PPO action logs.
    os.environ.update(PACK325=str(ROOT/'focus'),KG_UP=str(ROOT/'focus/code'),
                      NATIVE_WORK=str(ROOT/'native'), SEM_DATA=str(ROOT/'focus/data'),
                      OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1')
    sys.path[:0]=[str(ROB),str(STUDIES/'Reliability 325'),str(STUDIES/'Decision 325'),str(ROOT/'focus/code')]
    from equal_cost import job
    return job(volume)

def main():
    if not __debug__:raise SystemExit('Run with assertions enabled.')
    opt=argparse.ArgumentParser(description=__doc__)
    opt.add_argument('--volume',default='vol_32',choices=['all']+[f'vol_{n:02d}' for n in range(1,41)])
    opt.add_argument('--workers',type=int,default=2,choices=range(1,9))
    args=opt.parse_args()
    def key(r):return r['v'],int(r['seed']),int(r['cap']),int(r['reserve'])
    with (ROB/'equal_cost.csv').open()as f:refs={key(r):r for r in csv.DictReader(f)}
    names=sorted({v for v,_,_,_ in refs if args.volume in ('all',v)})
    assert len(names)==(40 if args.volume=='all'else 1)
    results={}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for records in pool.map(replay,names):
            for r in records:
                k=key(r)
                assert k not in results and r['date']==refs[k]['date']
                for field in r.keys()-{'v','date'}:
                    assert math.isclose(r[field],float(refs[k][field]),abs_tol=1e-10),(k,field)
                results[k]=r
            print(records[0]['v'],'verified',flush=True)
    assert len(results)==len(names)*3*2*3
    with (ROB/'equal_summary.csv').open()as f:
        for row in csv.DictReader(f):
            cap,budget=int(row['cap']),int(row['reserve'])
            group=[r for (_,_,c,q),r in results.items()if (c,q)==(cap,budget)]
            def mean(field):
                v=sum(r[field]for r in group)/len(group)
                if len(names)==40:assert math.isclose(v,float(row[field]),abs_tol=1e-10)
                return v
            print(f"Cap {cap}, reserve {budget}: PPO {mean('base'):.2%}, return {mean('MS'):.2%}, equal cost {mean('equal_cost'):.2%}, images {mean('cost'):.2f}")
if __name__=='__main__':main()

