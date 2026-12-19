"""Fresh low-temperature experiment. Numerical stress test only."""
import sys,json,argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'extension'))
from thermal_solver import design,compute
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--solver',required=True,type=Path)
    p.add_argument('--out',required=True,type=Path)
    p.add_argument('--stage',choices=['pilot','grid'],required=True)
    p.add_argument('--devices',default='0,1,2,3')
    a=p.parse_args()
    pts=[(*q[:3],.33) for q in design('paired') if q[3]==6]
    assert len(pts)==86
    if a.stage=='pilot':pts=[x for x in pts if x[1:3]==(6,8) and x[0] in (100,104,106,110)]
    grid=iter(pts)
    a.out.mkdir(exist_ok=True,parents=True)
    (a.out/(a.stage+'_plan.json')).write_text(json.dumps(pts)+'\n')
    failures=[]
    def card(n):
        for v in grid:
            try:compute(a,v,n)
            except Exception as e:
                failures.append((v,repr(e)))
                print('Failed',v,repr(e),flush=True)
    ids=list(map(int,a.devices.split(',')))
    with ThreadPoolExecutor(len(ids)) as pool:list(pool.map(card,ids))
    if failures:raise RuntimeError(failures)
