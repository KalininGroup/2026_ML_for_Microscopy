"""Diagnostic removing both counterfactuals if either target extended beyond support."""
from pathlib import Path
import numpy as np
import sys,json,argparse
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from statistics_pairs import Library,aggregate,effect,summarize_groups
from analyze_factorial import REPS
from generate_profiles import write
from continuous import support
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--dest',type=Path,required=True)
    a=parser.parse_args()
    lib=Library();P=lib.labels()
    common=support(lib)
    # Survey gates in [-32,32] V, offset in [-.375,.375], fractional gain >= -.015.
    assert common[0]<=-32.375/(9.5*.985) and common[-1]>=32.375/(9.5*.985)
    out={}
    for stress,n in REPS.items():
        folder=a.root/'confirm'/stress
        d=aggregate(P,folder/'zoom',n);q=aggregate(P,folder/'bias33',n)
        for k in ('group','y','source','target','drift','repeat'):assert np.array_equal(d[k],q[k])
        records=sum([json.loads((folder/'zoom'/('r%03d'%i)/'label.json').read_text()) for i in range(n)],[])
        oob=np.array([r['pool_n_out'] for r in records])
        keep=np.repeat(oob.reshape(-1,2).max(1)==0,2)
        assert np.array_equal(d['y'][keep],np.tile([0,1],int(keep.sum()/2)))
        def compare(z1,z0):
            y=d['y'][keep];g=d['group'][keep]
            assert len(np.unique(g))==15
            return dict(left=float(summarize_groups(y,z1[keep],g).mean()),right=float(summarize_groups(y,z0[keep],g).mean()),
                        effect=effect(y,z1[keep],z0[keep],g,.975))
        res=dict(n=int(keep.sum()),total=len(keep),excluded_pairs=int((~keep).sum()/2),
                 free_vs_shared=compare(d['raw']['free'],d['raw']['shared']),
                 wider_vs_narrow=compare(q['raw']['free'],d['raw']['free']))
        print(stress,res['n'],*[round(res[k]['effect']['mean'],6) for k in ('free_vs_shared','wider_vs_narrow')])
        out[stress]=res
    write(a.dest,out)
if __name__=='__main__':main()
