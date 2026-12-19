"""Descriptive null envelopes. Synthetic geometry is deliberately distinguished from the measured panel masks."""
from pathlib import Path
import numpy as np
import sys,json,argparse
from analyze_factorial import aggregate,REPS,FIELDS,Library
from generate_profiles import write

def summary(z):
    p=[0.,.05,.25,.5,.75,.95,.99,1.]
    return dict(n=len(z),**{'q%02d'%round(v*100):float(np.quantile(z,v)) for v in p})

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--out',type=Path,required=True)
    a=parser.parse_args()
    P=Library().labels()
    report={}
    for arm,n in REPS.items():
        report[arm]={}
        for field in FIELDS:
            data=aggregate(P,a.root/'confirm'/arm/field,n)
            sel=data['y']==0
            stats={}
            for key in ['align','unaligned']:
                z=data['raw'][key]
                stats[key]=dict(all=summary(z[sel]),by_drift={str(k):summary(z[sel&(data['drift']==k)]) for k in np.unique(data['drift'])})
            report[arm][field]=stats
            q=stats['align']['all']
            print(arm,field,*[round(q[u],4) for u in ['q25','q50','q75','q95','q100']])
    write(a.out,report)
if __name__=='__main__':main()
