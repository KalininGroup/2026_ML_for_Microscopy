"""Run a single time-limited experiment. No reference field is loaded."""
import argparse
import csv
import time
import os
from pathlib import Path
import numpy as np
from policy import acquire, METHODS
from plant import instrument, load, DATA
from reconstruct import reconstruct, QUERY, HEIGHT


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--method',choices=METHODS,default='pilot')
    parser.add_argument('--cap',type=int,choices=[30,60,120,180],default=60)
    parser.add_argument('--official',action='store_true',help='Use TipVoxel 1.1 directly (slow)')
    args = parser.parse_args()
    folder = Path('runs')/('official' if args.official else 'fast')
    folder.mkdir(parents=True,exist_ok=True)
    prefix = folder/f'{args.method}_{args.cap}'
    print(os.getpid(),time.ctime(),prefix,flush=True)
    if args.official:
        import sys
        sys.path.insert(0,'_tmp/tip/TipVoxel-main')
        from TipVoxel_API import Simulator
        with Simulator(DATA) as api:
            api.reset(1.,1.,0.)
            def read(*cmd):
                r = api.measure(*cmd)
                return r.frequency_shift_hz,r.phase_error_rad
            trace = acquire(read,args.method,args.cap)
    else:
        trace = acquire(instrument(load(),(0.,0.,0.),0,2026),args.method,args.cap)
    with prefix.with_suffix('.csv').open('w',newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow('t_s x_A y_A z_A dwell_s action drive_Hz phase_rad estimated_Hz'.split())
        writer.writerows(trace)
    u,f,df = reconstruct(trace)
    if not np.all(np.isfinite(u)):
        raise ValueError('incomplete field')
    np.savez(prefix.with_suffix('.npz'),u=u,f=f,df=df,xy_A=QUERY,z_A=HEIGHT/100)
    print(len(trace),trace[-1][0],time.ctime())


if __name__=='__main__':
    main()
