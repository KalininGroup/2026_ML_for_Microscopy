"""Paired module removals. Preserve revisit cost for the registration control."""
from benchmark import CASES, OUT, load, instrument, score, reference, acquire, reconstruct
import csv
import os
import time
import numpy as np


def run():
    start = time.perf_counter()
    print(os.getpid(), time.ctime(), flush=True)
    data, truth = load(), reference()
    rows = []
    for case in ('noise', 'drift', 'severe'):
        noise, drift = CASES[case]
        for seed in range(2031,2036):
            for mode in ('full','no_registration','no_smoothing','phase_only','fixed_12ms'):
                if mode in ('full','phase_only','fixed_12ms'):
                    trace = acquire(instrument(data,drift,noise,seed),'pilot',120,
                                    phase_only=mode=='phase_only',fixed_dwell=mode=='fixed_12ms')
                pred = reconstruct(trace,register=mode!='no_registration',smooth=mode!='no_smoothing')
                if mode=='full':
                    with np.load(OUT/f'{case}_{seed}_120_pilot.npz') as ref:
                        np.testing.assert_allclose(pred[0],ref['u'],atol=1e-6)
                stats = score(pred,truth)
                assert trace[-1][0]<=115.632001 and np.isfinite(stats['local'])
                rows.append(dict(case=case,seed=seed,variant=mode,seconds=trace[-1][0],
                                 points=len(trace),W_meV=stats['local'],U_meV=stats['rmse'],F_pN=stats['force']))
            print(len(rows),case,seed,round(time.perf_counter()-start,2),flush=True)
    with open('results/ablations.csv','w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)


if __name__=='__main__':
    run()
