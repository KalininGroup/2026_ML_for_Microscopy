"""Audit matched controls, summarize scores, calibrate on separate blocks and seeds."""
import json
import csv
from pathlib import Path
import numpy as np
from benchmark import OUT, reference, local, METHODS

DEST = Path('results')
DEST.mkdir(exist_ok=True)
rows = list(map(json.loads,(OUT/'scores.jsonl').read_text().splitlines()))
assert len(rows)==171
truth = local(*reference())
y,x = np.indices(truth.shape[:2])
cal = (x//8+y//8)%2==0


def errors(case,seed):
    with np.load(OUT/f'{case}_{seed}_120_pilot.npz') as d:
        return abs(local(d['u'],d['f'])-truth)


def save(name,records):
    with (DEST/name).open('w',newline='') as stream:
        writer = csv.DictWriter(stream,fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


summary = []
for case,cap in [('clean',30),('clean',60),('clean',120),('clean',180),('noise',120),('drift',120),('severe',120)]:
    for method in METHODS:
        subset = [r for r in rows if (r['case'],r['cap'],r['method'])==(case,cap,method)]
        assert len(subset)==(1 if case=='clean' else 5)
        assert all(r['seconds']<=cap and np.isfinite(r['rmse']) for r in subset)
        entry = dict(case=case,cap=cap,method=method,points=round(np.mean([r['points'] for r in subset])),time=round(np.mean([r['seconds'] for r in subset]),4))
        for key in ['local','rmse','force']:
            vals = [r[key] for r in subset]
            entry[key] = round(np.mean(vals),5)
            entry[key+'_sd'] = round(np.std(vals,ddof=1) if len(vals)>1 else 0.,5)
        summary.append(entry)
        if method in ('pilot','fast_raw','fixed','raster','fast_grid'):
            print(case,cap,method,entry['local'],entry['local_sd'],entry['rmse'])
    # Verify fast baselines match exactly and pilot never exceeds fast_grid simulated time
    assert len({(r['points'],round(r['seconds'],5)) for r in rows if r['case']==case and r['cap']==cap and r['method'] in ['fast_raw','fast_grid','fixed']})==1
    fg_time = next(r['seconds'] for r in rows if r['case']==case and r['cap']==cap and r['method']=='fast_grid')
    assert all(r['seconds']<=fg_time+1e-6 for r in rows if r['case']==case and r['cap']==cap and r['method']=='pilot')
save('scores.csv',rows)
save('summary.csv',summary)
intervals = []
seeds = [2031,2032,2033,2034,2035]
for case in ('noise','drift','severe'):
    all_err = {s: errors(case,s) for s in seeds}
    for level in [.5,.7,.8,.9,.95]:
        covs, rads = [], []
        for s in seeds:
            # Leave-one-seed-out + disjoint spatial blocks for honest held-out calibration
            calibration = np.concatenate([all_err[o][cal] for o in seeds if o!=s])
            radius = np.quantile(calibration,level,axis=0,method='higher')
            covs.append((all_err[s][~cal]<=radius).mean())
            rads.append(radius)
        mean_rad = np.mean(rads,axis=0)
        intervals.append(dict(case=case,nominal=level,observed=float(np.mean(covs)),mean_halfwidth_meV=float(mean_rad.mean())))
        if level==.9:
            print(intervals[-1])
            np.savetxt(DEST/f'{case}_radii.csv',np.c_[np.arange(21)*.2,mean_rad],delimiter=',',header='z_A,radius_meV')
save('coverage.csv',intervals)
