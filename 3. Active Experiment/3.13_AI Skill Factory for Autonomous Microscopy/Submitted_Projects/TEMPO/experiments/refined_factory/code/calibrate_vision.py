"""Use only development scenes. Re-score alternative diameter estimators on identical detections."""
from mlm3 import skills as bench
import os,json,time
from pathlib import Path
d=Path('experiments/full-01')
m=bench.connect(int(os.environ['MICRA_PORT']))
skills=bench.load_skills(d/'frozen')
t='find_particles'
mod=skills[t]
original=mod.choose
for seed in [20,4,22,6]:
    for control in ('eucentric_height','center_c2_aperture'):
        params,truth=bench.prepare(m,control,seed)
        skills[control].run(m,**params)
    params,truth=bench.prepare(m,t,seed)
    assert params["size_nm"]==[40,120]
    needle=params["aspect"][0]>=3
    features=[]
    def capture(xs,ys):
        features.append(xs)
        return True
    mod.choose=capture
    start=time.monotonic()
    coords=mod.run(m,**params)['positions_nm']
    assert len(coords)==len(features)
    table=[]
    for scale in [.76,.80,.82,.84,.86,.88,.90,.92,.94,.96,.98,1.,1.02,1.04,1.05,1.06,1.08,1.10,1.12,1.14,1.16,1.18,1.2]:
        selected=[p for p,(diam,ratio) in zip(coords,features) if (ratio>2.3)==needle and 40<=diam*scale<=120]
        ok,details=bench.check(m,t,params,truth,dict(positions_nm=selected))
        table.append(dict(scale=scale,**details))
    print(seed,[(row['scale'],round(row['f1'],3)) for row in table],flush=True)
    (d/f'sweep-{seed}.json').write_text(json.dumps(dict(seed=seed,needle=needle,seconds=time.monotonic()-start,rows=table),indent=2))
