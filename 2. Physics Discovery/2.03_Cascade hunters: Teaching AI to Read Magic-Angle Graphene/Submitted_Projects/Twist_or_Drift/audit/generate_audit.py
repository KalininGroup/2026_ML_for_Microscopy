"""Generate an independent balanced audit set with the public forward model."""
from pathlib import Path
import numpy as np
import csv, json, os, time, sys, hashlib
import cascade_hunters as ch
from cascade_hunters.forward import Grid, LEVELS, PROFILES, params_for, make_pseudo

SEED=1712103269
CONFIRM_SEED=1712103271
PROFILES_IN_ORDER=('noisy-tip','warm-broad','miscalibrated','mixed')
LEVELS_IN_ORDER=('easy','medium','hard')
def generate(dest,seed=SEED):
    if (dest/'truth.csv').exists():raise FileExistsError('Refusing to overwrite an existing audit')
    dest.mkdir(parents=True,exist_ok=True)
    templates=sorted(ch.theory_index(),key=lambda x:x['name'])
    assert len(templates)==86
    n=len(templates)*len(PROFILES_IN_ORDER)*len(LEVELS_IN_ORDER)
    seeds=np.random.SeedSequence(seed).spawn(n+1)
    ids=np.random.default_rng(seeds[-1]).permutation(n)
    rows=[]; digests={}
    for t in templates:
        cascade=ch.load_theory(t['name'])
        for profile in PROFILES_IN_ORDER:
            for level in LEVELS_IN_ORDER:
                index=len(rows); pid=f'audit_{ids[index]:04d}'
                rng=np.random.default_rng(seeds[index])
                p=params_for(PROFILES[profile],LEVELS[level],rng,jitter=(0.7,1.3))
                pe=make_pseudo(cascade,p,Grid.like('wong2020-low'),rng,max_nu_gap=0.151)
                case=dest/'public'/'pseudo'/'audit'/pid
                case.mkdir(exist_ok=True,parents=True)
                hd=hashlib.sha256()
                for key in ('bias','gate','didv','current'):
                    x=pe[key].astype(np.float32)
                    assert np.isfinite(x).all()
                    np.save(case/(key+'.npy'),x)
                    hd.update(x.tobytes())
                meta={'id':pid,'level':level,'layout':'arrays (n_bias, n_gate)','units':dict(bias='mV',gate='V',didv='nS',current='nA'),'nominal_gate_calibration':dict(V_cnp=0.,dV_per_nu=9.5),'setpoint':dict(V_set=-75.,I_set=-.55)}
                (case/'meta.json').write_text(json.dumps(meta,indent=1)+'\n')
                digests[pid]=hd.hexdigest()
                rows.append(dict(id=pid,level=level,profile=profile,cascade=t['name'],theta=t['theta'],eps=t['eps'],w0w1=t['w0w1']))
    assert len(set(digests.values()))==n
    with (dest/'truth.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys());writer.writeheader()
        writer.writerows(sorted(rows,key=lambda x:x['id']))
    (dest/'inputs.json').write_text(json.dumps(digests,sort_keys=True,indent=1)+'\n')
    print(n,'audit items generated with unique measurements')
if __name__=='__main__':generate(Path(sys.argv[1]),CONFIRM_SEED if '--confirm' in sys.argv[2:] else SEED)
