"""Generate coupled partner, wrong-neighbour survey and unchanged zoom controls."""
from geometry import *
from device_registration import configuration,simulated
from pairs import neighbours
import argparse

def generate(h,lib,k,mode,other):
    seed=[SEED,KEYS.index(h.key),k]
    qa,qb=configuration(h,seed+[0],'independent')
    target,mask=simulated(lib.cascade(k),h.B,qb,mode,seed+[2],True)
    obs,good=simulated(lib.cascade(k),h.A,qa,mode,seed+[1],True)
    alt,eligible=simulated(lib.cascade(other),h.A,qa,mode,seed+[1],True)
    return dict(observed=obs,alternative=alt,target=h.cut(target),source_ok=good,alt_ok=eligible,
                target_ok=mask[h.gi],truth=k,alternative_id=other)

def make(h,mode,a,lib):
    adj=neighbours(lib.labels())
    folder=a.out/h.key/mode
    folder.mkdir(exist_ok=True,parents=True)
    for start in range(0,len(lib),a.chunk):
        end=min(start+a.chunk,len(lib))
        filename=folder/('s%03d.npz'%start)
        if filename.exists():
            with np.load(filename,allow_pickle=False) as rec:
                assert np.array_equal(rec['truth'],np.arange(start,end)) and rec['seed']==SEED
            continue
        r=[generate(h,lib,k,mode,int(np.random.default_rng([SEED,KEYS.index(h.key),k,9]).choice(adj[k]))) for k in range(start,end)]
        t=filename.with_suffix('.partial')
        with t.open('wb') as f:np.savez(f,seed=SEED,mode=mode,**{k:np.asarray([row[k] for row in r]) for k in r[0]})
        t.replace(filename)
        print(h.key,mode,start,end,flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--chunk',type=int,default=22)
    a=p.parse_args()
    lib=Library()
    for key in KEYS:
        for mode in ('nearest','linear'):make(Field(key),mode,a,lib)
