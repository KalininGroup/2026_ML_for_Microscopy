"""Chronological marker schedules and public charge calculations."""
import numpy as np
from functools import lru_cache
import schedule,compact12
PITCH_NM=22.4
@lru_cache(None)
def route(v,j,kind):
 if j==0:return compact12.route(v,j,'forward')
 if kind=='triangle':
    seq=list(v.rows)[::2]+list(v.rows)[1::2][::-1]
    return np.array([r*31+c for i,r in enumerate(seq) for c in (range(31) if i%2==0 else reversed(range(31)))])
 if kind=='serpentine':
    return np.array([r*31+c for i,r in enumerate(v.rows)for c in (range(31)if i%2==0 else reversed(range(31)))])
 return compact12.route(v,j,kind)
def make(spec,baseline):
 name,seams,kind=spec
 if name=='legacy':return baseline
 return schedule.Path(baseline.warm,tuple(seams),272)
@lru_cache(None)
def verify(p,kind):
 t=p.check();vs=p.visits()
 assert len(vs)>1 and vs[-1].release<=255
 assert len(t.ravel())==16384 and sum(v.samples for v in vs)+961+16384==19267
 total=0.;peak=0.;paths=[]
 for j,v in enumerate(vs):
    ids=route(v,j,kind)
    assert len(ids)==len(set(ids.tolist()))==v.samples and set(ids.tolist())==set(r*31+c for r in v.rows for c in range(31))
    z=np.c_[ids%31,ids//31];ds=np.linalg.norm(np.diff(z,axis=0),axis=1)*PITCH_NM/1000
    if j:
        paths.extend(ids);total+=ds.sum()
        a=600000.;vmax=450.;l=ds.max()
        need=(2*np.sqrt(l/a)if l<=vmax**2/a else l/vmax+vmax/a)+.0015
        peak=max(peak,need)
        assert need<4/961
 assert sorted(paths)==list(range(961))
 return float(total),float(peak),float(p.width),float(t[-1,-1])


def clock(spec,base,ann):
    import gap14
    if spec[0] not in gap14.ARMS:
        raise ValueError('unpriced schedule')
    if spec[0] in gap14.ARMS:
        return gap14.clock(spec,base,ann)
    name,rows,kind=spec
    if name.startswith('conditional') and ann==144:
        rows=[49,rows[1]]
    return make((name,rows,kind),base)
@lru_cache(None)
def action(path):
    # First complete row after data release + analysis + 6 s operator allowance.
    final=float(path.timing()[-1,-1]); rows=path.row_clock()
    when=np.array([v.release+.1 for v in path.visits()[1:]])
    row=np.searchsorted(rows,when+6)
    left=np.where(row<128,final-rows[np.minimum(row,127)],-1.)
    return left,row
