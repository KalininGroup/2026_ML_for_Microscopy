"""Numerical excerpts from Study 12B schedule.py. See sources.json."""

from dataclasses import dataclass
from functools import lru_cache
import numpy as np
from .timing import WARM

@lru_cache(None)
def subset(q,k):
    assert q in (1,2,3,4) and 0<=k<q
    return tuple(range(k,31,q))

@dataclass(frozen=True)
class Visit:
    start:float
    q:int=1
    k:int=0
    extra:int=0
    @property
    def rows(self):return subset(self.q,self.k)
    @property
    def samples(self):return len(self.rows)*31
    @property
    def duration(self):return 4.*self.samples/961
    @property
    def center(self):return self.start+2+self.duration/2
    @property
    def pixels(self):return self.start+2+(np.arange(self.samples)+.5)*4/961
    @property
    def end(self):return self.start+4+self.duration+self.extra
    @property
    def release(self):return int(np.ceil(self.end+1-1e-10))

@dataclass(frozen=True)
class Path:
    warm:int
    seams:tuple
    price:int
    extra:int=0
    @property
    def width(self):return (self.price-104-(4+4*len(self.seams) if self.seams else 0))/128-.1375
    @property
    def time(self):return self.price+self.extra*len(self.seams)
    def visits(self):
        if not self.seams:return (Visit(self.warm),Visit(80))
        t=0.;ans=[Visit(self.warm)]
        for i,row in enumerate(self.seams):
            v=Visit(96+row*(self.width+.1375)+t,len(self.seams),i,self.extra)
            ans.append(v)
            t+=v.end-v.start
        return tuple(ans)
    def row_clock(self):
        # A zero-based row index marks the number of rows already complete.
        period=self.width+.1375
        rr=np.arange(128)
        starts=96+period*np.arange(128,dtype=float)
        for seam,v in zip(self.seams,self.visits()[1:]):
            assert abs(starts[seam]-v.start)<1e-7
            starts[seam:]+=v.end-v.start
        assert abs(starts[-1]+period+8-self.time)<1e-8
        return starts
    def timing(self):
        t=self.row_clock()[:,None]+self.width*(np.arange(128)+.5)[None,:]/128.
        assert t.min()>=96 and t.max()<self.time-8 and t.max()<=267
        return t
    def delay(self,event):
        return next((v.release for v in self.visits() if v.pixels[-1]>event),self.time-8)
    def check(self):
        v=self.visits();t=self.timing()
        assert v[0].release<=96 and self.warm in WARM
        assert self.width>=.98749 and self.time<=275
        if not self.seams:assert v[1].release<=96 and v[0].end<=v[1].start
        for i,w in enumerate(v):
            assert w.release>=w.end+1-1.e-8 and not ((t>=w.start)&(t<w.end)).any()
            if i:assert w.start>=v[i-1].end-1.e-9
        assert sorted(x for p in v[1:] for x in p.rows)==list(range(31))
        assert sum(w.samples for w in v)==1922
        return t
