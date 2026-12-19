"""Decisions only. The deployment inputs are on a public thermal network."""
from dataclasses import dataclass
import numpy as np
import simple19 as basic,lag19 as joint,controller18 as old,kernel18,subset19,eight19

@dataclass
class Setup:
    prev:object
    full:object
    simple:object
    @property
    def m(self):return self.prev.model

def prepare(m):
    return Setup(old.prepare(m),joint.prepare(m),basic.prepare(m))

def scheduled(S,p,raw,b,e,command,last):
    # The caller supplies the compact data and the corresponding cold references.
    result={}
    for name,(ix,x,base)in raw.items():
        if name=='older_east':
            guard,_,bad=subset19.predict(S.prev.lag,subset19.schedule(S.prev.lag,p),ix,x,base,e,last=last)
        else:
            guard,bad=eight19.predict(S.full,p,ix,x,base,e,last=last)
        result[name]=np.where(bad,np.inf,np.minimum(command,guard))
    return result

def full(S,p,y,b,e):
    """A prefix of length H+W+1 contains all four readings through waiting tick W."""
    H=int(p[-1,0])
    original,conf=old.bounds(S.prev,p,y[H:],b,e)
    simple=basic.predict(S.simple,p,y,b,e,details=True)
    new=joint.predict(S.full,p,y,b,e,details=True)
    prior=np.minimum.reduce([original['combined'],simple['command'],simple['envelope'],
         simple['ratio'],simple['root_box'],simple['single']])
    old_conf=conf|simple['conflict']
    control=np.where(old_conf,np.inf,prior)
    invalid=old_conf|new['conflict']
    result=dict(command=simple['command'],before=original['combined'],absolute=simple['envelope'],
      ratios=simple['ratio'],root=simple['root_box'],single=simple['single'],control=control,
      direct=new['guard'],complete=np.where(invalid,np.inf,np.minimum(prior,new['guard'])))
    return result,invalid
def packets(p,y,b):
    H=int(p[-1,0])
    sets={'east':(1,3),'northeast':(3,),'four_sparse':(0,1,2,3),'older_east':(1,3)}
    result={}
    for name,ix in sets.items():
        ticks=eight19.epochs(p)if name!='older_east'else H+np.array(subset19.AGES)
        ticks=ticks[ticks<len(y)]
        result[name]=(ix,y[np.ix_(ticks,ix)].copy(),b[list(ix)].copy())
    return result
def charge(name,w,p):
    H=int(p[-1,0]);w=min(w,1800)
    if name=='command':return 0
    if name=='older_east':return 2*(1+sum(x<=w for x in subset19.AGES))
    if name in ('east','northeast','four_sparse'):
        return {'east':2,'northeast':1,'four_sparse':4}[name]*(1+int((eight19.epochs(p)<=H+w).sum()))
    return 4*(1+H+w)
