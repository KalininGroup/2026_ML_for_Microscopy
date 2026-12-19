"""Relative-motion policy. No simulator state, truth, split or volume name."""
from collections import Counter
import numpy as np
from controller import ZERO,shift
from increment import cost
from policy import tune

def votes(candidate,pivot):
    def scales(x):
        return np.logaddexp(x[1:17:4],x[2:17:4])
    return int(np.sum(scales(candidate)>scales(pivot)))

def drive(first,acquire,net,cap,arm,info,rng=None):
    pos=ZERO
    rejected=None
    history=[(pos,first)]
    def buy(d):
        nonlocal pos
        assert len(history)<cap
        frame=acquire(d)
        pos=tuple(i+j for i,j in zip(pos,d))
        history.append((pos,frame))
        return frame
    tune(first,buy,cap,2,'net',net,'late',info)
    if arm=='late':return
    def target():
        best,feature=max(history,key=lambda item:item[1][0])
        last=history[-1][1]
        if best==pos or feature[0]<=last[0] or cost(pos,best,2)>cap-len(history):return
        if arm=='vote' and votes(feature,last)<3:return
        return best
    def retreat(q):
        info['override']=1
        for axis in range(3):
            while q[axis]!=pos[axis]:
                d=max(-2,min(q[axis]-pos[axis],2))
                info['return_cost']+=1
                buy(shift(ZERO,axis,d))
    if arm=='return_first':
        q=target()
        if q is not None:
            retreat(q)
            return
    pending=target() if arm=='protected' else None
    reserve=cost(pos,pending,2) if pending is not None else 0
    if arm!='readout' and not info['late_keep'] and len(history)+2+reserve<=cap:
        # Original late trial operates on an isolated copy. Recover the pre-trial observations.
        prior=dict(history[:info['late_at']]if info['late']else history)
        lo=shift(pos,0,-1);hi=shift(pos,0,1)
        if lo in prior and hi in prior:
            pivot=prior[pos]
            loss=[pivot[17]-prior[x][17]for x in (lo,hi)]
            d=2 if loss[1]<loss[0]else -2
            if arm=='reverse':d=-d
            if min(loss)>0 and 3*min(loss)<=max(loss)and shift(pos,0,d)not in prior:
                info['probe']=1
                trial=buy((d,0,0))
                if trial[17]>pivot[17] and trial[0]>pivot[0]:info['keep']=1
                else:
                    rejected=pos
                    buy((-d,0,0))
    if arm=='focus2':return
    q=target()
    if q is not None:
        if arm=='random':
            charge=cost(pos,q,2)
            choices=[p for p in dict(history)if cost(pos,p,2)==charge]
            assert q in choices
            info['choice']=int(len(choices)>1)
            q=rng.choice(choices)
        info['reconsider']=int(q==rejected)
        retreat(q)

