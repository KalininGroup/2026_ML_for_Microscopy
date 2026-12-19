"""The 25 public-grid comparators. Each input iterator is consumed only up to its own stop."""
import numpy as np
from .. import starter
from . import rules,measure
from .controller import harmonic
FIXED=tuple(k+str(n) for k in ('arithmetic','pooled','weighted') for n in (4,8,16))
FROZEN=('wait','compact','projection','generous','quadratic','guarded','rescue','rescue_bright','boost','capacity','union')
P='projection48'
ARMS=FIXED+('starter',)+FROZEN+('wait48',P,'static48','pooled48')
assert len(ARMS)==25 and len(set(ARMS))==25

def serial(history,arm,models,cuts):
    """Stop-time parity and timing. Can only request the next pair."""
    if arm in FROZEN:return rules.serial(history,arm,models,cuts)
    it=iter(history);stack=[];amp=np.zeros(2);noise=np.zeros(2)
    if arm.startswith('arithmetic') or arm=='starter':
        vals=[];visibility=[]
        for n in range(1,17):
            obs=starter.reconstruct(*next(it));vals.append(obs.phase);visibility.append(obs.visibility)
            if n not in (4,8,16) or (arm!='starter' and arm!='arithmetic'+str(n)):continue
            q=starter.estimate(vals,visibility)
            if arm!='starter' or n==16 or q['decision']!='acquire_more':
                return n,arm!='starter' or q['decision']=='accept',np.mean(vals,axis=0)
    if arm.startswith('pooled') and arm!='pooled48':
        n=int(arm[6:]);total=np.zeros((2,128,128))
        for _ in range(n):total+=next(it)
        return n,True,starter.reconstruct(*total).phase
    wave=np.zeros((2,128,128),complex);total=np.zeros((2,128,128))
    for n in range(1,17):
        pair=next(it)
        if arm=='pooled48':total+=pair
        row,w=measure.observe(pair);wave+=w;stack.append(row)
        if arm.startswith('weighted'):
            if n==int(arm[8:]):return n,True,measure.image(wave)
            continue
        h,c=row[:2],row[2:];weight=np.clip(np.sqrt(h/c),.002,.65)
        amp+=weight*np.sqrt(h*c);noise+=weight*weight*c
        if n not in (4,8,16):continue
        info=harmonic(amp**2/np.maximum(noise,1.e-14))
        ok=bool(info>=48);stop=ok or n==16
        if not stop and arm!='wait48':
            x=np.stack(stack);peak=x[:,:2].max(0)
            eligible=(arm=='static48' or np.min(np.sqrt(x[:,:2]/x[:,2:]))>=.12)
            stop=eligible and harmonic(x[:,:2].sum(0)+(16-n)*peak)<48
        if stop:
            return n,ok,starter.reconstruct(*total).phase if arm=='pooled48' else measure.image(wave)
    raise ValueError(arm)
