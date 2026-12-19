"""Sparse-camera features. Units mm. Physical center at interpixel boundary."""
from pathlib import Path
import json, numpy as np
from .inspect_frames import frames,stats

def bragg(z,w):
    # Four symmetric satellites and central unscattered beam. Radial two-means,
    # followed by a circular 4-fold orientation. Never infer spot spacing from dose.
    r=abs(z)
    if not len(r) or r.max()==0:return None
    t=.50*r.max()
    for _ in range(8):
        sel=r>t
        if not sel.any() or sel.all():return None
        t=.5*(np.average(r[sel],weights=w[sel])+np.average(r[~sel],weights=w[~sel]))
    if not .18<w[sel].sum()/w.sum()<.32:return None
    outer=z[sel];wo=w[sel]
    th=.25*np.angle(np.sum((outer/abs(outer))**4*wo))
    bins=np.round((np.angle(outer)-th)*2/np.pi).astype(int)%4
    obs=[];width=[];n=[]
    for j in range(4):
        mask=bins==j
        if wo[mask].sum()<.12*wo.sum():return None
        a,b=stats(outer[mask],wo[mask])
        obs.append(a*1j**(-j));width.append(b);n.append(wo[mask].sum())
    center=np.mean(obs);rr=np.mean(width)
    if rr>.34*abs(center):return None
    se=max(rr/(2*np.sqrt(wo.sum())),np.std(obs)/3.)
    return center,rr,se,wo.sum()

def extract(path):
    data=[]
    for q,z,w in frames(path):
        q=q.copy()
        if q['tag'] in ('dose','source_dose','source_dose2','h_reference','h_echo'):continue
        if w.sum()<200:continue
        pitch=q['px']*1.e3
        if q['specimen']:
            ans=bragg(z,w)
            if ans is None:continue
            m,r,err,n=ans
            err=np.hypot(err,.00055+.00055*abs(m))
            if r<1.3*pitch:err=np.hypot(err,pitch*.24)
            er=999.
        else:
            if max(abs(z.real).max(),abs(z.imag).max())>=28.672-pitch or w.sum()<.965*q['electrons']:continue
            m,r=stats(z,w)
            n=w.sum()
            if abs(n-int(q['electrons']))>.01 and n>8200:
                # Direct ray fallback scales a capped sample. Conservative variance.
                n=1./(1./8192.+1./n)
            r=np.sqrt(max(0.,r*r-pitch**2/3.))
            s0=max(.2,r/pitch)
            quant=.038*pitch/s0**1.5
            if r<1.2*pitch:quant=max(quant,.09*pitch)
            if r<.6*pitch:quant=.34*pitch
            err=np.sqrt((r*r/4+pitch**2/12)/n+quant**2+(.000055+abs(m)*.00011)**2)
            er=np.sqrt((.32*r)**2/n+(1.7*quant)**2+(.00014+.0015*r)**2)
            if r<1.2*pitch:er=max(er,.5*pitch)
        q.update(x=float(m.real),y=float(m.imag),radius=float(r),err=float(err),er=float(er),eff=float(n))
        data.append(q)
    return data
