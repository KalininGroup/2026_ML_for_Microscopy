"""Practice-only public camera L3. Always start with a fresh nominal simulator."""
import json,sys,os,math,time
from pathlib import Path
import numpy as np
BASE=Path(__file__).resolve().parent
sys.path.insert(0,str(BASE/"l2"))
from acquire import commands,vector,counts
from design import lens,coils,nom

def schedule():
    direct=commands("L2")
    first=[(i,b,d,amp,c2,False) for i,b,d,amp,c2 in direct]
    first.extend((i,.21,0,0,1.,True) for i in range(3,7))
    ops=[]
    for i0,sgn in ((0,1),(4,-1)):
        for j in range(i0,38):
            i,b,d,a,t,br=first[j]
            ops.append(dict(kind="paired",j=j,sign=sgn,i=i,b=b,d=d,a=a,br=br,c1=1.,c2=t,s1=1,s2=1))
    def extra(c1,c2,s1=1,s2=1,g=0):
        ops.append(dict(kind="source",j=len(ops),sign=0,i=-1,b=0.,d=-1,a=g,br=False,c1=c1,c2=c2,s1=s1,s2=s2))
    for z in (.70,.85,1.,1.16,1.30):
        for t in (.45,1.,1.55,1.88):extra(z,t)
    for z,t in ((.85,1.55),(1.,1.),(1.16,1.)):
        extra(z,t,-1,1)
        extra(z,t,1,-1)
    for z,t in ((.85,1.),(1.,1.),(1.,1.88),(1.16,1.)):extra(z,t,g=3)
    return ops

def summary(frame,br):
    z,w=counts(frame)
    metadata={k:float(v) for k,v in frame.items() if k!='image' and isinstance(v,(float,int,np.number))}
    result=dict(meta=metadata,pixels=len(w),intensity=float(w.sum()))
    if not len(w):return result
    c=w@z/w.sum()
    result.update(x=float(c.real),y=float(c.imag),r=float(np.sqrt(w@abs(z-c)**2/w.sum())))
    if br:result["det"]=vector(frame)
    return result

def capture(camera,ops,on_record):
    if camera.nominal()!=nom:raise ValueError("unsupported public design")
    src={}
    spec=None
    start=camera.state()["acquisitions"]
    if start!=0:raise ValueError("use a fresh simulator")
    for name in lens:camera.set_lens(name,0.)
    def approach(name,v,direction):
        if not 0<v<2:raise ValueError((name,v))
        step=min(.02,v/2,(2-v)/2)
        camera.set_lens(name,float(v-step*direction))
        camera.set_lens(name,float(v))
    for n,q in enumerate(ops):
        i,b,d,a=q["i"],q["b"],q["d"],q["a"]
        if spec!=q["br"]:camera.set_specimen(q["br"]);spec=q["br"]
        for k in [1,2]:
            t,s=q[f"c{k}"],q[f"s{k}"]
            if src.get(k)!=(t,s):
                approach(f"c{k}_lens",t,s)
                src[k]=(t,s)
        if i>=0:approach(lens[i],b/nom[lens[i]]["peak_field_T_at_1"],q["sign"])
        coil=coils[d] if d>=0 else "gun_deflector"
        if a:camera.set_deflector(coil,float(a),0.)
        shot=camera.acquire(exposure_s=.00013,binning=4)
        on_record(n,dict(control=q,**summary(shot,q["br"])))
        if a:camera.set_deflector(coil,0.,0.)
        if i>=0:camera.set_lens(lens[i],0.)
    if camera.state()["acquisitions"]-start!=len(ops):raise ValueError("count mismatch")

