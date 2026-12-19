"""One assigned HTTP client. No model or inference code has access to this handle."""
import json
import math
import numbers
import os
from pathlib import Path
import stat
import tempfile
import time

import numpy as np
from .protocol import PARAMS, prior, prior_sigma, L, D, design, current_design, LENSES, EXPOSURE, BINNING


class Stop(Exception):
    """A planned stop retaining the last completed checkpoint."""


def require(condition, reason):
    if not condition:
        raise ValueError(reason)


def number(x):
    return isinstance(x,numbers.Real) and not isinstance(x,(bool,np.bool_)) and math.isfinite(x)


def cost(exposure,binning):
    return max(1,math.floor(exposure/5.0+1.e-9))/math.sqrt(binning)


def validate(est,nominal):
    require({(n,k) for n in est for k in est[n]}==set(PARAMS) and
            set(est)=={n for n,k in PARAMS}, "incomplete L3 schema")
    rows={}
    labels={}
    for n,k in PARAMS:
        pair=est[n][k]
        require(len(pair)==2 and all(number(v) for v in pair) and pair[1]>0,
                "invalid estimate or uncertainty")
        rows.setdefault(n,{})[k]=list(map(float,pair))
        ratio=pair[1]/prior_sigma(k,nominal[n])
        labels[n+"."+k]="well" if ratio<.1 else "coarse" if ratio<.5 else "not"
    return rows,labels


class Session:
    def __init__(self,device,args):
        self.device,self.args=device,args
        self.origin=time.monotonic()
        self.n,self.fae=0,0.
        self.stage="none"
        self.identity=None
        self.uncertain=False
        info=device.info()
        self.deadline=self.origin+5400.
        self.limit=3000.
        self.refresh(info)
        require(self.limit>=sum(cost(1.,q["bin"]) for q in design()),"budget below full core")
        self.nom=device.nominal()
        schema=device.hidden_parameters()
        keys=[(n,k) for n,ks in schema.items() for k in ks]
        require(len(keys)==52 and set(keys)==set(PARAMS),"L3 parameter contract changed")
        mu,sd,_=prior(self.nom)
        init={}
        for j,(n,k) in enumerate(PARAMS):
            init.setdefault(n,{})[k]=[mu[j],sd[j]]
        self.commit(init,"prior")

    def remaining(self):
        return self.deadline-time.monotonic()

    def verify(self,receipt):
        require(receipt["level"]=="L3" and type(receipt["seed"]) is int and
                receipt["seed"]==self.args.seed,"assignment mismatch")
        require(type(receipt["acquisitions"]) is int and receipt["acquisitions"]==self.n and
                number(receipt["budget_used"]) and abs(receipt["budget_used"]-self.fae)<5.1e-7,
                "inconsistent charged total")

    def refresh(self,info):
        self.verify(info)
        ttl=info.get("time_limit_s")
        if ttl is None:
            ttl=5400.
        elapsed=info["elapsed_s"]
        require(number(elapsed) and elapsed>=0 and number(ttl) and ttl>0,"bad timing")
        # Elapsed is rounded to tenths. Keep the earlier of both conservative clocks.
        self.deadline=min(self.deadline,time.monotonic()+min(ttl,5400.)-elapsed-.15)
        budget=info.get("budget")
        if budget is not None:
            require(number(budget) and budget>=0,"bad budget")
            self.limit=min(self.limit,budget)
        require(self.fae<=self.limit+1.e-9,"budget exceeded")

    def guard(self,margin=125.):
        if self.remaining()<=margin:
            raise Stop("reserved time to close output and exit")

    def checkpoint(self):
        dest=self.args.out
        payload=dict(level="L3",team=self.args.team,seed=self.args.seed,images=self.n,
                     acquisitions=round(self.fae,3),seconds=round(time.monotonic()-self.origin,1),
                     estimates=self.est,identifiability=self.labels)
        raw=(json.dumps(payload,allow_nan=False,separators=(",",":"))+"\n").encode()
        name=None
        try:
            with tempfile.NamedTemporaryFile(dir=dest.parent,prefix=".optical-",delete=False) as f:
                name=Path(f.name)
                f.write(raw)
                f.flush()
                os.fsync(f.fileno())
                s=os.fstat(f.fileno())
                current=(s.st_dev,s.st_ino)
            if self.identity is None:
                # Exclusive even if another file appeared during initialization.
                os.link(name,dest)
            else:
                previous=dest.lstat()
                require(stat.S_ISREG(previous.st_mode) and
                        (previous.st_dev,previous.st_ino)==self.identity,"output no longer owned")
                os.replace(name,dest)
                name=None
            self.identity=current
        finally:
            if name is not None:
                name.unlink(missing_ok=True)

    def commit(self,est,stage):
        rows,labels=validate(est,self.nom)
        self.est,self.labels,self.stage=rows,labels,stage
        self.checkpoint()
        self.progress("checkpoint")

    def progress(self,event,**kw):
        print(json.dumps(dict(event=event,stage=self.stage,images=self.n,
                         fae=round(self.fae,6),elapsed=round(time.monotonic()-self.origin,3),
                         remaining=round(self.remaining(),3),**kw),allow_nan=False),flush=True)

    def action(self,method,*args):
        self.guard()
        if method=="lens":
            x=self.device.set_lens(*args)
            require(number(x) and x==args[1],"lens command not applied")
        elif method=="deflector":
            x=self.device.set_deflector(*args)
            require(list(x)==list(args[1:]),"coil command not applied")
        elif method=="specimen":
            require(self.device.set_specimen(*args) is args[0],"specimen command not applied")
        elif method=="reset":
            self.device.reset()
        else:
            raise ValueError("unplanned command")

    def pose(self,lens,dip,sample):
        self.guard()
        st=self.device.state()
        self.verify(st)
        require(st["specimen_in"] is sample and st["ht_offset_V"]==0. and
                st["lens"]==dict(zip(L,lens,strict=True)) and
                st["deflector"]==dict(zip(D,dip,strict=True)),"pose readback mismatch")

    def read(self,exposure,binning,lens,dip,sample):
        self.pose(lens,dip,sample)
        self.guard()
        charge=cost(exposure,binning)
        require(0<exposure<=1. and binning in (1,2,4,8,16) and
                charge+self.fae<=self.limit+1.e-9,"ineligible read")
        self.uncertain=True
        self.pending=charge
        m=self.device.acquire(exposure_s=float(exposure),binning=int(binning))
        require(number(m["cost"]) and abs(m["cost"]-charge)<1.e-12 and
                number(m["budget_used"]) and abs(m["budget_used"]-(self.fae+charge))<5.1e-7,
                "receipt failed")
        self.n+=1
        self.fae+=charge
        self.uncertain=False
        # Refresh charges even for a subsequent support or inference refusal.
        self.checkpoint()
        self.pose(lens,dip,sample)
        frame=m["image"]
        require(type(frame) is np.ndarray and frame.dtype==np.dtype("<u4") and
                frame.shape==(4096//binning,)*2 and m["binning"]==binning and
                math.isclose(m["pixel_size_m"],14e-6*binning,rel_tol=1e-12) and
                math.isclose(m["exposure_s"],exposure,rel_tol=1e-12),"detector convention changed")
        require(all(number(m[k]) and m[k]>0. for k in ("electrons","beam_current_A")),
                "nonpositive monitor")
        if self.n in (1,10,289,357) or self.n%50==0:
            self.progress("read")
        return m

    def reconcile(self):
        # A possibly charged image must never be retried.
        if self.remaining()<45.:
            return False
        info=self.device.info()
        if self.uncertain and info["acquisitions"]==self.n+1:
            require(info["seed"]==self.args.seed and info["level"]=="L3" and
                    abs(info["budget_used"]-(self.fae+self.pending))<5.1e-7,
                    "ambiguous charge")
            self.n+=1
            self.fae+=self.pending
        self.refresh(info)
        self.uncertain=False
        return True


def record(s,early=True):
    from .features import observe, first_angles, edge_summary
    s.action("reset")
    cmd=[1.]*len(L)
    branch=[0]*len(L)
    dip=[[0.,0.] for _ in D]
    sample=True
    full,rows,edges=[],[],[]
    current=dose=None

    def move(i,v):
        s.action("lens",L[i],v)
        if cmd[i]!=v:
            branch[i]=1 if v>cmd[i] else -1
        cmd[i]=v

    for i,q in enumerate(design(),1):
        for j,(x,sign) in enumerate(zip(q["lens"],q["branch"])):
            if cmd[j]==x and branch[j]==sign:
                continue
            if (x-cmd[j])*sign<=0.:
                move(j,x-sign*min(.05,(x if sign==1 else 2.-x)/2.))
            move(j,x)
        require(branch==q["branch"],"lens history mismatch")
        for j,xy in enumerate(q["dipole"]):
            if xy!=dip[j]:
                s.action("deflector",D[j],*xy)
                dip[j]=xy
        if sample!=q["specimen"]:
            s.action("specimen",q["specimen"])
            sample=q["specimen"]
        amp=current if q["tag"] in ("width","width2","width2_echo") else dose
        ex=q["ex"] or min(1.,q["k"]*1.e3*1.602176634e-19/amp)
        shot=s.read(ex,q["bin"],cmd,dip,sample)
        current=float(shot["beam_current_A"])
        if i==1:
            dose=current
        q["i"]=i
        row,edge=observe(q,shot)
        del shot
        full.append(q)
        if row is not None:
            rows.append(row)
        if edge is not None:
            edges.append(edge)
        if early and i==10:
            first,k=first_angles(rows,s.est)
            if k:
                s.commit(first,"direct-"+str(k))
    require(len(full)==289,"incomplete V3K schedule")
    s.progress("features",accepted=len(rows),edge_frames=len(edges))
    return full,rows,edge_summary(edges)


def currents(s):
    design68=current_design()
    measured=[]
    for st in design68:
        s.action("reset")
        for name,v,d in zip(LENSES,st[:3],st[3:],strict=True):
            s.action("lens",name,max(v-.05,0.) if d>0 else min(v+.05,2.))
            s.action("lens",name,v)
        shot=s.read(EXPOSURE,BINNING,list(st[:3])+[1.]*6,[[0.,0.] for _ in D],True)
        measured.append(float(shot["beam_current_A"]))
        del shot
    require(len(measured)==68,"incomplete current design")
    return dict(design=design68,log_ratio=np.log(np.array(measured)/1.e-9).tolist())
