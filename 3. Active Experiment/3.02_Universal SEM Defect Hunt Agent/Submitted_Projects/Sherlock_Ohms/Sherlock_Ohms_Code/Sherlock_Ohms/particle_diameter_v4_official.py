# SPDX-License-Identifier: CECILL-B
"""Particle diameter v4. Official edition. Use --preflight before --official --fine --submit.
Manual meter centering and particle checks adapted from examples/05_align_column.py
and 04_solve_find_particle.py. The retry helper is adapted
from the organizers' semtwin-hackathon/examples/04_solve_find_particle.py
(Diogo Aguiam and Joana Santos).
"""

from getpass import getpass
from datetime import datetime
import os
from pathlib import Path
import time
import httpx

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import argparse
import csv

import json
from scipy import ndimage as ndi


DEFAULT_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
def make_client():
    from semtwin import Client, TwinError
    class PatientClient(Client):
        """Give the server time to recover from a temporary refusal."""
    
        def request(self, method, path, **kwargs):
            for attempt in range(4):
                if getattr(self,"answer_in_progress",False):
                    return super().request(method,path,**kwargs)
                try:
                    return super().request(method, path, **kwargs)
                except httpx.TransportError as error:
                    # Uncertain writes, including submission, must never be repeated.
                    is_wait = method.upper()=="POST" and path.rstrip("/").endswith("/wait")
                    safe = method.upper() in ("GET","HEAD") or is_wait
                    if "submit" in path or not safe or attempt>=2:
                        raise
                    delay=3*(attempt+1)
                    print(f"{type(error).__name__} on {method} {path.split('/')[-1]}. Retrying in {delay}s.")
                    if is_wait:
                        print("The previous short wait may already have advanced simulated time.")
                    time.sleep(delay)
                except TwinError as error:
                    if "submit" in path or getattr(self,"starting",False): raise
                    retryable = error.status == 503 or (
                        error.status == 429 and error.retry_after
                    )
                    if not retryable or attempt == 3:
                        raise
                    delay = error.retry_after or 5
                    print(f"Server returned {error.code}. Retrying in {delay} s.")
                    time.sleep(delay)
    
    return PatientClient(DEFAULT_URL,os.getenv("SEMTWIN_KEY") or getpass("API key: ").strip(),timeout=240)


from matplotlib.patches import Circle


def rim_score(im,hit,sign):
    """Measure edge slope in angular sectors. Penalize blur in the weaker directions."""
    _,x,y,d,_=hit
    a=np.arange(144)[:,None]*(2*np.pi/144)
    r=np.arange(0,.88*d,.5)[None,:]
    p=ndi.map_coordinates(im.astype(float,copy=False),[y+np.sin(a)*r,x+np.cos(a)*r],order=1)*sign
    p=ndi.gaussian_filter1d(p.reshape(24,6,-1).mean(axis=1),2.4,axis=1)
    contrast=np.median(p[:,r[0]<.2*d])-np.median(p[:,r[0]>.75*d])
    if contrast<=0:return 0.
    slopes=-np.gradient(p,.5,axis=1)[:,(r[0]>.25*d)&(r[0]<.73*d)]
    return float(np.percentile(slopes.max(axis=1),35)/contrast)


def edge_ratio(im,hit,sign):
    """Adapt example 04's 75/25 connected-area test to either polarity."""
    a=ndi.uniform_filter(np.asarray(im,dtype=float)*sign,3)
    y,x=round(hit[2]),round(hit[1])
    h,w=a.shape
    r=max(60,round(.75*hit[3]))
    if min(y,x,h-y,w-x)<r:return 0.
    win=a[y-r:y+r,x-r:x+r]
    bg,hi=np.median(a),np.percentile(win,99.5)
    if hi<=bg:return 0.
    iy,ix=np.unravel_index(win.argmax(),win.shape)
    if np.hypot(iy-r,ix-r)>.6*hit[3]:return 0.
    areas=[]
    for f in (.25,.75):
        labels,_=ndi.label(a>bg+f*(hi-bg))
        idx=labels[y-r+iy,x-r+ix]
        if not idx:return 0.
        areas.append(np.count_nonzero(labels==idx))
    return float(np.sqrt(areas[1]/areas[0]))


def recover_focus(first,second,start,step_um,measure,clip):
    """Combine overlapping sweeps. Limit recovery to six additional measurements."""
    history={}
    def add(v,q):
        history.setdefault(round(float(v),12),[]).append(float(q))
    for grid in (first,second):
        for v,q in grid.items():add(v,q)
    def choose():
        scores={v:float(np.median(q)) for v,q in history.items()}
        peak=max(scores.values())
        if peak<=0:return None,None
        interior=[v for v,q in scores.items() if min(scores)<v<max(scores) and q>=.965*peak]
        if interior:
            return max(interior,key=lambda v:(scores[v],-abs(v-start))),True
        return max(scores,key=scores.get),False
    for _ in range(4):
        v,inside=choose()
        if v is None:return None
        if inside:break
        direction=1 if v==max(history) else -1
        new=round(clip(v+direction*step_um*1e-6),12)
        if new in history:return None
        add(new,measure(new))
    v,inside=choose()
    if not inside:return None
    # Recheck the actual winning focus so one anomalous image cannot decide.
    original=float(np.median(history[v]))
    q1,q2=measure(v),measure(v)
    if min(q1,q2)<.8*original:return None
    add(v,q1);add(v,q2)
    peak=max(float(np.median(q)) for q in history.values())
    return v if np.median(history[v])>=.965*peak else None


def stage(im,ro,u,v):
    # Stage translation convention from organizer example 04 after rotation reset.
    return (float(ro["stage"]["x"]-(u-im.shape[1]/2)*ro["pixel"]),
            float(ro["stage"]["y"]-(v-im.shape[0]/2)*ro["pixel"]))


def search(im):
    """Compare compact peaks with their local background at several scales."""
    a=im.astype(float)
    h,w=a.shape
    peaks=[]
    theta=np.arange(24)*np.pi/12
    for r in (1.6,2.6,4,6,9,13):
        smooth=ndi.gaussian_filter(a,.56*r)
        diff=smooth-ndi.gaussian_filter(a,1.9*r)
        diff-=np.median(diff,axis=1)[:,None]
        noise=max(1.,np.median(abs(diff))*1.4826)
        z=abs(diff)/noise
        yy,xx=np.where((z>4.3)&(z==ndi.maximum_filter(z,2*int(r)+3)))
        for i in np.argsort(z[yy,xx])[::-1][:60]:
            y,x=int(yy[i]),int(xx[i])
            if min(x,y,w-x,h-y)<2.6*r:continue
            sign=1 if diff[y,x]>0 else -1
            ring=ndi.map_coordinates(smooth,[y+2.15*r*np.sin(theta),x+2.15*r*np.cos(theta)],order=1)
            contrast=sign*(smooth[y,x]-ring)
            med=np.median(contrast)
            if med<3*noise:continue
            isolation=float(np.mean(contrast>.55*med))
            if isolation<.75:continue
            score=float(min(z[y,x],35)*isolation**3*np.sqrt(r))
            # Reject elongated lines and crosshairs using a sharper local patch.
            R=int(np.ceil(2*r))
            patch=a[y-R:y+R+1,x-R:x+R+1]
            patch=ndi.gaussian_filter(patch,max(.75,r*.13))
            obj=sign*(patch-np.median(ring))
            top=np.percentile(obj,98)
            mask=obj>max(.42*top,.45*med)
            groups,_=ndi.label(mask)
            ids=groups[R-1:R+2,R-1:R+2]
            ids=ids[ids>0]
            if len(ids)==0:continue
            ry,rx=np.where(groups==np.bincount(ids).argmax())
            if len(rx)<5:continue
            dx,dy=np.ptp(rx)+1,np.ptp(ry)+1
            fill=len(rx)/(dx*dy)
            if max(dx,dy)>2*min(dx,dy) or fill<.43:continue
            score*=min(1.,fill/.68)*min(dx,dy)/max(dx,dy)
            peaks.append((score,x,y,2*r,sign))
    out=[]
    for p in sorted(peaks,reverse=True):
        if all(np.hypot(p[1]-q[1],p[2]-q[2])>.8*max(q[3],p[3]) for q in out):
            out.append(p)
        if len(out)>=16:break
    return out


def refine(im,expected,sign,strict=False):
    """Test a connected feature at several contrast levels in the central window."""
    H,W=im.shape
    half=min(H//2-1,W//2-1,max(72,int(2.3*expected)))
    y0,x0=H//2-half,W//2-half
    a=sign*im[y0:y0+2*half,x0:x0+2*half].astype(float)
    a=ndi.gaussian_filter(a,max(1.4,min(3.5,expected*.035)))
    y,x=np.ogrid[:2*half,:2*half]
    dist=np.hypot(y-half,x-half)
    bg=a[dist>1.3*half/2]
    baseline=np.median(bg)
    noise=max(1.,1.4826*np.median(abs(bg-baseline)))
    z=(a-baseline)/noise
    near=dist<max(18,.85*expected)
    peak=np.percentile(z[near],98.5)
    if peak<4:return None
    labels,count=ndi.label(z>max(2.5,.47*peak))
    found=[]
    for j,(ys,xs) in enumerate(ndi.find_objects(labels),1):
        dy,dx=ys.stop-ys.start,xs.stop-xs.start
        if min(dx,dy)<6 or max(dx,dy)>2.1*min(dx,dy):continue
        if min(xs.start,ys.start,2*half-xs.stop,2*half-ys.stop)<3:continue
        mask=labels[ys,xs]==j
        area=mask.sum()
        fill=area/(dx*dy)
        diameter=2*np.sqrt(area/np.pi)
        if not .36*expected<diameter<2.15*expected or fill<.44:continue
        ry,rx=np.nonzero(mask)
        if strict:
            # Compare the measured mask with an equal-area disk, independent of rotation.
            inside=(rx-rx.mean())**2+(ry-ry.mean())**2 <= area/np.pi
            overlap=float(inside.mean())
            if fill>.91 or min(dx,dy)/max(dx,dy)<.72 or overlap<.87:continue
        cy,cx=ry.mean()+ys.start,rx.mean()+xs.start
        off=np.hypot(cx-half,cy-half)
        if off>max(16,.65*expected):continue
        # Long edges and hollow rings are poor matches for a solid particle.
        core=z[np.hypot(x-cx,y-cy)<.22*diameter]
        if np.median(core)<.50*peak:continue
        around=z[np.logical_and(np.hypot(x-cx,y-cy)>.78*diameter,
                                np.hypot(x-cx,y-cy)<1.15*diameter)]
        if len(around)<8 or np.mean(around>.45*peak)>.22:continue
        # Compare diameters at two intensity levels, excluding disconnected speckles.
        sizes=[]
        for level in (.30,.70):
            seg,_=ndi.label(z>max(1.8,level*peak))
            ids=seg[ys,xs][mask]
            ids=ids[ids>0]
            if not len(ids):break
            sizes.append(np.sum(seg==np.bincount(ids).argmax()))
        if len(sizes)!=2:continue
        sharp=float(np.sqrt(sizes[1]/sizes[0]))
        score=float(min(peak,22)*sharp*min(dx,dy)/max(dx,dy)*min(1,fill/.7)/(1+off/expected))
        found.append((score,float(cx+x0),float(cy+y0),float(diameter),sharp))
    return max(found,default=None)


def track(im,expected,sign,anchor=None):
    """Search near the tracked disk in original pixel coordinates, with no resampling."""
    H,W=im.shape
    if anchor is None:anchor=(W//2,H//2)
    x,y=map(lambda t:int(round(t)),anchor)
    radius=int(max(24,1.55*expected if anchor==(W//2,H//2) else .85*expected))
    x0,x1=max(0,x-radius),min(W,x+radius+1)
    y0,y1=max(0,y-radius),min(H,y+radius+1)
    roi=sign*im[y0:y1,x0:x1].astype(float)
    if min(roi.shape)<expected:return None
    a=ndi.gaussian_filter(roi,max(2.,.14*expected))
    iy,ix=np.unravel_index(np.argmax(a),a.shape)
    px,py=ix+x0,iy+y0
    half=int(min(px,py,W-px,H-py,2.4*expected+15))
    if half<1.22*expected:return None
    hit=refine(im[py-half:py+half,px-half:px+half],expected,sign)
    if not hit:return None
    q,u,v,d,e=hit
    u+=px-half
    v+=py-half
    if np.hypot(u-x,v-y)>radius or abs(d/expected-1)>.35:return None
    return q,u,v,d,e


def clear_leader(ranked,hit,pixel):
    # Do not shortcut close calls, low contrast detections or large pads.
    if not hit or not ranked:return False
    score,u,v,d,sharp=hit
    return bool(score>=12 and sharp>=.70 and 3e-6<=d*pixel<=14e-6
                and (len(ranked)==1 or ranked[0][0]>=1.22*ranked[1][0]))

def candidate_score(diameter,q):
    # Cap the size bonus. A large pad must not overwhelm the shape evidence.
    return float(q*np.sqrt(min(12.,diameter*1e6)))

def display(ax,im,title,boxes):
    low,high=np.percentile(im,[1,99.9])
    ax.imshow(im,cmap="gray",vmin=low,vmax=high)
    for label,x,y,d in boxes:
        ax.add_patch(Circle((x,y),max(12,.63*d),ec="orange",fill=False,lw=1.4))
        ax.text(x+10,y-10,str(label),color="yellow",backgroundcolor="black",fontsize=8)
    ax.set_title(title)
    ax.axis("off")


class Timing:
    def __init__(self,folder,args):
        self.plots=[]
        self.path=folder/"timing.json"
        self.start=time.perf_counter()
        self.data=dict(mode="official", frames=0,
                       writes_estimate=0, milestones=[], submission_sent=False)

        self.flush()

    def render(self):
        while self.plots:
            draw=self.plots.pop(0)
            try:
                draw()
            except Exception as exc:
                print("Plot unavailable:",exc)
            finally:
                plt.close("all")

    def flush(self):
        self.data["local_elapsed_s"]=round(time.perf_counter()-self.start,3)
        self.path.write_text(json.dumps(self.data,indent=2),encoding="utf8")

    def mark(self,label,ro=None):
        elapsed=round(time.perf_counter()-self.start,3)
        if ro is not None:
            self.data["last_instrument_t_s"]=ro.get("t")
        self.data["milestones"].append(dict(step=label,local_s=elapsed,instrument_t_s=self.data.get("last_instrument_t_s")))
        self.flush()
        print(f"[{elapsed:.1f} s elapsed] {label}",flush=True)

    def budget(self,s,label):
        run=s.state().get("run") or {}
        record={k:run.get(k) for k in ("time_used","actions_used","attempts_used")}
        self.data[label]=record
        self.flush()
        t,a,n=record.values()
        print(f"{label}: server time_used={t} s, actions={a}, attempts={n}")
        return record


class OfficialLimits:
    """One answer, no automatic restart. Reconcile conservative local estimates with server counters."""
    def __init__(self, session):
        self.s=session
        self.sent=False
        self.reconcile()
    def __getattr__(self,name):
        return getattr(self.s,name)
    def reconcile(self):
        state=self.s.state()
        r=state.get("run") or {}
        for k in ("actions_used","time_used","attempts_used"):
            if not isinstance(r.get(k),(float,int)) or not np.isfinite(r[k]) or r[k]<0:
                raise RuntimeError("Missing or invalid server budget: "+k)
        if r["attempts_used"]>=1 or r["actions_used"]>=150 or r["time_used"]>=600:
            raise RuntimeError("Official budget or answer exhausted.")
        self.actions=r["actions_used"]
        self.seconds=r["time_used"]
        self.clock=time.monotonic()
        return state
    def state(self):
        return self.s.state() if self.sent else self.reconcile()
    def guard(self,n):
        if self.sent: raise RuntimeError("Answer already attempted.")
        if self.actions+n>149 or self.seconds+time.monotonic()-self.clock>=590:
            self.reconcile()
        if self.actions+n>149 or self.seconds>=598:
            raise RuntimeError("Insufficient official budget. Final answer reserved.")
        self.actions+=n
    def set(self,**kw):
        self.guard(len(kw))
        return self.s.set(**kw)
    def act(self,key):
        self.guard(1)
        return self.s.act(key)
    def wait(self,t):
        self.guard(0)
        return self.s.wait(t)
    def acquire(self):
        self.guard(0)
        return self.s.acquire()
    def submit(self,**kw):
        if self.sent or set(kw)!={'value'} or not np.isfinite(kw['value']) or kw['value']<=0:
            raise RuntimeError("Duplicate or invalid submission blocked.")
        self.reconcile()
        self.sent=True
        self.s.client.answer_in_progress=True
        return self.s.submit(**kw)


def best_measured(first,second,start):
    # Only use measured settings that yielded a trackable particle.
    values=[(q,-abs(f-start),f) for grid in (first,second) for f,q in grid.items()
            if np.isfinite([q,f]).all() and q>0]
    return float(max(values)[2]) if values else None


def run(s, folder, args, timer):
    s=OfficialLimits(s)
    fast=not args.exhaustive
    timer.data["adaptive"]=fast
    first_budget=timer.budget(s,"at_start")
    if first_budget["attempts_used"]>=1:
        raise RuntimeError("No official attempts left.")
    schema = {c["key"]: c for c in s.schema()["controls"]}
    required = {"focus","mag","stageX","stageY","detector"}
    if required - schema.keys():
        raise RuntimeError(f"Controls unavailable: {required-schema.keys()}")

    def clamp(k,v):
        return float(np.clip(v,schema[k]["min"],schema[k]["max"]))

    def change(**settings):
        timer.data["writes_estimate"]+=len(settings)
        result = s.set(**settings)
        if result and (result.get("errors") or result.get("ok") is False):
            raise RuntimeError(f"Control refused: {result}")

    def move(x,y,mag):
        if any(abs(clamp(k,v)-v)>1e-10 for k,v in (("stageX",x),("stageY",y))):
            raise RuntimeError("Candidate beyond stage limits.")
        change(stageX=float(x),stageY=float(y),mag=int(clamp("mag",mag)))
        s.wait(.4)

    import hashlib
    seen=set()
    def live():
        ro=s.readouts()
        if ro["scan"]["frozen"]:
            print("Frozen scan detected. Trying to resume.")
            actions=s.schema().get("actions",[])
            keys=[a if isinstance(a,str) else a.get("key",a.get("id",a.get("name"))) for a in actions]
            control=next((k for k in ("frozen","freeze","scanFrozen") if k in schema),None)
            action=next((k for k in ("unfreeze","resumeScan","toggleFreeze","freeze") if k in keys),None)
            if control:
                change(**{control:False})
            elif action:
                timer.data["writes_estimate"]+=1
                s.act(action)
            s.wait(.4)
            ro=s.readouts()
            if ro["scan"]["frozen"]:
                raise RuntimeError("Open this run in the viewer and switch Freeze off until LIVE appears. Rerun without restarting.")
        return ro

    previous=None
    baseline=None
    def capture(name, pair=False):
        nonlocal previous
        # With unchanged controls consecutive acquisitions need no extra wait.
        if previous is not None and name.startswith("check_") and int(name.split("_")[2])>0:
            start=previous
        else:
            start=live() if previous is None or name.startswith(("overview","survey","candidate","check_")) else previous
            s.wait(min(60.,start["frameTime"]+.15))
        frames=[]
        for _ in range(2 if pair else 1):
            for attempt in range(3):
                im,ro=s.acquire()
                timer.data["frames"]+=1
                if ro["scan"]["frozen"]:
                    live()
                    continue
                digest=hashlib.sha256(im.tobytes()).digest()
                if digest not in seen and ro["scan"]["frame"]>start["scan"]["frame"]:
                    seen.add(digest)
                    break
                s.wait(min(60.,ro["frameTime"]+.15))
            else:
                raise RuntimeError("No fresh pixels or frame counter stalled. Verify LIVE in the viewer.")
            if any(abs(ro["stage"].get(k,0))>1e-5 for k in ("rot","tilt")):
                raise RuntimeError("Stage still tilted or rotated.")
            if ro.get("touchAlarm"):
                raise RuntimeError("Touch alarm active.")
            if name.startswith("check_"):
                if baseline is not None and any(ro[k]!=baseline[k] for k in
                    ("mag","pixel","focus","stage","hv","detector","dwell","spot")):
                    raise RuntimeError("Microscope settings changed while measuring.")
                np.save(folder/"last_raw.npy",im)
                if ro.get("charging"):
                    raise RuntimeError("Charging during verification. No submission. Inspect last_raw.npy.")
            frames.append(im.copy())
            start=ro
        previous=ro
        timer.mark(name,ro)
        im=np.mean(frames,axis=0)
        np.save(folder/(name+".npy"),im)
        (folder/(name+".json")).write_text(json.dumps(ro,indent=2),encoding="utf8")
        return im,ro

    live()
    base = dict(tilt=0,rot=0,srot=0,bsX=0,bsY=0,reduced=False,tvScan=False)
    change(**{k:v for k,v in base.items() if k in schema})
    s.wait(.4)
    current = s.get()
    for k,v in base.items():
        if abs(current.get(k,v)-v)>1e-6:
            raise RuntimeError(f"Could not reset {k}.")
    change(detector="bse", **{k:clamp(k,v) for k,v in (("dwell",3e-6),("hv",5000)) if k in schema})
    mag0=180 if args.fine else 100
    move(-.48*abs(schema["stageX"]["min"]) if args.fine else 0,0,mag0)
    change(focus=clamp("focus",s.readouts()["stage"]["wd"]))
    tiles=[]; options=[]
    # Overlapping views across the stage. The finer survey doubles the columns.
    xs=(-.48,.48) if args.fine else (0.,)
    # Overlap local processing with the next acquisition. Only the main
    # thread touches the microscope, and tiles are merged in survey order.
    from concurrent.futures import ThreadPoolExecutor
    jobs=[]
    with ThreadPoolExecutor(max_workers=2) as pool:
        for dy in (0.,-.66,.66):
            for dx in xs:
                def coord(k,v):
                    return v*abs(schema[k]["min" if v<0 else "max"])
                if tiles:
                    move(coord("stageX",dx),coord("stageY",dy),mag0)
                n=len(tiles)
                im,ro=capture(f"survey_{n}",True)
                tiles.append((im,ro))
                jobs.append(pool.submit(search,im))
        for n,job in enumerate(jobs):
            im,ro=tiles[n]
            for score,u,v,d,sign in job.result():
                x,y=stage(im,ro,u,v)
                if any(abs(clamp(k,z)-z)>1e-10 for k,z in (("stageX",x),("stageY",y))):
                    continue
                size=d*ro["pixel"]
                # Soft size prior from organizer example 04, not a material assumption.
                score*=min(1.,15e-6/size)**2
                options.append((score,n,u,v,d,sign,x,y,size))
    ranked=[]
    for row in sorted(options,reverse=True):
        if all(np.hypot(row[6]-q[6],row[7]-q[7])>max(6e-6,.65*max(row[8],q[8])) for q in ranked):
            ranked.append(row)
        if len(ranked)>=12:break
    with (folder/"candidates.csv").open("w",newline="") as f:
        out=csv.writer(f)
        out.writerow(["rank","score","tile","u","v","diameter_px","sign","x_m","y_m","rough_size_m"])
        for i,row in enumerate(ranked,1):
            out.writerow([i,*row])
    def survey_plot():
        fig,axes=plt.subplots(3,len(xs),figsize=(8*len(xs),14),squeeze=False,layout="constrained")
        for i,(frame,info) in enumerate(tiles):
            display(axes.flat[i],ndi.gaussian_filter(frame,1.2),f"Survey {i} at {info['mag']}×",
                    [(j,p[2],p[3],p[4]) for j,p in enumerate(ranked,1) if p[1]==i])
        fig.savefig(folder/"survey.png",dpi=140)
        plt.close(fig)
    timer.plots.append(survey_plot)
    if not ranked:
        raise RuntimeError("No compact candidates. Inspect survey.png and consider --fine.")
    views=[]; verified=[]
    def review_plot():
        if not views:return
        fig,axes=plt.subplots((len(views)+1)//2,2,figsize=(11,4*((len(views)+1)//2)),squeeze=False,layout="constrained")
        for ax in axes.flat:ax.axis("off")
        for ax,(i,frame,hit) in zip(axes.flat,views):
            display(ax,ndi.gaussian_filter(frame,1.4),f"#{i} | "+("retained" if hit else "rejected"),
                    [] if not hit else [(i,*hit[1:4])])
        fig.savefig(folder/"candidates.png",dpi=140)
        plt.close(fig)
    timer.plots.append(review_plot)
    scale=ro["mag"]*ro["hfw"]
    for rank,(score,n,u,v,d,sign,x,y,size) in enumerate(ranked[:args.inspect],1):
        mag=int(np.clip(round(scale/(10*size)),450,1600))
        move(x,y,mag)
        im,ro=capture(f"candidate_{rank}",True)
        hit=refine(im,size/ro["pixel"],sign)
        if hit:
            hit=refine(im,size/ro["pixel"],sign,strict=True)
            if not hit:print(f"#{rank} failed compact round shape test.")
        views.append((rank,im,hit))
        if not hit:
            print(f"#{rank} rejected at {mag}x")
            continue
        q,u,v,d,sharp=hit
        cx,cy=stage(im,ro,u,v)
        diameter=d*ro["pixel"]
        print(f"#{rank}: estimated size {diameter*1e6:.2f} um, edge ratio {sharp:.2f}")
        if sharp>=.45 and not ro.get("charging"):
            verified.append((candidate_score(diameter,q),rank,cx,cy,diameter,sign))
            if fast and rank==1 and clear_leader(ranked,hit,ro["pixel"]):
                print("Clear survey lead and verified disk. Skipping remaining close-ups.")
                timer.data["early_candidate_exit"]=True
                break
    timer.data["closeups"]=len(views)
    if not verified:
        raise RuntimeError("No verified particle. Review survey.png and candidates.png before retrying.")
    verified.sort(reverse=True)
    choice=verified[0]
    if len(verified)>1 and verified[1][0]>.8*choice[0]:
        timer.render()
        ranks={p[1]:p for p in verified}
        if args.submit:
            raise RuntimeError("Ambiguous candidates. Review candidates.png and verify the particle.")
        answer=input(f"Similar candidates. Review candidates.png, select {list(ranks)} or Enter to stop: ").strip()
        if not answer.isdigit() or int(answer) not in ranks:return
        choice=ranks[int(answer)]
    _,rank,x,y,size,sign=choice
    print(f"Selected #{rank} for alignment and focus, diameter {size*1e6:.2f} um")
    timer.data["selected_candidate"]=dict(rank=rank,x_m=x,y_m=y,diameter_m=size)
    timer.flush()
    import re
    def remaining(label,reserve):
        b=timer.budget(s,label)
        if ((b['actions_used'] or 0)+reserve>150 or (b['time_used'] or 0)>585
                or (b['attempts_used'] or 0)>=1):
            raise RuntimeError("Insufficient run budget. No answer sent.")
    remaining('before_alignment',85)
    log=[]
    def note(**data):
        log.append(data)
        (folder/'alignment.json').write_text(json.dumps(log,indent=2))
    def settled(**kw):
        change(**kw)
        return (s.wait(.25) or {}).get('readouts') or s.readouts()

    # Only use named manual controls exposed by this instrument's schema.
    def source_key(mode,axis):
        short=("gt" if mode=="tilt" else "gs")+axis.upper()
        if short in current and short in schema and {"min","max"}<=schema[short].keys():
            return short
        for k,c in schema.items():
            if k not in current or not {'min','max'}<=c.keys():continue
            for name in (k,c.get('label',''),c.get('name','')):
                word=re.sub('[^a-z]','',str(name).lower())
                if word in [p+mode+axis for p in ('src','source','gun','beamgun')]:
                    return k
        return None
    def transmission(ro):
        return float(ro.get('gunTransmission') or 0)
    initial=transmission(s.readouts())
    keys=[source_key(m,a) for m in ('tilt','shift') for a in 'xy']
    print(f"Initial gun transmission {initial:.1%}. Source controls {keys}")
    note(source_keys=keys,initial=initial,available_controls=list(schema))
    last_tx=initial
    if 0<initial<.93:
        for k in keys:
            if not k:continue
            old=float(current[k])
            h=.125*(schema[k]['max']-schema[k]['min'])
            samples={old:last_tx}
            for v in (clamp(k,old-h),clamp(k,old+h)):
                if v==old:continue
                samples[v]=transmission(settled(**{k:v}))
            if len(samples)==3 and min(samples.values())>0:
                # Fit a local parabola in log current. Verify any predicted gain.
                a,b,_=np.polyfit(np.array(list(samples))-old,np.log(list(samples.values())),2)
                if a< -1e-6:
                    v=clamp(k,old+float(np.clip(-b/(2*a),-2*h,2*h)))
                    samples[v]=transmission(settled(**{k:v}))
            best=max(samples,key=samples.get)
            val=samples[best] if best==v else transmission(settled(**{k:best}))
            if val<samples[old]*1.005:
                val=transmission(settled(**{k:old}))
                best=old
            last_tx=val
            note(control=k,samples=samples,retained=best)
    final_tx=transmission(s.readouts())
    print(f"Gun transmission after checks {final_tx:.1%}")
    if not any(keys):print("No supported source keys found. See alignment.json.")
    if initial>0 and final_tx>initial*2 and 'spot' in schema:
        # Limit current on an already bright BSE target.
        settled(spot=clamp('spot',max(2,current.get('spot',6)-round(np.log2(final_tx/initial)))))
    def center_meter(prefix,meter):
        ks=[prefix+a for a in 'XY']
        if not all(k in current and k in schema for k in ks):
            print("Missing manual controls",ks)
            return
        old=[current[k] for k in ks]
        def read(p):
            panel=settled(**dict(zip(ks,map(float,p)))).get('panel',{})
            m=re.search(r'([0-9.]+)\s*px',panel.get(meter,''))
            return float(m[1]) if m else None
        initial=read(old)
        if initial is None or initial<.3:
            note(meter=meter,initial=initial)
            return
        h=.3
        points=[(0,0),(h,0),(-h,0),(0,h),(0,-h)]
        if any(clamp(k,v)!=v for p in points for k,v in zip(ks,p)):return
        values=[initial if list(p)==old else read(p) for p in points]
        if None not in values:
            z,xp,xm,yp,ym=np.square(values)
            cx,cy=xp+xm-2*z,yp+ym-2*z
            if min(cx,cy)>0 and .65<cx/cy<1.55:
                p=[clamp(ks[0],h*(xm-xp)/(2*cx)),clamp(ks[1],h*(ym-yp)/(2*cy))]
                result=read(p)
                if result is not None and result<initial*.85:
                    print(f"{meter} {initial:.1f} -> {result:.1f} px")
                    note(meter=meter,initial=initial,result=result,settings=p)
                    return
        read(old)
        note(meter=meter,initial=initial,restored=True)
    center_meter('ap','apMeta')
    center_meter('sc','scMeta')
    # Resolve the disk and its surrounding background at the submission scale.
    mag=int(np.clip(round(scale*40/(1024*size)),350,4500))
    move(x,y,mag)
    wd=s.readouts()['stage']['wd']
    # Gun shift and tilt may displace the image. Re-measure before reduced scans.
    change(focus=clamp("focus",wd))
    previous=None
    for iteration in range(3):
        frame,meta=capture(f"reacquire_{iteration}",True)
        expected=size/meta["pixel"]
        h=track(frame,expected,sign)
        if not h:
            raise RuntimeError("Particle not recovered after alignment. Review reacquire scans.")
        dx=h[1]-frame.shape[1]//2
        dy=h[2]-frame.shape[0]//2
        distance=float(np.hypot(dx,dy))
        note(phase="reacquire",dx_px=dx,dy_px=dy,diameter_px=h[3])
        print(f"After alignment: particle {distance:.1f} px from center.")
        if distance<=max(4,.25*expected):break
        if iteration==2:raise RuntimeError("Recentring did not converge. Review reacquire scans.")
        x,y=stage(frame,meta,h[1],h[2])
        move(x,y,mag)
    remaining('before_sweeps',50)
    reduced='reduced' in schema and 'rsize' in schema and hasattr(s,'image')
    if reduced:change(reduced=True,rsize=clamp('rsize',35))
    scan_state=s.readouts()
    def scan():
        nonlocal scan_state
        ro=scan_state
        if ro['scan']['frozen'] or ro.get('touchAlarm') or ro.get('charging'):
            raise RuntimeError("Check scan, charging or touch alarm. No submission.")
        dt=max(.15,2.15*ro['frameTime'])
        refreshed=(s.wait(dt) or {}).get('readouts') or s.readouts()
        if refreshed['scan']['frozen'] or refreshed.get('touchAlarm') or refreshed.get('charging'):
            raise RuntimeError("Scan stopped, charging or touch alarm.")
        scan_state=refreshed
        if reduced:
            a=np.asarray(s.image(),float)
            if a.shape[0]>=1200:
                h,w=a.shape
                a=a[h//2-118:h//2+118,w//2-145:w//2+145]
        else:
            a,refreshed=s.acquire()
        timer.data['frames']+=1
        return a,refreshed
    quality_history=[]
    trials=[]
    seen_scans=set()
    anchors={}
    def evaluate(k,v,phase):
        change(**{k:float(v)})
        a,r=scan()
        digest=hashlib.sha256(a.tobytes()).digest()
        if digest in seen_scans:
            a,r=scan()
            digest=hashlib.sha256(a.tobytes()).digest()
            if digest in seen_scans:raise RuntimeError("Repeated scan during optimization.")
        seen_scans.add(digest)
        if k=='focus' and abs(r['focus']-v)>1e-6:
            raise RuntimeError("Focus readback did not settle.")
        # Suppress isolated noise peaks in the fast single-frame scans only.
        a=ndi.gaussian_filter(a.astype(float),1.15)
        expected=size/r['pixel']
        hit=track(a,expected,sign,anchors.get(a.shape))
        ratio=slope=q=0.
        if hit and abs(hit[3]*r['pixel']/size-1)<.35:
            ratio=edge_ratio(a,hit,sign)
            slope=rim_score(a,hit,sign)
            if ratio>=.32 and hit[4]>.38:
                q=ratio*np.sqrt(max(0.,slope))
        if q>0 and ratio>.55:anchors[a.shape]=hit[1:3]
        quality_history.append((float(v),ratio,float(q)))
        note(phase=phase,key=k,value=float(v),ratio=ratio,slope=slope,quality=float(q),
             expected_px=expected,pixel_m=float(r["pixel"]),detected=hit)
        np.save(folder/f"trial_{len(log):03d}.npy",a)
        print(f"{phase} {k}={v:.8g} ratio={ratio:.3f} quality={q:.4f}",flush=True)
        return float(q)
    def sweep(k,base,offsets,phase):
        samples={}
        for d in offsets:
            v=clamp(k,base+d)
            if v not in samples:samples[v]=evaluate(k,v,phase)
        peak=max(samples.values())
        if peak<=0:
            change(**{k:float(base)})
            raise RuntimeError(f"No reliable particle edge during {phase}. See alignment.json.")
        v=min((p for p,q in samples.items() if q>=.965*peak),key=lambda p:abs(p-base))
        if k!='focus' and v!=base:
            # Confirm improvements with fresh scans to reject noise-driven shifts.
            q1=evaluate(k,v,phase+'_confirm')
            q0=evaluate(k,base,phase+'_baseline')
            if q1<=1.02*q0:v=base
        change(**{k:float(v)})
        note(phase=phase,selected=float(v))
        if k=='focus':
            trials.extend((q,p) for p,q in samples.items())
        return v,samples
    def focus_grid(start,step,n,phase):
        offsets=[0.]+[i*j*step*1e-6 for i in range(1,n+1) for j in (-1,1)]
        v,grid=sweep('focus',start,offsets,phase)
        if v==min(grid) or v==max(grid):
            first=grid
            v,grid=sweep('focus',v,offsets,phase+'_extend')
            if v==min(grid) or v==max(grid):
                print(f"{phase}: checking both focus sweeps together.")
                remaining("focus_recovery_"+phase,20)
                def extra(f):
                    q=evaluate("focus",f,phase+"_bracket")
                    trials.append((q,f))
                    return q
                v=recover_focus(first,grid,start,step,extra,lambda f:clamp("focus",f))
                note(phase=phase+"_recovery",selected=v,step_um=step)
                if v is None:
                    v=best_measured(first,grid,start)
                    if v is not None:
                        note(phase=phase+"_best_measured",selected=v)
                        print("Focus peak unbounded. Using best measured setting and checking target.")
                if v is None:
                    change(focus=float(start))
                    raise RuntimeError(f"Unbounded focus peak during {phase}. Restored starting focus. No submission.")
                change(focus=float(v))
        return v
    def adjust_stig(step):
        settings=s.get()
        for k in ('stigX','stigY'):
            if k in schema and k in settings:
                sweep(k,float(settings[k]),[0,-step,step],f'{k}_{step}')
            else:print("Unavailable",k)

    def wide_search():
        f=focus_grid(wd,500,3,'wide')
        f=focus_grid(f,100,3,'medium')
        return focus_grid(f,25,3,'local')

    def adaptive_start():
        # Test both sides of WD. Require a measured, interior peak.
        samples={}
        for off in (0,-100,100,-200,200):
            v=clamp("focus",wd+off*1e-6)
            samples[v]=evaluate('focus',v,'scout')
        best=max(samples,key=samples.get)
        if (best in (min(samples),max(samples)) or samples[best]<.20
                or max(r for _,r,_ in quality_history[-5:])<.68):
            timer.data["wide_fallback"]=True
            return wide_search()
        # Refine the best measured setting in both directions.
        change(focus=best)
        return focus_grid(best,40,2,'local')
    try:
        focus=adaptive_start() if fast else wide_search()
        adjust_stig(.25)
        trials.clear()
        focus=focus_grid(focus,15,2,'fine_0.25')
        shortlist=[(v,r,q) for v,r,q in quality_history[-5:] if q>0]
        # Require two strong recent measurements including the selected focus.
        strong=[v for v,r,q in shortlist if r>=.79 and q>=.30]
        skip=fast and len(strong)>=2 and focus in strong
        timer.data["skipped_fine_stig"]=skip
        if not skip:
            adjust_stig(.08)
            if not fast:focus=focus_grid(focus,5,2,'fine_0.08')
        trials.clear()
        focus=focus_grid(focus,5,2 if fast else 3,'final')
        # If the shortcut produced weak data, restore the full fine pass.
        if skip and not any(v==focus and r>=.77 and q>=.28
                            for v,r,q in quality_history[-5:]):
            timer.data["fine_stig_recovery"]=True
            adjust_stig(.08)
            trials.clear()
            focus=focus_grid(focus,5,3,'recovery')
        timer.data["optimization_frames"]=len(quality_history)
    finally:
        if reduced:change(reduced=False)
    remaining('before_checks',12)
    change(focus=float(focus))

    # Measure once at the focus scale, then increase the sampling of the same rim.
    previous=None
    base,ref=capture("check_0_0",True)
    hit=track(base,size/ref["pixel"],sign)
    if not hit:raise RuntimeError("Cannot track particle after focus.")
    approx=hit[3]*ref["pixel"]
    cx,cy=stage(base,ref,*hit[1:3])
    try:
        coarse=fit_rim(base,ref["pixel"],size,sign)
    except ValueError as exc:
        print("Coarse fit unavailable:",exc)
        coarse=None
    target_mag=round(ref["mag"]*args.target_px/hit[3])
    zoom=int(clamp("mag",target_mag))
    move(cx,cy,zoom)
    previous=None
    sweep_fit=sweep_measurements(folder,ref["pixel"],sign)
    # Take a fresh two-frame average at each setting. Compare rim quality
    # within the same magnification, never by the diameter being sought.
    def zoom_capture(label,setting):
        nonlocal previous
        previous=None
        img,meta=capture(label,True)
        if abs(meta["focus"]-setting)>1e-6 or abs(meta["mag"]-zoom)>max(2,zoom*.02):
            raise RuntimeError("Zoom or focus did not settle. No answer sent.")
        try:
            fit=fit_rim(img,meta["pixel"],approx,sign)
        except ValueError as exc:
            print(label,exc)
            return img,meta,None
        return img,meta,fit

    remaining("before_zoom_checks",12)
    img,meta,fit=zoom_capture("check_1_0",focus)
    anchor=reference(coarse,sweep_fit)
    def needs_polish(f):
        return (not f or f["relative_edge_width"]>.065 or
                (anchor and abs(f["diameter_m"]/anchor-1)>.02))
    def polish():
        nonlocal focus,baseline
        baseline=None
        tests=[]
        for offset in (0.,-15e-6,15e-6):
            setting=float(clamp('focus',focus+offset))
            change(focus=setting)
            _,_,f=zoom_capture(f"check_polish_{len(tests)}",setting)
            q=(f["coverage"]/(f["relative_edge_width"]+f["median_relative_residual"]+.01)
               if f else 0.)
            tests.append(dict(focus=setting,quality=float(q),fit=f))
        best=max(tests,key=lambda t:t["quality"])
        if best["quality"]>1.05*tests[0]["quality"]:focus=best["focus"]
        change(focus=float(focus))
        timer.data["zoom_focus"]=dict(samples=tests,selected=focus)
        timer.flush()
        print(f"Zoom focus selected {focus*1000:.5f} mm")

    def batch(group,first=None):
        nonlocal baseline,previous
        baseline=None
        frames=[]
        for i in range(3):
            if i==0 and first is not None:
                a,m=first
            else:
                if i==0:previous=None
                a,m=capture(f"check_{group}_{i}",True)
            if abs(m["focus"]-focus)>1e-6 or abs(m["mag"]-zoom)>max(2,zoom*.02):
                raise RuntimeError("Zoom or focus changed")
            if i==0:baseline=m
            frames.append(a)
        return frames
    polished=bool(needs_polish(fit))
    if polished:
        polish()
        images=batch(2)
    else:
        images=batch(1,(img,meta))
        try:check=fit_rim(np.mean(images,axis=0),baseline["pixel"],approx,sign)
        except ValueError:check=None
        if needs_polish(check):
            polish()
            images=batch(2)
    answer=measure(images,baseline,approx,sign,folder,coarse,timer,sweep_fit)
    if not args.submit:
        print("Review only. No answer sent.")
        return
    timer.budget(s,"before_submission")
    timer.mark("Submitting one diameter in metres")
    timer.data.update(submission_sent=True,value_m=answer)
    timer.flush()
    verdict=s.submit(value=answer)
    timer.data["seconds_to_verdict"]=round(time.perf_counter()-timer.start,3)
    timer.mark("Verdict received")
    (folder/"verdict.json").write_text(json.dumps(verdict,indent=2))
    print("Verdict:",verdict)
    print("SUCCESS" if verdict.get("correct") else "No automatic resubmission.")


def fit_rim(im,pixel,expected_m,sign):
    """Find the steepest outward contrast drops. Fit a circle with outlier rejection."""
    from scipy.optimize import least_squares
    if not 0<pixel<expected_m or sign not in (-1,1):raise ValueError("Invalid scale or contrast")
    expected=expected_m/pixel
    hit=track(im,expected,sign)
    if not hit or hit[3]<25:raise ValueError("No well-resolved particle")
    _,x,y,d,_=hit
    h,w=im.shape
    if min(x,y,w-x,h-y)<.8*d:raise ValueError("Clipped rim")
    theta=np.linspace(0,2*np.pi,256,endpoint=False)
    u,v=np.cos(theta),np.sin(theta)
    r0=d/2
    sigma=max(1.1,d*.016)
    # Smooth locally and interpolate along 256 rays at quarter-pixel intervals.
    t=int(np.ceil(.78*d))
    x0,y0=int(x)-t,int(y)-t
    patch=ndi.gaussian_filter(sign*im[y0:y0+2*t+1,x0:x0+2*t+1].astype(float),sigma)
    dr=.25
    radii=np.arange(.46*r0,1.48*r0,dr)
    profile=ndi.map_coordinates(patch,[y-y0+v[:,None]*radii,x-x0+u[:,None]*radii],order=1)
    profile=ndi.gaussian_filter1d(profile,2.0,axis=0,mode='wrap')
    gradient=-ndi.gaussian_filter1d(profile,sigma/dr,order=1,axis=1)/dr
    cand=np.where((radii>.72*r0)&(radii<1.32*r0))[0]
    j=cand[gradient[:,cand].argmax(axis=1)]
    i=np.arange(len(j))
    left,mid,right=gradient[i,j-1],gradient[i,j],gradient[i,j+1]
    sub=np.clip(.5*(right-left)/np.maximum(2*mid-left-right,1.e-10),-.5,.5)
    radius=radii[j]+sub*dr
    px,py=x+radius*u,y+radius*v
    contrast=np.median(profile[:,:8],axis=1)-np.median(profile[:,-8:],axis=1)
    valid=(mid>max(0.,.28*np.median(mid))) & (contrast>0)
    if valid.sum()<150:raise ValueError("Insufficient rim contrast")
    def resid(p):
        return np.hypot(px-p[0],py-p[1])-p[2]
    p=[x,y,r0]
    for _ in range(3):
        p=least_squares(lambda a:resid(a)[valid],p,loss='soft_l1',f_scale=max(.5,.01*r0)).x
        err=np.abs(resid(p))
        valid &= err<max(.9,.045*r0,3.5*np.median(err[valid]))
        if valid.sum()<150:raise ValueError("Too many outliers")
    arc=np.min(valid.reshape(8,-1).mean(axis=1))
    deviation=float(np.median(err[valid])/p[2])
    recovered=False
    initial_arc=float(arc)
    if arc<.34 and deviation<.035 and .72*r0<p[2]<1.32*r0:
        # Recenter the rays, average neighboring angles and search locally.
        # Only use gradient maxima with their own contrast evidence.
        seed=p.copy()
        rr=seed[2]*np.linspace(.65,1.35,201)
        samples=ndi.map_coordinates(patch,[seed[1]-y0+v[:,None]*rr,
                                          seed[0]-x0+u[:,None]*rr],order=1)
        samples=ndi.gaussian_filter1d(samples,4,axis=0,mode="wrap")
        step=rr[1]-rr[0]
        slopes=-ndi.gaussian_filter1d(samples,sigma/step,axis=1,order=1)/step
        peaks=slopes[:,30:-30].argmax(axis=1)+30
        rad=rr[peaks]
        strength=slopes[i,peaks]
        delta=samples[:,:15].mean(axis=1)-samples[:,-15:].mean(axis=1)
        valid=(abs(rad/seed[2]-1)<.095)&(strength>.20*np.median(strength))&(delta>.20*np.median(delta))
        if np.median(delta)<=0 or np.median(strength)<=0 or valid.sum()<170:
            raise ValueError("Insufficient support for second rim fit")
        px,py=seed[0]+rad*u,seed[1]+rad*v
        p=least_squares(lambda a:resid(a)[valid],seed,loss='soft_l1',f_scale=.015*r0).x
        err=np.abs(resid(p))
        arc=np.min(valid.reshape(8,-1).mean(axis=1))
        deviation=float(np.median(err[valid])/p[2])
        if abs(p[2]/seed[2]-1)>.025 or np.hypot(*(p[:2]-seed[:2]))>.05*r0:
            raise ValueError("Rim fits disagree")
        recovered=True
    if not (.72*r0<p[2]<1.32*r0 and arc>=.34 and deviation<.04):
        raise ValueError("Incomplete or irregular outline")
    # For a broad transition, the steepest gradient is biased inward by
    # surface shading and disk curvature. Fit a blurred sloping interior
    # to the angular median. Retain the gradient fit for narrow rims.
    from scipy.special import ndtr
    r=p[2]
    offsets=np.linspace(-.52,.52,151)
    rr=(1+offsets)*r
    prof=ndi.map_coordinates(patch,[p[1]-y0+v[:,None]*rr,p[0]-x0+u[:,None]*rr],order=1)
    radial=np.median(prof[valid],axis=0)
    outside=np.median(radial[-10:])
    amplitude=np.median(radial[:10])-outside
    if amplitude<=0:raise ValueError("Poor radial contrast")
    obs=(radial-outside)/amplitude
    def model(par):
        edge,width,bg,level,slope=par
        z=(edge-offsets)/width
        return bg+(level+slope*(offsets-edge))*ndtr(z)-slope*width*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    fit=least_squares(lambda par:model(par)-obs,[0,.09,0,.85,-.3],
        bounds=([-.13,.008,-.25,.35,-1.5],[.13,.32,.25,1.5,.8]),loss='soft_l1',f_scale=.04)
    edge,width=fit.x[:2]
    # First-order correction for the curvature of an isotropically blurred rim.
    adjusted=r*(1+edge+.5*width**2)
    error=float(np.median(abs(model(fit.x)-obs)))
    use_fit=bool(width>.065 and error<.05 and abs(adjusted/r-1)<.09)
    if use_fit:p[2]=adjusted
    return dict(second_pass=recovered,initial_min_arc=initial_arc,min_arc=float(arc),gradient_diameter_m=float(2*r*pixel),profile_used=use_fit,
                relative_edge_width=float(width),profile_error=error,
                x_px=float(p[0]),y_px=float(p[1]),diameter_px=float(2*p[2]),
                diameter_m=float(2*p[2]*pixel),coverage=float(valid.mean()),
                median_relative_residual=deviation,tracking_diameter_m=float(d*pixel))


def sweep_measurements(folder,pixel,sign):
    """Use the original scan pixel pitch even when images are cropped."""
    observations=[]
    if not (folder/"alignment.json").is_file():return None
    rows=json.loads((folder/"alignment.json").read_text())
    for idx,row in sorted(enumerate(rows,1),key=lambda pair:-pair[1].get("quality",0.)):
        if row.get("quality",0)<=0:continue
        path=folder/f"trial_{idx:03d}.npy"
        if not path.is_file():continue
        px=float(row.get("pixel_m",pixel))
        try:fit=fit_rim(np.load(path,allow_pickle=False),px,row["expected_px"]*px,sign)
        except ValueError:continue
        observations.append(dict(trial=idx,value_m=fit["diameter_m"],quality=row["quality"]))
        if len(observations)==10:break
    if len(observations)<5:return None
    values=np.array([t["value_m"] for t in observations])
    med=float(np.median(values))
    mad=float(np.median(abs(values-med))/med)
    print(f"Sweep median {med*1e6:.4f} um from {len(values)} images, relative MAD {mad:.2%}")
    return dict(median_m=med,mad_fraction=mad,stable=bool(mad<=.015),samples=observations)


def reference(coarse,sweep):
    if coarse and sweep and sweep["stable"] and abs(coarse["diameter_m"]/sweep["median_m"]-1)<=.02:
        return float((coarse["diameter_m"]+sweep["median_m"])/2)
    return None


def select_value(zoom,coarse,sweep,broad,stable):
    """Coarse and sweep estimates share a scale. Don't count ten trials as ten votes."""
    anchor=reference(coarse,sweep)
    low=coarse["diameter_m"] if coarse else None
    trials=sweep["median_m"] if sweep and sweep["stable"] else None
    refs=[d for d in (low,trials) if d is not None]
    if anchor and abs(zoom/anchor-1)>.02:
        # Do not extrapolate through a large mismatch or accept a switched target.
        if broad and abs(zoom/anchor-1)<=.06 and stable:
            return anchor,"coarse_and_sweep"
        return zoom,"unresolved"
    if stable and (anchor or all(abs(zoom/v-1)<=.02 for v in refs)):
        return zoom,"zoom"
    return zoom,"unresolved"


def outer_rim(images,fit,pixel,sign):
    """Estimate the first crossing of the local background just outside the disk.
    Require a real undershoot and support across the frame pairs. A monotone
    blurred disk may not have a meaningful crossing at all.
    """
    x,y=fit['x_px'],fit['y_px']
    radius=fit['diameter_px']/2
    h,w=images[0].shape
    if min(x,w-x-1,y,h-y-1)<2.1*radius:
        return dict(reliable=False,reason="Insufficient surrounding background")
    t=np.arange(360)*np.pi/180
    r=np.linspace(.60,2.10,1501)
    coords=[y+np.sin(t)[:,None]*radius*r,x+np.cos(t)[:,None]*radius*r]
    def cross(trace):
        if not np.isfinite(trace).all():return None
        contrast=float(np.median(trace[r<.75]))
        if contrast<=0:return None
        idx=np.flatnonzero((trace[:-1]>0)&(trace[1:]<=0)&(r[:-1]>.9)&(r[:-1]<1.23))
        for j in idx:
            if np.mean(trace[j+1:j+35]<0)<.85:continue
            if np.min(trace[j+1:j+110])>-.018*contrast:continue
            f=trace[j]/(trace[j]-trace[j+1])
            return float((r[j]+f*.001)*2*radius*pixel)
        return None
    traces=[]
    for im in images:
        raw=ndi.map_coordinates(im,coords,order=1,output=float)*sign
        a=ndi.gaussian_filter1d(raw.mean(axis=0),10)
        traces.append(a-np.median(a[r>1.65]))
    avg=np.mean(traces,axis=0)
    values=[cross(p) for p in traces]
    center=cross(avg)
    good=[v for v in values if v is not None]
    spread=float(np.ptp(good)/np.median(good)) if len(good)>=2 else None
    reliable=bool(center and len(good)>=2 and spread<=.02
                  and abs(center/np.median(good)-1)<=.01)
    return dict(reliable=reliable,value_m=center,pairs_m=values,range_fraction=spread)


def decide(zoom,coarse,sweep,broad,stable,outer):
    # Do not give the outer crossing an automatic vote: a wide halo can
    # move it well beyond the physical particle. Only use it if an
    # independently measured scale suggests the zoom fit is biased inward.
    base,method=select_value(zoom,coarse,sweep,broad,stable)
    ref=reference(coarse,sweep)
    if not stable or not ref or not outer.get("reliable"):
        return base,method
    edge=outer["value_m"]
    if (.94<=zoom/ref<.99 and zoom<ref<=edge and
        edge/ref<=1.04 and edge/zoom<=1.08):
        return edge,"background_crossing"
    return base,method


def measure(images,ro,expected,sign,folder,coarse=None,timer=None,sweep_fit=None):
    pixel=float(ro["pixel"])
    if abs(pixel*images[0].shape[1]/ro["hfw"]-1)>.01:
        raise ValueError("Pixel scale disagrees with field width")
    fits=[]
    for k,im in enumerate(images):
        try:fits.append(fit_rim(im,pixel,expected,sign))
        except ValueError as exc:print("Pair",k+1,"excluded:",exc)
    avg=np.mean(images,axis=0)
    combined=fit_rim(avg,pixel,expected,sign)
    if len(fits)<2:raise ValueError("Need at least two good pair fits")
    sizes=np.array([f["diameter_m"] for f in fits])
    value=float(np.median(sizes))
    spread=float(np.ptp(sizes)/value)
    mismatch=abs(combined["diameter_m"]/value-1)
    cross=abs(coarse["diameter_m"]/value-1) if coarse else None
    zoom=value
    stable=bool(spread<=.035 and mismatch<=.02)
    widths=[f["relative_edge_width"] for f in fits]+[combined["relative_edge_width"]]
    broad=bool(np.median(widths)>.065)
    outer=outer_rim(images,combined,pixel,sign)
    value,method=decide(zoom,coarse,sweep_fit,broad,stable,outer)
    if outer.get("value_m"):
        print(f"Outer crossing {outer['value_m']*1e6:.4f} um | repeatable: {outer['reliable']}")
    print(f"Zoom fit {zoom*1e6:.4f} um")
    if coarse:print(f"Coarse fit {coarse['diameter_m']*1e6:.4f} um")
    ok=bool(np.isfinite(value) and method!="unresolved" and .72<value/expected<1.32)
    print("Pair diameters (um):",np.round(sizes*1e6,4))
    print(f"Diameter {value:.9g} m ({value*1e6:.4f} um), method {method}")
    result=dict(value_m=value,value_um=value*1e6,pixel_m=pixel,sign=sign,expected_m=expected,
                method=method,outer=outer,reference_m=reference(coarse,sweep_fit),sweep=sweep_fit,zoom_m=zoom,broad_edge=broad,
                pair_range_fraction=spread,mean_image_difference=mismatch,scale_difference=cross,
                coarse=coarse,pairs=fits,mean_image=combined,consistent=ok)
    (folder/'diameter.json').write_text(json.dumps(result,indent=2))
    def plot():
        fig,ax=plt.subplots(figsize=(7,6),layout='constrained')
        x,y=combined['x_px'],combined['y_px']
        d=value/pixel
        view=ndi.gaussian_filter(avg,1.1)
        ax.imshow(view,cmap="gray",vmin=np.percentile(view,1),vmax=np.percentile(view,99.99))
        ax.add_patch(Circle((x,y),d/2,fill=False,color='cyan',lw=1.3))
        if method in ('background_crossing','coarse_and_sweep'):
            ax.add_patch(Circle((x,y),zoom/pixel/2,fill=False,color='orange',ls='--',label='Zoom estimate'))
        if outer.get('value_m') and method!='background_crossing':
            ax.add_patch(Circle((x,y),outer['value_m']/pixel/2,fill=False,color='yellow',ls=':',label='Background crossing'))
        if ax.get_legend_handles_labels()[0]:ax.legend()
        ax.plot([x-d/2,x+d/2],[y,y],color='orange',lw=1.2)
        ax.set(xlim=(x-d,x+d),ylim=(y+d,y-d),xlabel="Pixels",
               title=f"Diameter {value*1e6:.3f} µm   |   {d:.1f} px   |   zoom range {spread:.2%}\n{method.replace(chr(95),chr(32))}")
        fig.savefig(folder/'diameter.png',dpi=150)
        plt.close(fig)
    if timer:timer.plots.append(plot)
    else:plot()
    if not ok:raise ValueError("Diameter estimates disagree. Inspect diameter.json and diameter.png.")
    return value


def find_task(client):
    import re
    cid="hunt-particle-size"
    task=client.challenge(cid)
    print("Task",cid,"| status",task.get("status"))
    print(task.get("brief",""))
    b=" ".join(str(task.get("brief","")).lower().split())
    checks=[r'\bmeasure the diameter of the large loose particle in metres\b',
            r'(?<![\d.])4(?:\.0+)?\s*%',r'\b600\s+(?:simulated )?s(?:econds)?\b',
            r'\b150 actions\b',r'\b(?:one|1) answer\b',r'\bno restart\b']
    if ("official" in b or task.get("status")!="available" or
            not all(re.search(pattern,b) for pattern in checks)):
        raise RuntimeError("Official diameter task, limits or availability unconfirmed. No session started.")
    return cid,task


def replay(source,folder):
    files=sorted(source.glob("check_[12]_[012].npy"))[-3:] if (source/"check_1_0.npy").exists() else sorted(source.glob("check_*.npy"))[-3:]
    if len(files)!=3 or len({p.stem.rsplit('_',1)[0] for p in files})!=1:
        raise ValueError("Need three complete pair averages at the same position")
    meta=[json.loads(f.with_suffix('.json').read_text()) for f in files]
    if any(m[k]!=meta[-1][k] for m in meta for k in ('pixel','stage','mag','focus','detector')):
        raise ValueError("Settings changed between pairs")
    coarse=None
    sweep_fit=None
    if (source/'check_0_0.npy').exists() and files[0].stem.startswith(("check_1_","check_2_")) and (source/"timing.json").exists() and "diameter" in json.loads((source/"timing.json").read_text()).get("version",""):
        timing=json.loads((source/"timing.json").read_text())
        pick=timing["selected_candidate"]
        with (source/"candidates.csv").open(newline="") as fh:
            sign=next(int(row["sign"]) for row in csv.DictReader(fh) if int(row["rank"])==pick["rank"])
        b=np.load(source/"check_0_0.npy",allow_pickle=False)
        px=json.loads((source/"check_0_0.json").read_text())["pixel"]
        hit=track(b,pick["diameter_m"]/px,sign)
        if not hit:raise ValueError("No particle in low magnification image")
        expected=hit[3]*px
        sweep_fit=sweep_measurements(source,px,sign)
        try:coarse=fit_rim(b,px,pick["diameter_m"],sign)
        except ValueError:pass
    elif (source/'diameter.json').exists():
        info=json.loads((source/'diameter.json').read_text())
        expected,sign=info["expected_m"],info["sign"]
    else:
        info=json.loads((source/'center.json').read_text())
        expected,sign=info['approx_diameter_m'],1 if info['contrast']=='bright' else -1
    measure([np.load(f,allow_pickle=False) for f in files],meta[-1],expected,sign,folder,coarse,sweep_fit=sweep_fit)


def main():
    ap=argparse.ArgumentParser(description="Loose particle diameter v4, official only",allow_abbrev=False)
    modes=ap.add_mutually_exclusive_group()
    modes.add_argument("--preflight",action="store_true",help="Verify official brief only. No run started.")
    modes.add_argument("--replay",type=Path,help="Use an existing particle results folder offline.")
    modes.add_argument("--submit",action="store_true",help="Submit one consistent diameter automatically, in metres.")
    ap.add_argument("--official",action="store_true",help="Authorize the scored run with --submit.")
    ap.add_argument("--fine",action="store_true",help="Six-field survey (default).")
    ap.set_defaults(quick=False,inspect=5,target_px=160,exhaustive=False)
    args=ap.parse_args()
    if args.official != args.submit or not (args.preflight or args.replay or args.submit):
        ap.error("Use --preflight alone or --official --fine --submit for the scored attempt.")
    args.fine=True
    folder=Path.cwd()/datetime.now().strftime("official_diameter_v4_%Y%m%d_%H%M%S_%f")
    if args.replay:
        folder.mkdir()
        print("Offline analysis:",folder)
        replay(args.replay,folder)
        return
    client=make_client()
    try:
        cid,task=find_task(client)
        if args.preflight:
            print("Preflight complete. No session started.")
            return
        if task.get("status") !="available":
            raise RuntimeError("Fresh run unavailable.")
        folder.mkdir()
        print("Results folder:",folder)
        timer=Timing(folder,args)
        timer.data.update(challenge_id=cid,version="diameter_v4")
        try:
            client.starting=True
            session=client.start(cid)
            client.starting=False
            timer.mark("Connected")
            run(session,folder,args,timer)
        except Exception as exc:
            timer.data["stop_reason"]=str(exc)
            if timer.data["submission_sent"] and not (folder/"verdict.json").exists():
                print("Delivery uncertain. Check the server verdict before doing anything else.")
            raise
        finally:
            timer.flush()
            timer.render()
            print("Timing:",timer.path,"| frames:",timer.data["frames"])
    finally:
        client.close()


if __name__=="__main__":
    try:main()
    except KeyboardInterrupt:print("Interrupted. Check the server status before retrying.")
    except Exception as exc:
        print("Stopped:",type(exc).__name__,exc)
        raise SystemExit(1)
