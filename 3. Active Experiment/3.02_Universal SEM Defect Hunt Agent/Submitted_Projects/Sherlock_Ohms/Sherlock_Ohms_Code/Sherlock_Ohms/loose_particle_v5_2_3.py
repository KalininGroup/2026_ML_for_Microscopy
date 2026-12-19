# SPDX-License-Identifier: CECILL-B
"""Loose particle V5.2.3. Practice by default. Use --preflight to read the official brief.
Only --official --submit starts a scored attempt. Both modes use 600s/150 actions/one answer.
With --submit, stable visible targets are submitted even if the local edge test fails.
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

import matplotlib.pyplot as plt
import numpy as np
import argparse
import csv

import json
from scipy import ndimage as ndi


DEFAULT_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
PRACTICE_ID = "try-hunt-particle-find"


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


def borderline(score,ratios,scatter,pixel):
    """Permit one new batch. An isolated low pair cannot authorize submission."""
    if len(ratios)!=3 or not (scatter<=pixel and np.isfinite([score,*ratios]).all()):
        return False
    if .76<=score<.78 and min(ratios)>=.74:
        return True
    return score>=.78 and sum(v<.74 for v in ratios)==1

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


def last_focus_stop(root):
    files=sorted(root.glob('particle_v5*/timing.json'),key=lambda f:f.stat().st_mtime)
    if not files:raise ValueError("No V5 results in this directory.")
    f=files[-1]
    data=json.loads(f.read_text())
    if data.get('submission_sent') is not False or 'Unbounded focus peak' not in data.get('stop_reason',''):
        raise ValueError("Latest V5 folder is not an unsubmitted focus stop. Use an explicit --resume folder and --candidate.")
    return f.parent,int(data['selected_candidate']['rank'])


def local_ratio(im,expected,sign):
    y,x=np.array(im.shape)//2
    b=ndi.gaussian_filter(im[y-118:y+118,x-145:x+145].astype(float),1.15)
    h=track(b,expected,sign)
    return edge_ratio(b,h,sign) if h else 0.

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
        self.data=dict(mode="practice", frames=0,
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


def show_preview(folder, raw, mean, ro, diameter_px, title, show):
    """Use identical intensity limits and nearest-neighbor display. No sharpening."""
    h,w=raw.shape
    radius=int(min(h//2,w//2,max(48,round(1.25*diameter_px))))
    cut=np.s_[h//2-radius:h//2+radius,w//2-radius:w//2+radius]
    lo,hi=np.percentile(raw[cut],[.5,99.8])
    fig,axes=plt.subplots(1,3,figsize=(14,5),layout="constrained")
    panels=[(raw,"Whole field"),(raw[cut],title),(mean[cut],"Verification mean")]
    for ax,(a,label) in zip(axes,panels):
        ax.imshow(a,cmap="gray",vmin=lo,vmax=hi,interpolation="nearest")
        ax.set_title(label)
        ax.axis("off")
    state="CHARGING — do not submit" if ro.get("charging") else "No charging flag"
    fig.suptitle(f"{ro['mag']:,}×   |   {ro['hv']/1000:g} kV   |   {ro['dwell']*1e6:g} µs   |   {ro['focus']*1000:.4f} mm   |   {state}\n"
                 f"Center crops span {2*radius*ro['pixel']*1e6:.1f} µm. Same grayscale range, no sharpening.")
    path=folder/"preview.png"
    fig.savefig(path,dpi=150)
    print("Preview saved to",path)
    if show:
        if plt.get_backend().lower() in ("agg","pdf","svg","ps","cairo","template"):
            if hasattr(os,"startfile"):os.startfile(str(path))
        else:
            print("Close the preview window to continue in the terminal.")
            plt.show(block=True)
    plt.close(fig)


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
        if r["attempts_used"] or r["actions_used"]>=150 or r["time_used"]>=600:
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
        if self.sent or not all(np.isfinite(kw[k]) for k in ('x','y')):
            raise RuntimeError("Duplicate or invalid submission blocked.")
        self.reconcile()
        self.sent=True
        self.s.client.answer_in_progress=True
        return self.s.submit(**kw)


def validate_official(task):
    import re
    brief=" ".join(str(task.get("brief","")).lower().split())
    if ("practice" in brief or "large loose particle" not in brief or
        not re.search(r'600\s*(simulated )?s',brief) or "150 actions" not in brief or
        not re.search(r'(one|1) answer',brief) or
        not re.search(r'\b2\s*(µm|μm|um|micromet)',brief) or "no restart" not in brief):
        raise RuntimeError("Brief did not match the official loose particle task. No start.")
    if task.get('status')!='available':
        raise RuntimeError("Official challenge is not available for a fresh start. No restart.")


def final_decision(strict, automatic, scatter, pixel):
    """Apply the same one-pixel position limit regardless of edge confidence."""
    if not np.isfinite([scatter,pixel]).all() or not 0 <= scatter <= pixel or pixel<=0:
        return "unstable"
    if strict:return "verified"
    return "best_effort" if automatic else "review"


def best_measured(first,second,start):
    # Only use measured settings that yielded a trackable particle.
    values=[(q,-abs(f-start),f) for grid in (first,second) for f,q in grid.items()
            if np.isfinite([q,f]).all() and q>0]
    return float(max(values)[2]) if values else None


def verify_edges(folder, images, ratios, expected, sign, ro, scatter, center, prior):
    """Keep the original decision unless a stable second batch narrowly misses."""
    pixel=ro["pixel"]
    score=local_ratio(np.mean(images,axis=0),expected,sign)
    passed=bool(min(ratios)>=.74 and score>=.78 and scatter<=pixel)
    audit=dict(fresh_score=score,fresh_ratios=ratios,pooled=False)
    def result():
        return score,passed,audit
    if passed or prior is None or not (scatter<=pixel and score>=.76 and min(ratios)>=.72):
        return result()
    x,y,d=center
    if not (np.hypot(x-prior[0],y-prior[1])<=pixel and abs(d/prior[2]-1)<=.10
            and np.hypot(x-ro["stage"]["x"],y-ro["stage"]["y"])<=1e-6):
        return result()
    files=sorted(folder.glob("check_*.npy"))[-6:]
    if len(files)!=6:return result()
    keys=("stage","focus","mag","pixel","detector","hv","spot","dwell")
    meta=[json.loads(f.with_suffix(".json").read_text()) for f in files]
    if any(m.get("charging") or m.get("touchAlarm") or any(m[k]!=ro[k] for k in keys) for m in meta):
        return result()
    if any(a["scan"]["frame"]>=b["scan"]["frame"] for a,b in zip(meta,meta[1:])):
        return result()
    old=[np.load(f,allow_pickle=False) for f in files[:3]]
    if any(a.shape!=images[0].shape for a in old):return result()
    # All nine pairings must agree, regardless of acquisition order.
    cross=[local_ratio((a.astype(float)+b)*.5,expected,sign) for a in old for b in images]
    score=local_ratio(np.mean(old+images,axis=0),expected,sign)
    passed=bool(score>=.78 and all(v>=.74 for v in cross))
    audit.update(pooled=True,cross_ratios=cross)
    print(f"Stable recheck | 12-frame ratio {score:.5f} | weakest of 9 pairings {min(cross):.5f}")
    return result()


def run(s, folder, args, timer):
    s=OfficialLimits(s)
    fast=not args.exhaustive
    timer.data["adaptive"]=fast
    first_budget=timer.budget(s,"at_start")
    if first_budget["attempts_used"]>=1:
        raise RuntimeError("No practice attempts left.")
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

    def slow_frame(raw,ro):
        """Use an explicit Slow Scan action only when advertised by this session."""
        if not args.slow_preview:return raw,ro,"Single verification frame"
        actions=s.schema().get("actions",[])
        key=None
        for item in actions:
            k=item if isinstance(item,str) else item.get("key",item.get("id",item.get("name")))
            label="" if isinstance(item,str) else item.get("label","")
            names={str(v).lower().replace(" ","").replace("_","").replace("-","") for v in (k,label)}
            if k and ("slowscan" in names or k=="capture"):
                key=k
                break
        if not key or not hasattr(s,"image"):
            print("No recognized Slow Scan action. Showing the last full-field verification frame.")
            return raw,ro,"Single verification frame"
        before=s.readouts()
        if before.get("charging") or before["scan"]["frozen"] or before.get("touchAlarm"):
            raise RuntimeError("Check live scan and charging before Slow Scan.")
        if before["scan"].get("capture"):
            raise RuntimeError("A capture is already in progress. Let it finish first.")
        print("Requesting one capture using",key)
        timer.data['writes_estimate']+=1
        result=s.act(key)
        if isinstance(result,dict) and (result.get("errors") or result.get("ok") is False):
            raise RuntimeError("Capture refused. No submission.")
        active=False
        for _ in range(12):
            r=(s.wait(min(5.,max(.35,.5*before["frameTime"]))) or {}).get("readouts") or s.readouts()
            scan=r["scan"]
            if r.get("charging") or r.get("touchAlarm"):
                raise RuntimeError("Charging or touch alarm during capture. No submission.")
            if scan.get("capture"):
                active=True
                continue
            if scan["frame"]>before["scan"]["frame"] and (active or scan["frozen"]):
                single=np.asarray(s.image()).copy()
                if single.shape!=raw.shape or np.array_equal(single,raw):
                    raise RuntimeError("Could not verify a fresh full-frame capture.")
                timer.data["frames"]+=1
                return single,r,"Completed capture"
        raise RuntimeError("Capture completion unverified. No submission.")

    previous=None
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
            if name.startswith("check_") and prior is not None:
                if any(ro[k]!=baseline[k] for k in ("stage","focus","mag","detector","hv","spot","dwell")):
                    raise RuntimeError("Settings changed during recheck.")
            if ro.get("touchAlarm"):
                raise RuntimeError("Touch alarm active.")
            if name.startswith("check_"):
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

    if args.recheck:
        old=json.loads((args.recheck/"center.json").read_text())
        ref=json.loads(sorted(args.recheck.glob("check_*.json"))[-1].read_text())
        now=s.readouts()
        if now["scan"].get("capture"):
            raise RuntimeError("Wait for the current Slow Scan to finish and return to LIVE.")
        if args.restore_mag and now["mag"]!=ref["mag"]:
            if now["t"]<ref["t"] or any(now[k]!=ref[k] for k in ("focus","detector","hv","spot","stage")):
                raise RuntimeError("Other settings changed. Cannot restore magnification alone.")
            change(mag=ref["mag"])
            s.wait(.4)
            now=s.readouts()
        if now.get("charging"):
            raise RuntimeError("Charging is active. No further scans or submission.")
        if (now["t"]<ref["t"] or now["scan"]["frozen"] or s.get().get("reduced")
            or any(now[k]!=ref[k] for k in ("mag","focus","detector","hv","spot","stage"))):
            raise RuntimeError("Live settings or run changed. Use --fine instead.")
        if (first_budget["actions_used"] or 0)>140 or (first_budget["time_used"] or 0)>560:
            raise RuntimeError("Insufficient run budget.")
        mag,focus=ref["mag"],ref["focus"]
        sign=1 if old["contrast"]=="bright" else -1
        rank,size=old["rank"],old["approx_diameter_m"]
        trials=[]
    else:
        live()
        base = dict(tilt=0,rot=0,srot=0,bsX=0,bsY=0,reduced=False,tvScan=False)
        change(**{k:v for k,v in base.items() if k in schema})
        s.wait(.4)
        current = s.get()
        for k,v in base.items():
            if abs(current.get(k,v)-v)>1e-6:
                raise RuntimeError(f"Could not reset {k}.")
        change(detector="bse", **{k:clamp(k,v) for k,v in (("dwell",3e-6),("hv",5000)) if k in schema})
        if args.resume:
            ranked,ro=args.saved
            with (folder/"candidates.csv").open("w",newline="") as out:
                writer=csv.writer(out)
                writer.writerow("rank,score,tile,u,v,diameter_px,sign,x_m,y_m,rough_size_m".split(","))
                writer.writerow([args.candidate,*ranked[0]])
            # Old V2 folders have no session ID. Reject obvious changes of sample/run.
            now=s.readouts()
            if (now["t"]+1e-6<ro["t"] or abs(now["stage"]["wd"]-ro["stage"]["wd"])>1e-7):
                raise RuntimeError("Run clock or working distance changed. Start a fresh survey without --resume.")
            change(focus=clamp("focus",ro["focus"]))
            print(f"Rechecking saved candidate #{args.candidate} on fresh frames.")
        else:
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
        for rank,(score,n,u,v,d,sign,x,y,size) in enumerate(ranked[:args.inspect],args.candidate if args.resume else 1):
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
                if fast and rank==1 and not args.resume and clear_leader(ranked,hit,ro["pixel"]):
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
                raise RuntimeError("Ambiguous candidates. Review candidates.png before using --resume.")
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
                if a.shape[0]>=600:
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
                 expected_px=expected,detected=hit)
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
                    if v is None and args.submit:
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
    if args.slow_preview:
        settings={k:False for k in ("tvScan","reduced") if k in schema}
        if settings:change(**settings)
        if args.dwell_us is None:args.dwell_us=3
    if args.dwell_us and "dwell" in schema:
        change(dwell=clamp("dwell",args.dwell_us*1e-6))
        s.wait(.4)
    print("Final dwell (us)",s.readouts()["dwell"]*1e6)
    previous=None
    print(f"Final view {mag}x, focus {focus*1e3:.4f} mm")
    prior=None
    isolated=False
    for cycle in range(4):
        checks=[]
        ratios=[]
        images=[]
        recenter=False
        for i in range(3):
            im,ro=capture(f"check_{cycle}_{i}",True)
            hit=track(im,size/ro["pixel"],sign)
            if not hit or ro.get("charging") or (hit[3]<20 or (not args.submit and hit[4]<.55) or abs(ro["focus"]-focus)>1e-6
                    or rim_score(im,hit,sign)<.055):
                raise RuntimeError("Final target failed sharpness, visibility, size or charging checks.")
            cx,cy=stage(im,ro,hit[1],hit[2])
            # Only discard an off-center pair. Every accepted position still gets 3 pairs.
            if (fast and cycle==0 and i==0 and
                np.hypot(cx-ro["stage"]["x"],cy-ro["stage"]["y"])>1e-6 and
                abs(hit[3]*ro['pixel']/size-1)<.25 and hit[4]>=.70):
                timer.data["early_recenter"]=True
                move(cx,cy,mag)
                recenter=True
                break
            images.append(im)
            ratios.append(local_ratio(im,size/ro["pixel"],sign))
            print(f"Verification {i+1} | diameter {hit[3]:.1f} px | 75/25 ratio {ratios[-1]:.3f}")
            checks.append([cx,cy,hit[3]*ro["pixel"]])
        if recenter:continue
        pts=np.array(checks)
        x,y,diameter=map(float,np.median(pts,axis=0))
        scatter=float(np.max(np.hypot(pts[:,0]-x,pts[:,1]-y)))
        offset=np.hypot(x-ro["stage"]["x"],y-ro["stage"]["y"])
        print(f"X {x*1e6:.3f}, Y {y*1e6:.3f} um | scatter {scatter*1e6:.3f} um")
        if scatter>.75e-6 or np.ptp(pts[:,2])>.15*diameter or abs(diameter/size-1)>.38:
            raise RuntimeError("Position or size inconsistent. No submission.")
        if prior is not None:
            if (offset>1e-6 or np.hypot(x-prior[0],y-prior[1])>ro["pixel"] or
                    abs(diameter/prior[2]-1)>.1):
                raise RuntimeError("Particle moved or changed size during recheck. No submission.")
            break
        if offset<=1e-6:
            score=local_ratio(np.mean(images,axis=0),size/ro["pixel"],sign)
            if not args.submit and borderline(score,ratios,scatter,ro["pixel"]):
                budget=timer.budget(s,"before_extra_checks")
                if (budget["time_used"] or 0)<560 and (budget["actions_used"] or 0)<140:
                    baseline=ro
                    isolated=min(ratios)<.74
                    prior=(x,y,diameter)
                    timer.data["borderline_check"]=dict(ratio=score,ratios=ratios,center=prior,isolated_low_pair=bool(isolated))
                    timer.flush()
                    print(f"Combined {score:.4f}, weakest pair {min(ratios):.4f}. Verifying once with six fresh frames.")
                    continue
            break
        if cycle==2:raise RuntimeError("Unable to center target.")
        move(x,y,mag)
    combined,ok,audit=verify_edges(folder,images,ratios,size/ro["pixel"],sign,ro,scatter,(x,y,diameter),None if prior is not None and isolated else prior)
    print(f"Combined edge ratio {combined:.3f}")
    decision=final_decision(ok,args.submit,scatter,ro["pixel"])
    timer.data["edge_check_passed"]=bool(ok)
    timer.data["decision"]=decision
    timer.flush()
    print("Final decision:",decision)
    if decision=="best_effort":
        print("Warning: local sharpness below target. Continuing with one answer on stable visible particle.")
    record=dict(decision=decision,verification=audit,combined_ratio=combined,edge_ratios=ratios,passed=bool(ok),rank=rank,x=x,y=y,approx_diameter_m=diameter,checks=checks,scatter_m=scatter,
                contrast="bright" if sign>0 else "dark",focus_m=focus,edge_ratio=hit[4])
    (folder/"center.json").write_text(json.dumps(record,indent=2))
    def final_plot():
        fig,axes=plt.subplots(1,2,figsize=(11,5),layout="constrained")
        display(axes[0],ndi.gaussian_filter(im,1.2),f"#{rank} at {ro['mag']}×",[(rank,*hit[1:4])])
        axes[0].plot(hit[1],hit[2],"+",color="cyan",ms=12)
        if not trials:
            axes[1].plot([1,2,3],ratios,"o-")
            axes[1].axhline(combined,color="orange")
            axes[1].set(xlabel="Check",ylabel="Edge ratio",title="Orange = combined score")
            fig.savefig(folder/"final.png",dpi=150)
            plt.close(fig)
            return
        ordered=sorted(trials,key=lambda t:t[1])
        axes[1].plot([f*1000 for q,f in ordered],[q for q,f in ordered],"o-")
        axes[1].axvline(focus*1000,color="orange")
        axes[1].set(xlabel="Focus (mm)",ylabel="Rim quality",title="Focus sweep")
        fig.suptitle(f"X {x*1e6:.3f} µm     Y {y*1e6:.3f} µm")
        fig.savefig(folder/"final.png",dpi=150)
        plt.close(fig)
    timer.plots.append(final_plot)
    single=np.load(folder/"last_raw.npy",allow_pickle=False)
    preview_ro=ro
    label="Single verification frame"
    if args.slow_preview and ok:
        try:
            single,preview_ro,label=slow_frame(single,ro)
        except RuntimeError:
            show_preview(folder,single,np.mean(images,axis=0),ro,hit[3],"Earlier verification frame",True)
            raise
    np.save(folder/"preview_raw.npy",single)
    (folder/"preview_readouts.json").write_text(json.dumps(preview_ro,indent=2))
    def render_preview():
        show_preview(folder,single,np.mean(images,axis=0),preview_ro,hit[3],label,args.slow_preview)
    if args.submit:timer.plots.append(render_preview)
    else:render_preview()
    if label=="Completed capture":
        test=track(single,size/preview_ro["pixel"],sign)
        if not test or test[3]<20 or rim_score(single,test,sign)<.055:
            raise RuntimeError("Could not verify the disk in the completed capture.")
        px,py=stage(single,preview_ro,test[1],test[2])
        if np.hypot(px-x,py-y)>1e-6:
            raise RuntimeError("Position shifted in the preview. No answer sent.")
        if preview_ro["scan"]["frozen"] and ok and (args.confirm or args.submit):
            live()
    if decision=="unstable":
        raise RuntimeError("Center scatter exceeds one pixel. No answer sent.")
    if decision=="review":
        try:timer.budget(s,"at_sharpness_stop")
        except Exception:pass
        raise RuntimeError("Sharpness uncertain. Require combined >= 0.78, all >= 0.74 and scatter <= 1 pixel. No answer sent.")
    if getattr(args,"confirm",False):
        timer.render()
        print("Review",folder/"final.png")
        if input("Type YES to send one practice answer, or Enter to stop: ").strip()!="YES":
            print("No answer sent.")
            return
    elif not args.submit:
        print("Review only. No answer sent.")
        return
    budget=timer.budget(s,"before_submission")
    if ((budget["attempts_used"] or 0)>=1 or (budget["actions_used"] or 0)>=150
            or (budget["time_used"] or 0)>=600):
        raise RuntimeError("Run budget exhausted.")
    print(f"Server before submission: {budget['time_used']} s, {budget['actions_used']} actions, {timer.data['frames']} frames")
    now=s.readouts()
    if now.get("charging") or now.get("touchAlarm"):
        raise RuntimeError("Charging or touch alarm. No answer sent.")
    if now["scan"]["frozen"] or any(now[k]!=ro[k] for k in ("stage","focus","mag","detector","hv","spot","dwell")):
        raise RuntimeError("Settings changed during verification.")
    timer.mark("Submitting one answer")
    timer.data["writes_estimate"]+=1
    timer.data["submission_sent"]=True
    timer.flush()
    verdict=s.submit(x=x,y=y)
    timer.data["seconds_to_verdict"]=round(time.perf_counter()-timer.start,3)
    timer.mark("Verdict received")
    (folder/"verdict.json").write_text(json.dumps(verdict,indent=2),encoding="utf8")
    print("Verdict:",verdict)
    print("SUCCESS" if verdict.get("correct") else
          "Not accepted. Check reason and attempts_left. No automatic resubmission.")

    try:
        timer.budget(s,"after_submission")
    except Exception as exc:
        print("Final counters unavailable after solve. See before_submission.",type(exc).__name__)


def saved_candidate(folder,rank):
    with (folder/"candidates.csv").open(newline="") as f:
        row=next((r for r in csv.DictReader(f) if int(r["rank"])==rank),None)
    if not row:
        raise ValueError("Candidate not found in candidates.csv")
    ro=json.loads((folder/f"candidate_{rank}.json").read_text())
    old=np.load(folder/f"candidate_{rank}.npy",allow_pickle=False)
    sign=int(row["sign"])
    size=float(row["rough_size_m"])
    if not refine(old,size/ro["pixel"],sign,strict=True):
        raise ValueError("Saved candidate did not pass the close-up check.")
    return [(float(row["score"]),int(row["tile"]),float(row["u"]),float(row["v"]),
             float(row["diameter_px"]),sign,float(row["x_m"]),float(row["y_m"]),size)],ro


if __name__=="__main__":
    parser=argparse.ArgumentParser(allow_abbrev=False,description="Loose particle. Practice by default. Saves results in a timestamped folder.")
    mode=parser.add_mutually_exclusive_group()
    mode.add_argument("--confirm",action="store_true",help="Ask before sending one practice answer after all checks pass.")
    mode.add_argument("--submit",action="store_true",help="Submit once on a stable visible particle even if the local sharpness test fails.")
    parser.add_argument("--inspect",type=int,choices=range(1,9),default=5,help="Number of candidates to zoom into (default 5).")
    parser.add_argument("--fine",action="store_true",help="Survey six overlapping fields at 180x instead of three at 100x.")
    parser.add_argument("--resume",type=Path,help="Use one saved candidate on the same open practice run.")
    parser.add_argument("--candidate",type=int,help="Rank in the prior candidates.csv. Requires --resume.")
    parser.add_argument("--replay",type=Path,help="Offline check of a results folder containing check_*.npy. Never connects.")
    parser.add_argument("--recheck",type=Path,help="Verify an unchanged open practice session on fresh frames.")
    parser.add_argument("--dwell-us",type=float,choices=[3,6,9],help="Final dwell in microseconds.")
    parser.add_argument("--slow-preview",action="store_true",help="Show a single capture and verification mean before confirmation.")
    parser.add_argument("--restore-mag",action="store_true",help="Restore only the saved magnification during --recheck.")
    parser.add_argument("--exhaustive",action="store_true",help="Check all candidate slots and run the full focus and stig grids.")
    parser.add_argument("--resume-last",action="store_true",help="Recover the latest V5 focus stop in this directory, same open practice sample only.")
    target=parser.add_mutually_exclusive_group()
    target.add_argument("--preflight",action="store_true",help="Read official task metadata only, without starting.")
    target.add_argument("--official",action="store_true",help="Start the single scored run. Requires --submit.")
    parser.add_argument("--task-id",default="hunt-particle-find",help="Official ID, verified against the brief before starting.")
    args=parser.parse_args()
    if args.official or args.preflight:
        if args.resume or args.resume_last or args.candidate or args.recheck or args.replay or args.slow_preview or args.confirm or args.exhaustive or args.restore_mag or args.dwell_us or args.inspect!=5:
            parser.error("Use --preflight alone or --official --submit with optional --task-id.")
        if args.official!=args.submit:parser.error("Use --official --submit to start or --preflight alone to inspect.")
        args.fine=True
    if not (args.official or args.preflight) and args.task_id!="hunt-particle-find":
        parser.error("--task-id requires --official or --preflight")
    if args.resume_last:
        if args.resume or args.candidate or args.fine or args.recheck or args.replay or args.submit:
            parser.error("Use --resume-last with --confirm or review only.")
        try:
            args.resume,args.candidate=last_focus_stop(Path.cwd())
        except (KeyError,ValueError,OSError) as exc:
            parser.error(str(exc))
        print(f"Recovering {args.resume.name}, candidate {args.candidate}")
    if args.restore_mag and not args.recheck:parser.error("--restore-mag requires --recheck")
    if args.slow_preview and (args.submit or args.replay):parser.error("Use --slow-preview with --confirm or review only.")
    if args.recheck and (args.resume or args.fine or args.replay or args.candidate):
        parser.error("Use --recheck by itself or with --submit or --confirm.")
    if args.recheck and (not (args.recheck/"center.json").exists() or not list(args.recheck.glob("check_*.json"))):
        parser.error("Need an existing results folder with center.json and check files.")
    if args.recheck and args.submit:
        meta=json.loads((args.recheck/"timing.json").read_text())
        if (meta.get("challenge_id")!=PRACTICE_ID or meta.get("mode")!="practice" or
                meta.get("submission_sent") is not False):
            parser.error("Recheck submission needs a practice folder with no earlier answer.")
    if args.replay:
        if args.submit or args.confirm:parser.error("--replay cannot submit")
        p=args.replay
        if (p/"alignment.json").exists():
            records=json.loads((p/"alignment.json").read_text())
            selected=json.loads((p/"timing.json").read_text()).get("selected_candidate",{})
            sign=1
            if selected and (p/"candidates.csv").exists():
                with (p/"candidates.csv").open(newline="") as file:
                    sign=next((int(row["sign"]) for row in csv.DictReader(file) if int(row["rank"])==selected["rank"]),1)
            for i,row in enumerate(records,1):
                f=p/f"trial_{i:03d}.npy"
                if row.get("phase")!="wide" or not f.exists():continue
                a=np.load(f,allow_pickle=False)
                h=track(a,row.get("expected_px",40),sign)
                print(f.name,round(row["value"]*1e3,4),"mm", ("ratio %.3f"%edge_ratio(a,h,sign)) if h else "no match")
        options=[]
        if (p/"candidates.csv").exists():
            with (p/"candidates.csv").open(newline="") as file:
                ranks=[(float(row["score"]),) for row in csv.DictReader(file)]
        if (p/"candidates.csv").exists():
            with (p/"candidates.csv").open(newline="") as file:
                for row in csv.DictReader(file):
                    rank=int(row["rank"])
                    path=p/f"candidate_{rank}.npy"
                    if not path.exists():continue
                    a=np.load(path,allow_pickle=False)
                    r=json.loads(path.with_suffix(".json").read_text())
                    h=refine(a,float(row["rough_size_m"])/r["pixel"],int(row["sign"]),strict=True)
                    if h and h[4]>=.45 and not r.get("charging"):
                        diameter=h[3]*r["pixel"]
                        options.append((candidate_score(diameter,h[0]),rank))
                        if rank==1:print("Eligible for early exit:",clear_leader(ranks,h,r["pixel"]))
                        print(f"#{rank} retained at {diameter*1e6:.2f} um")
                    else:print(f"#{rank} rejected")
            print("Offline top candidate",max(options)[1] if options else "none")
        if not (p/"center.json").exists():
            print("No final checks to evaluate.")
            raise SystemExit(0)
        info=json.loads((p/"center.json").read_text())
        sign=1 if info["contrast"]=="bright" else -1
        ratios=[]
        images=[]
        for f in sorted(p.glob("check_*.npy"))[-3:]:
            a=np.load(f,allow_pickle=False)
            r=json.loads(f.with_suffix(".json").read_text())
            hit=refine(a,info["approx_diameter_m"]/r["pixel"],sign)
            images.append(a)
            ratios.append(local_ratio(a,info["approx_diameter_m"]/r["pixel"],sign))
            print(f.name,round(ratios[-1],4))
        if len(images)==3:
            tm=json.loads((p/"timing.json").read_text()) if (p/"timing.json").exists() else {}
            first=tm.get("borderline_check",{})
            prev=first.get("center") if not first.get("isolated_low_pair") else None
            center=(info["x"],info["y"],info["approx_diameter_m"])
            combined,passed,audit=verify_edges(p,images,ratios,center[2]/r["pixel"],sign,r,info["scatter_m"],center,prev)
            decision="PASS" if passed else "HOLD"
            if not first and borderline(combined,ratios,info["scatter_m"],r["pixel"]):
                decision="RECHECK (six new frames required)"
            print("Combined",combined,"Offline edge check",decision)
            print("Automatic edge policy only:",final_decision(passed,True,info["scatter_m"],r["pixel"]))
        raise SystemExit(0)
    if (args.resume is None)!=(args.candidate is None) or (args.resume and args.fine):
        parser.error("Use --resume FOLDER --candidate NUMBER together, without --fine.")
    if args.resume:
        try:
            args.saved=saved_candidate(args.resume,args.candidate)
        except (OSError,ValueError,KeyError) as exc:
            parser.error(f"Cannot read the saved candidate: {exc}")
    from semtwin import TwinError
    client=make_client()
    try:
        challenge_id=args.task_id if args.official or args.preflight else PRACTICE_ID
        task=client.challenge(challenge_id)
        print(task["brief"])
        if args.official or args.preflight:
            print("Official ID:",challenge_id,"Status:",task.get("status"))
            validate_official(task)
            if args.preflight:
                print("Brief and status verified. No session started.")
                raise SystemExit(0)
        if (args.resume or args.recheck) and task["status"]!="open":
            print("No open practice run. Run again with --fine instead of --resume and --candidate.")
        elif task["status"] not in ("available","open"):
            print("Challenge unavailable. Status:",task["status"])
        else:
            prefix="official_particle_v523_" if args.official else "particle_v523_"
            folder=Path.cwd()/datetime.now().strftime(prefix+"%Y%m%d_%H%M%S")
            folder.mkdir()
            print("Results folder:",folder)
            print("Challenge:",challenge_id)
            timer=Timing(folder,args)
            timer.data.update(version="5.2.3",mode="official" if args.official else "practice",challenge_id=challenge_id)
            try:
                client.starting=args.official
                session=client.start(challenge_id)
                client.starting=False
                if args.submit:
                    print("Automatic mode: sharpness is advisory. No manual confirmation.")
                timer.mark("Connected")
                run(session,folder,args,timer)
            except Exception as exc:
                timer.data['stop_reason']=str(exc) if isinstance(exc,RuntimeError) else type(exc).__name__
                raise
            finally:
                timer.flush()
                timer.render()
                print("Local duration (s):",timer.data.get("seconds_to_verdict",timer.data["local_elapsed_s"]))
                print("Frames acquired:",timer.data["frames"],"| Timing report:",timer.path)
    except httpx.TransportError as exc:
        print(f"Connection stopped ({type(exc).__name__}). Saved captures are still available.")
        if "timer" in locals() and timer.data["submission_sent"]:
            print("Answer delivery uncertain. Check the server verdict. Never retry an uncertain submission.")
        else:
            print("No answer sent by this invocation.")
    except (TwinError,RuntimeError) as exc:
        print("Stopped:",exc)
    except KeyboardInterrupt:
        print("Interrupted. Check the run status before retrying.")
    finally:
        client.close()
