# SPDX-License-Identifier: CECILL-B
"""Missing pillars. Default practice. --scored --submit starts the real one-answer run. Run with --help for options.

The retry helper is adapted
from the organizers' semtwin-hackathon/examples/04_solve_find_particle.py
(Diogo Aguiam and Joana Santos).
"""

from getpass import getpass
from datetime import datetime
import os
from pathlib import Path
import time

import matplotlib.pyplot as plt
import numpy as np
import argparse
import csv
from matplotlib.patches import Rectangle
import json
from scipy import ndimage as ndi


DEFAULT_URL = "https://virtual-sem-hackathon.bracara-photonics.com"
PRACTICE_ID = "try-hunt-patch-etched"


def make_client():
    from semtwin import Client, TwinError
    class PatientClient(Client):
        """Give the server time to recover from a temporary refusal."""
    
        def request(self, method, path, **kwargs):
            for attempt in range(4):
                try:
                    return super().request(method, path, **kwargs)
                except TwinError as error:
                    if "submit" in path: raise
                    retryable = error.status == 503 or (
                        error.status == 429 and error.retry_after
                    )
                    if not retryable or attempt == 3:
                        raise
                    delay = error.retry_after or 5
                    print(f"Server returned {error.code}. Retrying in {delay} s.")
                    time.sleep(delay)
    
    return PatientClient(DEFAULT_URL,os.getenv("SEMTWIN_KEY") or getpass("API key: ").strip(),timeout=120)


from matplotlib.patches import Circle


def lens_disk(im):
    """Fit a complete bright disk, rejecting clipped arcs, pads and particles."""
    a=ndi.gaussian_filter(im.astype(float),4)[::2,::2]
    h,w=a.shape
    low,high=np.percentile(a,[25,98])
    best=None
    for level in (.5,.35,.65):
        mask=a>low+level*(high-low)
        labels,_=ndi.label(mask)
        for idx,(ys,xs) in enumerate(ndi.find_objects(labels),1):
            dx,dy=xs.stop-xs.start,ys.stop-ys.start
            if min(dx,dy)<.16*h or min(dx,dy)<.88*max(dx,dy):
                continue
            if min(xs.start,ys.start,w-xs.stop,h-ys.stop)<2:
                continue
            part=ndi.binary_fill_holes(labels[ys,xs]==idx)
            yy,xx=np.nonzero(part & ~ndi.binary_erosion(part))
            # Least-squares fit of x²+y² = 2cx*x + 2cy*y + constant.
            u,v,c=np.linalg.lstsq(np.c_[2*xx,2*yy,np.ones(len(xx))],xx**2+yy**2,rcond=None)[0]
            radius=np.sqrt(max(0,c+u*u+v*v))
            if radius<1:
                continue
            residual=np.percentile(abs(np.hypot(xx-u,yy-v)-radius),90)/radius
            if residual>.065 or abs(part.sum()/(np.pi*radius**2)-1)>.1:
                continue
            u+=xs.start
            v+=ys.start
            t=np.linspace(0,2*np.pi,180,endpoint=False)
            def ring(scale):
                return ndi.map_coordinates(a,[v+radius*scale*np.sin(t),u+radius*scale*np.cos(t)],order=1,mode="nearest")
            if np.mean(ring(.90)>ring(1.05))<.85:
                continue
            result=(radius*(1-residual),float(2*u),float(2*v),float(2*radius))
            if best is None or result>best:
                best=result
    return best[1:] if best else None


def project_disk(im,ro,lens):
    x,y,r=lens
    px=ro["pixel"]
    return ((ro["stage"]["x"]-x)/px+im.shape[1]/2,
            (ro["stage"]["y"]-y)/px+im.shape[0]/2,r/px)


def mark(ax,disk):
    if disk:
        x,y,r=disk
        ax.add_patch(Circle((x,y),r,fill=False,color="cyan",lw=1))


def detect(frame, expected=None, diagnostics=False, disk=None):
    """Dark axis-aligned BSE squares. Compare both shapes at the same scale."""
    a = np.asarray(frame, float)
    h,w = a.shape
    # At 200x, 16-90 pixels spans approximately 10-56 um.
    lo,hi = (16,90) if expected is None else (.62*expected,1.42*expected)
    if expected is None:
        disk=disk or lens_disk(a)
        if disk is None:
            return []
        cx,cy,rad=disk
        lo,hi=max(12,.045*rad),min(190,.34*rad)
    sigma = max(2,min(5,rad/150)) if expected is None else max(2,expected*.035)
    sm = ndi.gaussian_filter(a,sigma)
    bg = ndi.uniform_filter(sm, int(hi*1.8)|1)
    dark = bg-sm
    if expected is None:
        yy,xx=np.ogrid[:h,:w]
        inside=rad-np.hypot(xx-cx,yy-cy)
        mask=inside>lo*.6
        if mask.sum()<100:
            return []
        peak=np.percentile(dark[mask],99.95)
        dark[inside<2]=0
    else:
        peak=np.percentile(dark,99.5)
    if peak<=0:
        return []
    hits=[]
    for threshold in peak*np.array([.22,.32,.42,.52,.62,.72]):
        labels,_=ndi.label(dark>threshold)
        for j,(ys,xs) in enumerate(ndi.find_objects(labels),1):
            dy,dx=ys.stop-ys.start,xs.stop-xs.start
            side=(dx+dy)/2
            if not lo<=side<=hi or min(dx,dy)<.8*max(dx,dy):
                continue
            x,y=(xs.start+xs.stop-1)/2,(ys.start+ys.stop-1)/2
            if min(x,y,w-x,h-y)<side*.85+1:
                continue
            if expected is None:
                if inside[round(y),round(x)]<side*.78:
                    continue
            elif np.hypot(x-w/2,y-h/2)>.45*expected:
                continue
            if expected is None and (labels[ys,xs]==j).mean()<.53:
                continue
            # Sample a standardized crop. Test multiple sizes for both models.
            yy,xx=np.mgrid[-40:41,-40:41]/50.
            patch=ndi.map_coordinates(sm,[y+yy*side,x+xx*side],order=1)
            radius=np.maximum(abs(xx),abs(yy))
            disk=np.hypot(xx,yy)
            signal=patch.mean()-patch
            signal/=max(signal.std(),1e-9)
            def fit(distance):
                values=[]
                for r in np.arange(.38,.671,.01):
                    template=ndi.gaussian_filter((distance<=r+1e-7).astype(float),sigma*50/side)
                    values.append(((signal*template).mean()/max(template.std(),1e-9),r))
                return max(values)
            square,r=fit(radius)
            circle,_=fit(disk)
            # Require contrast across all four boundaries, including all corner interiors.
            edges=[]
            corners=[]
            for u,v in [(xx,yy),(-xx,yy),(yy,xx),(-yy,xx)]:
                strip=abs(v)<r*.85
                edges.append(signal[strip & (u>r*.58) & (u<r*.88)].mean()-
                             signal[strip & (u>r*1.1) & (u<r*1.32)].mean())
                corners.append(signal[(u>r*.63)&(u<r*.89)&(v>r*.63)&(v<r*.89)].mean())
            if diagnostics:
                print('Shape x %.1f y %.1f | square %.3f circle %.3f edge %.2f corner %.2f' %
                      (x,y,square,circle,min(edges),min(corners)))
            if square<.72 or square-circle<(.005 if expected is None else .018) or min(edges)<.45 or min(corners)<.04:
                continue
            score=float(square+.6*(square-circle)+.04*min(edges))
            hits.append((score,x,y,float(2*r*side),True))
    return sorted(hits,reverse=True)


def location(im, ro, hit):
    _, u, v, width, _ = hit
    px = ro["pixel"]
    return (ro["stage"]["x"] - (u-im.shape[1]/2)*px,
            ro["stage"]["y"] - (v-im.shape[0]/2)*px, width*px)


def show(ax, im, title, boxes=()):
    lo, hi = np.percentile(im,[1,99])
    ax.imshow(im, cmap="gray", vmin=lo, vmax=hi)
    for label, (_,x,y,w,_) in boxes:
        ax.add_patch(Rectangle((x-w/2,y-w/2),w,w,fill=False,ec="orange",lw=1.4))
        ax.text(x-w/2,y-w/2,str(label),va="bottom",color="yellow",backgroundcolor="black")
    ax.set_title(title)
    ax.axis("off")


def measure(im, hit):
    """Average across the middle of each side, fit four edges independently."""
    _,u,v,width,_=hit
    a=im.astype(float)
    bounds=[]
    grades=[]
    for field,x,y in ((a,u,v),(a.T,v,u)):
        line=field[round(y-.32*width):round(y+.32*width)].mean(axis=0)
        line=ndi.gaussian_filter1d(line,2.)
        grad=np.gradient(line)
        for sign in (-1,1):
            center=x+sign*width/2
            ii=np.arange(round(center-.055*width),round(center+.055*width))
            if ii.min()<1 or ii.max()>=len(line)-1:
                raise RuntimeError("Square clipped by the frame.")
            k=ii[np.argmax(sign*grad[ii])]
            offset=np.arange(1+int(.07*width),1+int(.16*width))
            contrast=(line[k+sign*offset].mean()-line[k-sign*offset].mean())
            if contrast<=0:
                raise RuntimeError("Missing edge contrast.")
            idx=np.arange(k-5,k+6)
            pos=np.average(idx,weights=np.maximum(0,sign*grad[idx])+1e-9)
            bounds.append(float(pos))
            grades.append(float(sign*grad[k]/contrast))
    l,r,t,b=bounds
    if min(r-l,b-t)<15 or abs((r-l)-(b-t))>.12*width:
        raise RuntimeError("Four edges disagree on square size.")
    # The strongest local gradient can be a pillar row. Use the full
    # square fit for position and the four gradients only to check focus.
    return hit,[u-width/2,u+width/2,v-width/2,v+width/2],float(np.median(grades))


def consensus(samples):
    """Use the largest majority group that includes the latest observation."""
    from itertools import combinations
    n=len(samples)
    for size in range(n,max(2,n//2),-1):
        for ids in combinations(range(n-1),size-1):
            group=[samples[i] for i in (*ids,n-1)]
            pts=np.array(group)[:,:2]
            if np.linalg.norm(pts[:,None]-pts[None,:],axis=2).max()<=1e-6:
                return group
    return []


SCORED_ID="hunt-patch-etched"


class Timing:
    def __init__(self,folder,args):
        self.path=folder/"timing.json"
        self.start=time.perf_counter()
        self.data=dict(mode="scored" if args.scored else "practice", frames=0,
                       writes_estimate=0, milestones=[], submission_sent=False)
        self.scored=args.scored
        self.flush()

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
        if label!="after_submission" and self.scored:
            if (n or 0)>0 or (a or 0)>=150 or (t or 0)>=600:
                raise RuntimeError("No scored budget left. Stopping.")
        return record


def run(s, folder, args, timer):
    timer.budget(s,"at_start")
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
    def capture(name, pair=False):
        nonlocal previous
        # With unchanged controls consecutive acquisitions need no extra wait.
        if previous is not None and name.startswith("center_") and int(name.split("_")[1])%5:
            start=previous
        else:
            start=live() if previous is None or name.startswith(("overview","survey","candidate")) else previous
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
    move(0,0,200)
    wd = s.readouts()["stage"]["wd"]
    change(focus=clamp("focus",wd))
    tiles, candidates = [], []
    print("Locating the circular metalens using BSE overview scans.")
    lens=None
    # Start at the instrument origin. Wider overlapping views recover an offset disk.
    positions=[(0,0,200)]+[(dx,dy,100) for dx,dy in
        [(0,0),(0,1),(0,-1),(1,0),(-1,0),(1,1),(-1,1),(1,-1),(-1,-1)]]
    visited=set()
    for i,(dx,dy,m) in enumerate(positions):
        pos=(clamp("stageX",dx*550e-6),clamp("stageY",dy*475e-6),m)
        if pos in visited:
            continue
        visited.add(pos)
        if i: move(*pos)
        im,ro=capture(f"overview_{i}",True)
        disk=lens_disk(im)
        if disk:
            u,v,r=disk
            lens=location(im,ro,(0,u,v,r,False))
            break
    if lens is None:
        raise RuntimeError("No complete circular lens detected. Inspect overview files. No submission.")
    lx,ly,lr=lens
    print(f"Lens center ({lx*1e6:.1f}, {ly*1e6:.1f}) um, diameter {2*lr*1e6:.1f} um.")
    (folder/"lens.json").write_text(json.dumps(dict(x_m=lx,y_m=ly,radius_m=lr)))
    fig,ax=plt.subplots(figsize=(9,7))
    show(ax,im,"Detected metalens")
    mark(ax,disk)
    fig.savefig(folder/"lens.png",dpi=140)
    plt.close(fig)

    def search(im,ro):
        n=len(tiles)
        tiles.append((im,ro))
        for hit in detect(im,disk=project_disk(im,ro,lens)):
            x,y,w=location(im,ro,hit)
            if all(abs(clamp(k,v)-v)<1e-10 for k,v in (("stageX",x),("stageY",y))):
                candidates.append((hit[0],n,hit,x,y,w))
    if ro["mag"]>=180:
        search(im,ro)
    if not candidates:
        # Choose magnification from the measured diameter and actual field width.
        base_mag=ro["mag"]*ro["hfw"]/(3.45*lr)
        move(lx,ly,round(base_mag))
        im,ro=capture("survey_full",True)
        search(im,ro)
    if not candidates:
        print("No clear square in the overview. Scanning nine overlapping sections.")
        for i,(dx,dy) in enumerate((a,b) for b in (1,0,-1) for a in (1,0,-1)):
            move(clamp("stageX",lx+dx*.66*lr),clamp("stageY",ly+dy*.66*lr),round(base_mag*2.55))
            im,ro=capture(f"survey_{i}",True)
            search(im,ro)
    ranked = []
    for row in sorted(candidates,reverse=True):
        _,_,_,x,y,w = row
        if all(np.hypot(x-t[3],y-t[4])>.65*max(w,t[5]) for t in ranked):
            ranked.append(row)
        if len(ranked)==8:
            break
    grid = int(np.ceil(np.sqrt(len(tiles))))
    fig,axs = plt.subplots(grid,grid,squeeze=False,figsize=(10,8) if grid==1 else (14,11),layout="constrained")
    for n,(im,ro) in enumerate(tiles):
        show(axs.flat[n], im, f"Survey {n}", [(i,r[2]) for i,r in enumerate(ranked,1) if r[1]==n])
        mark(axs.flat[n],project_disk(im,ro,lens))
    for ax in axs.flat[len(tiles):]:
        ax.axis("off")
    fig.savefig(folder/"survey.png",dpi=160)
    plt.close(fig)
    with (folder/"candidates.csv").open("w",newline="") as f:
        writer=csv.writer(f)
        writer.writerow(["rank","tile","score","x_m","y_m","side_m","darker_inside"])
        for i,(score,n,hit,x,y,w) in enumerate(ranked,1):
            writer.writerow([i,n,score,x,y,w,hit[4]])
            print(f"#{i}  X {x*1e6:.2f}  Y {y*1e6:.2f}  side ~{w*1e6:.1f} um")
    if not ranked:
        print("No clear squares. Inspect survey.png before changing detection thresholds.")
        return
    # Inspect up to three candidates, then return to the selected one.
    reviews = {}
    for rank,(_,n,hit,x,y,w) in enumerate(ranked[:args.inspect],1):
        survey_ro = tiles[n][1]
        mag = int(round(survey_ro["mag"]*survey_ro["hfw"]/(4*w)))
        move(x,y,mag)
        b,br = capture(f"candidate_{rank}_bse",True)
        refined = []
        for image,info in ((b,br),):
            hits = detect(image,w/info["pixel"])
            if hits:
                refined.append((hits[0],location(image,info,hits[0])))
        fig,ax=plt.subplots(figsize=(7,5),layout="constrained")
        boxes = []
        if refined:
            best,(cx,cy,side) = max(refined)
            boxes = [(rank,best)]
            reviews[rank]=(cx,cy,side,mag)
        show(ax,b,f"#{rank} BSE",boxes)
        fig.savefig(folder/f"candidate_{rank}.png",dpi=140)
        plt.close(fig)
        print(f"Candidate {rank} reviewed. Square detected again: {bool(refined)}")
    if not reviews:
        print("No square detected again at higher magnification. No submission.")
        return
    rank = next(iter(reviews))
    if len(reviews)>1:
        print("Multiple squares. Check candidate images before spending an answer.")
        choice=input(f"Select {list(reviews)} or Enter to stop: ").strip()
        if not choice.isdigit() or int(choice) not in reviews:
            return
        rank=int(choice)
    x,y,w,mag = reviews[rank]
    move(x,y,mag)
    wd=s.readouts()["stage"]["wd"]
    trials=[]
    offsets=[-50,0,50]
    while offsets:
        off=offsets.pop(0)
        # Extend toward a boundary peak. Restore broader coverage on weak data.
        if off==50:
            offsets.append(None)
        if off is None:
            if len(trials)<3:
                offsets.extend([-100,-20,20,100])
            else:
                peak=max(trials)[1]-wd
                if abs(peak)>30e-6:
                    offsets.append(100 if peak>0 else -100)
            continue
        change(focus=clamp("focus",wd+off*1e-6))
        im,ro=capture(f"focus_{off}",True)
        hits=detect(im,w/ro["pixel"])
        if not hits:
            continue
        try:
            _,_,score=measure(im,hits[0])
        except RuntimeError:
            continue
        trials.append((score,ro["focus"]))
        print(f"Focus {ro['focus']*1000:.4f} mm   edge score {score:.4f}")
    if len(trials)<2:
        raise RuntimeError("Too few usable focus measurements.")
    trials.sort(key=lambda item:item[1])
    best=max(trials)[0]
    focus=min((f for score,f in trials if score>=.95*best),key=lambda f:abs(f-wd))
    change(focus=float(focus))

    # Estimate at a fixed stage position before deciding whether to move.
    # These are repeatability checks, not the server's 3 um accuracy test.
    log=folder/"centering.csv"
    with log.open("w",newline="") as out:
        csv.writer(out).writerow(["scan","stage_x_um","stage_y_um","target_x_um","target_y_um","offset_um","edge_score","status"])
    for cycle in range(3):
        samples=[]
        checks=[]
        for j in range(5):
            i=cycle*5+j
            im,ro=capture(f"center_{i}",True)
            sx,sy=ro["stage"]["x"],ro["stage"]["y"]
            hits=detect(im,w/ro["pixel"])
            try:
                if not hits:
                    raise RuntimeError("Square not detected")
                hit,edges,quality=measure(im,hits[0])
                x,y,side=location(im,ro,hit)
                offset=float(np.hypot(x-sx,y-sy))
                if abs(side/w-1)>.22 or offset>.45*w:
                    raise RuntimeError("Inconsistent size or position")
            except RuntimeError as exc:
                print(f"Scan {i}: {exc}")
                with log.open("a",newline="") as out:
                    csv.writer(out).writerow([i,sx*1e6,sy*1e6,"","","","",str(exc)])
                continue
            print(f"Scan {i}: X {x*1e6:.3f} Y {y*1e6:.3f} um | offset {offset*1e6:.3f} um")
            with log.open("a",newline="") as out:
                csv.writer(out).writerow([i,sx*1e6,sy*1e6,x*1e6,y*1e6,offset*1e6,quality,"measured"])
            samples.append((x,y,quality))
            checks=consensus(samples)
            if checks:
                break
        if not checks:
            raise RuntimeError(f"No group of three consistent centers ({len(samples)} usable scans). See {log}")
        x,y=map(float,np.median(checks,axis=0)[:2])
        offset=float(np.hypot(x-sx,y-sy))
        print(f"Median of {len(checks)} scans: X {x*1e6:.3f}, Y {y*1e6:.3f} um; offset {offset*1e6:.3f} um")
        if offset<=1.5e-6:
            break
        if cycle==2:
            raise RuntimeError(f"Stage still {offset*1e6:.2f} um off center after two corrections. See {log}")
        move(x,y,mag)
    l,r,t,b=edges
    fig,axs=plt.subplots(1,2,figsize=(12,5),layout="constrained")
    show(axs[0],ndi.gaussian_filter(im,2),f"Measured center | {ro['mag']}×")
    axs[0].add_patch(Rectangle((l,t),r-l,b-t,fill=False,ec="orange"))
    axs[0].plot(im.shape[1]/2-(x-sx)/ro["pixel"],im.shape[0]/2-(y-sy)/ro["pixel"],"+",color="cyan",ms=15,mew=2)
    axs[1].plot([f*1e3 for q,f in trials],[q for q,f in trials],"o-")
    axs[1].axvline(focus*1000,color="orange")
    axs[1].set(xlabel="Focus (mm)",ylabel="Normalized edge slope",title="Focus sweep")
    fig.suptitle(f"X {x*1e6:.3f} µm     Y {y*1e6:.3f} µm")
    fig.savefig(folder/"final.png",dpi=160)
    plt.close(fig)
    print(f"Estimated answer X={x:.10g} m, Y={y:.10g} m")
    record=dict(x=x,y=y,edges_px=edges,checks=checks,side_m=side,focus_m=focus)
    (folder/"center.json").write_text(json.dumps(record,indent=2))
    if min(quality,np.median([c[2] for c in checks]))<max(.035,.7*best) or ro.get("charging"):
        raise RuntimeError("Final edge sharpness or charging check failed. No answer sent.")
    if not args.submit:
        print("Review only. No answer sent.")
        return
    timer.budget(s,"before_submission")
    now=s.readouts()
    if (now["scan"]["frozen"] or now["mag"]!=ro["mag"] or now["focus"]!=ro["focus"]
        or now["stage"]!=ro["stage"] or now["detector"]!="bse"):
        raise RuntimeError("Microscope changed after verification.")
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


def replay(source):
    """Evaluate old survey tiles or a prior run ZIP locally without using actions."""
    import io,zipfile
    from contextlib import nullcontext
    output=Path.cwd()/datetime.now().strftime("replay_%Y%m%d_%H%M%S")
    output.mkdir()
    results=[]
    with (zipfile.ZipFile(source) if source.is_file() else nullcontext(None)) as z:
        paths=z.namelist() if z else list(source.rglob("*.npy"))
        def load(path):
            return z.read(path.as_posix()) if z else path.read_bytes()
        files=sorted(map(Path,paths))
        meta=next((q for q in files if q.name=="lens.json"),None)
        lens=None
        if meta:
            info=json.loads(load(meta))
            lens=(info["x_m"],info["y_m"],info["radius_m"])
        for path in files:
            if path.suffix!=".npy" or not path.stem.startswith(("survey_","overview_")):
                continue
            im=np.load(io.BytesIO(load(path)),allow_pickle=False)
            ro=json.loads(load(path.with_suffix(".json")))
            if ro["scan"]["frozen"]:
                continue
            disk=project_disk(im,ro,lens) if lens and path.stem.startswith("survey_") else lens_disk(im)
            hits=detect(im,disk=disk) if disk else []
            print(path.stem, "square detected" if hits else "no matching square")
            if hits:
                results.append((hits[0][0],path.stem,*location(im,ro,hits[0])))
                fig,ax=plt.subplots(figsize=(10,8),layout="constrained")
                show(ax,im,path.stem,[(1,hits[0])])
                mark(ax,disk)
                fig.savefig(output/(path.stem+".png"),dpi=140)
                plt.close(fig)
    with (output/"results.csv").open("w",newline="") as stream:
        writer=csv.writer(stream)
        writer.writerow(["score","source","x_m","y_m","side_m"])
        for row in sorted(results,reverse=True):
            writer.writerow(row)
            print("%s: X %.2f, Y %.2f, side ~%.2f um"%(row[1],*(v*1e6 for v in row[2:])))
    if not results:
        print("No matching squares in overview or survey frames.")
    print("Offline results:",output)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description="Missing pillars. Practice by default. Saves results in a timestamped folder.")
    parser.add_argument("--submit",action="store_true",help="Send ONE answer automatically after checks pass.")
    parser.add_argument("--inspect",type=int,choices=range(1,9),default=3,help="Number of candidates to zoom into (default 3).")
    parser.add_argument("--replay",type=Path,help="Analyze a saved ZIP or results folder offline.")
    parser.add_argument("--scored",action="store_true",help="With --submit, start or resume the real one-answer challenge. No restart.")
    args=parser.parse_args()
    if args.scored and (not args.submit or args.replay):
        parser.error("The real challenge requires --scored --submit and cannot run in replay mode.")
    if args.replay:
        replay(args.replay)
        raise SystemExit(0)
    from semtwin import TwinError
    client=make_client()
    try:
        challenge_id=SCORED_ID if args.scored else PRACTICE_ID
        task=client.challenge(challenge_id)
        print(task["brief"])
        if task["status"] not in ("available","open"):
            print("Challenge unavailable. Status:",task["status"])
        else:
            folder=Path.cwd()/datetime.now().strftime("pillars_v6_%Y%m%d_%H%M%S")
            folder.mkdir()
            print("Results folder:",folder)
            print("Challenge:",challenge_id)
            timer=Timing(folder,args)
            try:
                session=client.start(challenge_id)
                timer.mark("Connected")
                run(session,folder,args,timer)
            finally:
                timer.flush()
                print("Local duration (s):",timer.data.get("seconds_to_verdict",timer.data["local_elapsed_s"]))
                print("Frames acquired:",timer.data["frames"],"| Timing report:",timer.path)
    except (TwinError,RuntimeError) as exc:
        print("Stopped:",exc)
    except KeyboardInterrupt:
        print("Interrupted. Check the run status before retrying.")
    finally:
        client.close()
