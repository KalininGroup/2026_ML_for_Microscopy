#!/usr/bin/env python
# SPDX-License-Identifier: CECILL-B
"""PRACTICE-ONLY solver: SEM Defect Hunt "Unetched film" (try-hunt-patch-unetched).

Refactor of Previous_work/Python files/unetched_film_v2_competition.py, which scored 948 on the real scored problem.
That script is the BASELINE: the phases, detection (lens_disk / one_sign / detect / measure, copied verbatim),
thresholds, magnifications, focus probes, measurement loop and answer (median side of 4 accepted edge measurements
at two magnifications, <= 2 % range) are unchanged. Only the plumbing around it changed.

Diff summary (every behavioural change from the original):
  1. Practice only. PRACTICE_ID = 'try-hunt-patch-unetched' is hard-coded; the --scored path, SCORED_ID and the
     zero-previous-attempts check of the scored mode are removed; no challenge id can be passed in. The session is
     opened with hunt_common.open_practice and wrapped in PatchSession (hunt_common.SafeSession + acquire), which
     verifies with the server that the session belongs to PRACTICE_ID before the first write (set / act / wait /
     acquire) and again right before the answer. Automatic procedures are refused.
  2. --submit is now --submit-practice (default: locate + measure, NO answer). At most one answer per run.
  3. Client: SEMTWIN_URL / SEMTWIN_KEY from the environment (no getpass prompt, no hard-coded URL, the key is never
     printed); 429/503 retried up to 8 times honouring Retry-After (capped 60 s); /submit is never retried (as before).
  4. Outputs go to hunt_runs/patch_unetched/ in the repo (log.txt, summary.json, timing.json, lens.json,
     candidates.csv, measurements.csv, measurement.json, verdict.json, PNGs) instead of a timestamped folder in the
     current directory; raw frames (.npy as float32 instead of float64, + read-out .json) go to its frames/
     sub-folder, which is emptied at the start of each run. --replay writes to hunt_runs/patch_unetched/replay_<ts>.
  5. Console output is also written to log.txt; summary.json holds the phase milestones, counters and the result.
  6. The interactive candidate choice (several confirmed squares) stops cleanly without an answer when no console
     input is available (EOFError) instead of crashing.
  7. Spyder: helper modules are purged from sys.modules on %run; sys.exit is skipped inside IPython.
  8. Optional --sandbox (unscored, never answers) for development.
Considered and NOT applied (they could change what the baseline finds or measures):
  * frame time / dwell / resolution: the baseline already scans at dwell 3 us (~2.4 s at 1024x768, ~0.6 s at
    512x384, both >= 0.4 s) and its pixel thresholds depend on the resolution, so it is left untouched;
  * focus / stig brackets: the baseline's focus search is already short (<= ~8 probes at fixed offsets) and worked;
    it has no stig step; kept as is;
  * zoom: the magnifications set the pixel size the edge measurement depends on; kept;
  * photo before submit: this is a measurement answer (value), not a locate answer, so the image at submission is not
    judged; a photo would only add time.

Run (Spyder, with SEMTWIN_URL and SEMTWIN_KEY in the console environment)::

    %run hunt_patch_unetched.py                      # practice run: find + measure, NO answer
    %run hunt_patch_unetched.py --submit-practice    # practice run, ONE practice answer if all checks pass
    %run hunt_patch_unetched.py --inspect 3          # candidates to zoom into (1-8, default 3)
    %run hunt_patch_unetched.py --sandbox            # unscored sandbox, no answer
    %run hunt_patch_unetched.py --replay <folder|zip>   # offline re-detection on saved frames, no server

The retry helper was adapted by the original author from the organizers' examples/04_solve_find_particle.py
(Diogo Aguiam and Joana Santos).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

PRACTICE_ID = 'try-hunt-patch-unetched'        # the ONLY challenge this file can start / write to / answer
TASK = 'patch_unetched'
_HELPERS = ('hunt_common', 'hunt_particle_find', 'proposals')


def _purge_helper_modules():
    """Drop cached helper modules so a %run in a long-lived Spyder console uses the files on disk."""
    for name in list(sys.modules):
        if name.split('.')[0] in _HELPERS:
            sys.modules.pop(name, None)


def _HC():
    import hunt_common as HC
    HC.check_practice_id(PRACTICE_ID)
    return HC


import matplotlib                                   # noqa: E402
if not os.environ.get('MPLBACKEND') and 'ipykernel' not in sys.modules:
    matplotlib.use('Agg')                           # files only; Spyder keeps its own backend
import matplotlib.pyplot as plt                     # noqa: E402
from matplotlib.patches import Rectangle            # noqa: E402
from scipy import ndimage as ndi                    # noqa: E402

LOG = print                                         # replaced by the RunLog of the current run


def log(*parts):
    LOG(' '.join(str(p) for p in parts))


# ==== practice-only session / client ==================================================================================

def PatchSession(client, raw, practice_id=PRACTICE_ID, **kw):  # noqa: N802
    """hunt_common.SafeSession plus ``acquire`` (counted and verified as a write, like ``wait``)."""
    HC = _HC()

    class _PatchSession(HC.SafeSession):
        def acquire(self, margin=0.05):
            self._check()
            self.writes += 1
            if hasattr(self._s, 'acquire'):
                return self._s.acquire(margin)
            ft = float(self._s.readouts().get('frameTime') or 1.0)
            r = self._s.wait(ft + margin) or {}
            return np.asarray(self._s.image()), (r.get('readouts') or self._s.readouts())

    return _PatchSession(client, raw, practice_id, **kw)


def open_patch_practice(client, allow_submit=False):
    """open_practice for PRACTICE_ID, re-wrapped as PatchSession (same verification). None when not startable."""
    HC = _HC()
    sess = HC.open_practice(client, PRACTICE_ID, log=log, allow_submit=allow_submit, max_submits=1)
    if sess is None:
        return None
    ps = PatchSession(client, sess._s, PRACTICE_ID, allow_submit=allow_submit, max_submits=1)
    ps.verify()
    ps.entry = getattr(sess, 'entry', None)
    return ps


def open_patch_sandbox(client, seed=None):
    HC = _HC()
    sb = HC.open_sandbox(client, PRACTICE_ID, log=log, seed=seed)
    ps = PatchSession(client, sb._s, PRACTICE_ID, sandbox=True)
    ps.verify()
    return ps


def make_client():
    """Patient client from SEMTWIN_URL / SEMTWIN_KEY (key never printed). Retries 429 (with Retry-After) and 503,
    never a submit."""
    url, key = os.environ.get('SEMTWIN_URL'), os.environ.get('SEMTWIN_KEY')
    if not url or not key:
        raise SystemExit('SEMTWIN_URL and SEMTWIN_KEY must be set in this environment (the key is never printed).')
    from semtwin import Client, TwinError

    class PatientClient(Client):
        """Give the server time to recover from a temporary refusal."""

        def request(self, method, path, **kwargs):
            for attempt in range(8):
                try:
                    return super().request(method, path, **kwargs)
                except TwinError as error:
                    if 'submit' in path:
                        raise
                    retryable = error.status == 503 or (error.status == 429 and error.retry_after)
                    if not retryable or attempt == 7:
                        raise
                    delay = min(float(error.retry_after or 5), 60.0)
                    print(f'Server returned {error.code}. Retrying in {delay} s.')
                    time.sleep(delay)

    return PatientClient(url, key, timeout=120)


# ==== detection and measurement: VERBATIM from unetched_film_v2_competition.py =======================================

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


def one_sign(frame, expected=None, diagnostics=False, disk=None):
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


def detect(frame, expected=None, disk=None, polarity=None):
    """Screen both polarities unless a close-up has established contrast."""
    if expected is None and disk is None:
        disk=lens_disk(frame)
        if disk is None:
            return []
    hits=[]
    for dark in ([True,False] if polarity is None else [polarity]):
        field=frame if dark else -np.asarray(frame,float)
        hits.extend((*h[:4],dark) for h in one_sign(field,expected,disk=disk))
    return sorted(hits,reverse=True)


def measure(im,hit):
    """Find half-height crossings in seven strips per edge, independently of the template width."""
    _,u,v,w,dark=hit
    if w<100:
        raise RuntimeError("Increase sampling for this square.")
    a=np.asarray(im,float)*(1 if dark else -1)
    bounds=[]; slopes=[]; spreads=[]
    for field,cross,along in ((a,u,v),(a.T,v,u)):
        for direction in (-1,1):
            positions=[]; strengths=[]
            edge=cross+direction*w/2
            # Distance increases from the film interior to adjacent patterned material.
            d=np.arange(-int(.19*w),int(.19*w)+1)
            idx=round(edge)+direction*d
            if idx.min()<0 or idx.max()>=field.shape[1]:
                raise RuntimeError("Clipped edge.")
            strips=np.array_split(field[round(along-.35*w):round(along+.35*w)],7)
            for strip in strips:
                line=ndi.gaussian_filter1d(strip.mean(axis=0)[idx],max(1.6,.009*w))
                left=line[d<-.095*w];right=line[d>.095*w]
                low,high=np.median(left),np.median(right)
                contrast=high-low
                if contrast<=max(1e-9,1.25*np.hypot(left.std(),right.std())):
                    continue
                p=(line-low)/contrast
                k=np.flatnonzero((p[:-1]<=.5)&(p[1:]>.5)&(abs(d[:-1])<.09*w))
                if len(k)!=1:
                    continue
                j=int(k[0])
                positions.append(idx[j]+direction*(.5-p[j])/(p[j+1]-p[j]))
                strengths.append(p[j+1]-p[j])
            if len(positions)<4:
                raise RuntimeError("Weak or ambiguous edge.")
            center=float(np.median(positions))
            spreads.append(float(np.median(abs(np.array(positions)-center))/w))
            slopes.append(float(np.median(strengths)))
            bounds.append(center)
    l,r,t,b=bounds
    if max(spreads)>.016 or min(r-l,b-t)<.75*w or max(r-l,b-t)>1.25*w:
        raise RuntimeError("Edge positions inconsistent.")
    return ((hit[0],(l+r)/2,(t+b)/2,(r-l+b-t)/2,dark),bounds,float(np.median(slopes)))


# ==== run =============================================================================================================

class Timing:
    def __init__(self, folder, mode):
        self.plots = []
        self.path = folder / "timing.json"
        self.start = time.perf_counter()
        self.data = dict(mode=mode, frames=0, writes_estimate=0, milestones=[], submission_sent=False)
        self.flush()

    def render(self):
        while self.plots:
            draw = self.plots.pop(0)
            try:
                draw()
            except Exception as exc:                    # noqa: BLE001
                log("Plot unavailable:", exc)
            finally:
                plt.close("all")

    def flush(self):
        self.data["local_elapsed_s"] = round(time.perf_counter() - self.start, 3)
        self.path.write_text(json.dumps(self.data, indent=2), encoding="utf8")

    def mark(self, label, ro=None):
        elapsed = round(time.perf_counter() - self.start, 3)
        if ro is not None:
            self.data["last_instrument_t_s"] = ro.get("t")
        self.data["milestones"].append(dict(step=label, local_s=elapsed,
                                            instrument_t_s=self.data.get("last_instrument_t_s")))
        self.flush()
        log(f"[{elapsed:.1f} s elapsed] {label}")

    def budget(self, s, label):
        run = s.state().get("run") or {}
        record = {k: run.get(k) for k in ("time_used", "actions_used", "attempts_used")}
        self.data[label] = record
        self.flush()
        t, a, n = record.values()
        log(f"{label}: server time_used={t} s, actions={a}, attempts={n}")
        return record


def run(s, folder, args, timer, frames_dir=None):
    """Baseline workflow (unchanged order): reset -> lens overview -> square survey -> candidate close-ups ->
    focus probes -> 2 x 4 edge measurements -> checks -> optional answer. ``args`` needs .inspect and .submit."""
    frames_dir = Path(frames_dir or folder)
    result = dict(stage='start')
    timer.budget(s, "at_start")
    schema = {c["key"]: c for c in s.schema()["controls"]}
    required = {"focus", "mag", "stageX", "stageY", "detector"}
    if required - schema.keys():
        raise RuntimeError(f"Controls unavailable: {required-schema.keys()}")

    def clamp(k, v):
        return float(np.clip(v, schema[k]["min"], schema[k]["max"]))

    def change(**settings):
        timer.data["writes_estimate"] += len(settings)
        result_ = s.set(**settings)
        if result_ and (result_.get("errors") or result_.get("ok") is False):
            raise RuntimeError(f"Control refused: {result_}")

    def move(x, y, mag):
        if any(abs(clamp(k, v)-v) > 1e-10 for k, v in (("stageX", x), ("stageY", y))):
            raise RuntimeError("Candidate beyond stage limits.")
        change(stageX=float(x), stageY=float(y), mag=int(clamp("mag", mag)))
        s.wait(.4)

    seen = set()

    def live():
        ro = s.readouts()
        if ro["scan"]["frozen"]:
            log("Frozen scan detected. Trying to resume.")
            actions = s.schema().get("actions", [])
            keys = [a if isinstance(a, str) else a.get("key", a.get("id", a.get("name"))) for a in actions]
            control = next((k for k in ("frozen", "freeze", "scanFrozen") if k in schema), None)
            action = next((k for k in ("unfreeze", "resumeScan", "toggleFreeze", "freeze") if k in keys), None)
            if control:
                change(**{control: False})
            elif action:
                timer.data["writes_estimate"] += 1
                s.act(action)
            s.wait(.4)
            ro = s.readouts()
            if ro["scan"]["frozen"]:
                raise RuntimeError("Open this run in the viewer and switch Freeze off until LIVE appears. "
                                   "Rerun without restarting.")
        return ro

    previous = None

    def capture(name, pair=False):
        nonlocal previous
        # With unchanged controls consecutive acquisitions need no extra wait.
        if previous is not None and name.startswith("size_") and int(name.split("_")[2]) > 0:
            start = previous
        else:
            start = live() if previous is None or name.startswith(("overview", "survey", "candidate")) else previous
            s.wait(min(60., start["frameTime"]+.15))
        frames = []
        for _ in range(2 if pair else 1):
            for attempt in range(3):
                im, ro = s.acquire()
                timer.data["frames"] += 1
                if ro["scan"]["frozen"]:
                    live()
                    continue
                digest = hashlib.sha256(im.tobytes()).digest()
                if digest not in seen and ro["scan"]["frame"] > start["scan"]["frame"]:
                    seen.add(digest)
                    break
                s.wait(min(60., ro["frameTime"]+.15))
            else:
                raise RuntimeError("No fresh pixels or frame counter stalled. Verify LIVE in the viewer.")
            if any(abs(ro["stage"].get(k, 0)) > 1e-5 for k in ("rot", "tilt")):
                raise RuntimeError("Stage still tilted or rotated.")
            if ro.get("touchAlarm"):
                raise RuntimeError("Touch alarm active.")
            frames.append(im.copy())
            start = ro
        previous = ro
        timer.mark(name, ro)
        im = np.mean(frames, axis=0)
        np.save(frames_dir/(name+".npy"), im.astype(np.float32))
        (frames_dir/(name+".json")).write_text(json.dumps(ro, indent=2), encoding="utf8")
        return im, ro

    # ---- phase 1: geometry reset, BSE, 200x at the origin --------------------------------------------------------
    live()
    base = dict(tilt=0, rot=0, srot=0, bsX=0, bsY=0, reduced=False, tvScan=False)
    change(**{k: v for k, v in base.items() if k in schema})
    s.wait(.4)
    current = s.get()
    for k, v in base.items():
        if abs(current.get(k, v)-v) > 1e-6:
            raise RuntimeError(f"Could not reset {k}.")
    change(detector="bse", **{k: clamp(k, v) for k, v in (("dwell", 3e-6), ("hv", 5000)) if k in schema})
    move(0, 0, 200)
    wd = s.readouts()["stage"]["wd"]
    change(focus=clamp("focus", wd))
    tiles, candidates = [], []

    # ---- phase 2: metalens overview -------------------------------------------------------------------------------
    log("Locating the circular metalens using BSE overview scans.")
    lens = None
    # Start at the instrument origin. Wider overlapping views recover an offset disk.
    positions = [(0, 0, 200)]+[(dx, dy, 100) for dx, dy in
                               [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (-1, 1), (1, -1), (-1, -1)]]
    visited = set()
    for i, (dx, dy, m) in enumerate(positions):
        pos = (clamp("stageX", dx*550e-6), clamp("stageY", dy*475e-6), m)
        if pos in visited:
            continue
        visited.add(pos)
        if i:
            move(*pos)
        im, ro = capture(f"overview_{i}", True)
        disk = lens_disk(im)
        if disk:
            u, v, r = disk
            lens = location(im, ro, (0, u, v, r, False))
            break
    if lens is None:
        raise RuntimeError("No complete circular lens detected. Inspect overview files. No submission.")
    lx, ly, lr = lens
    log(f"Lens center ({lx*1e6:.1f}, {ly*1e6:.1f}) um, diameter {2*lr*1e6:.1f} um.")
    result.update(stage='lens', lens_m=dict(x=lx, y=ly, radius=lr))
    (folder/"lens.json").write_text(json.dumps(dict(x_m=lx, y_m=ly, radius_m=lr)))

    def draw_lens(im=im, disk=disk):
        fig, ax = plt.subplots(figsize=(9, 7))
        show(ax, im, "Detected metalens")
        mark(ax, disk)
        fig.savefig(folder/"lens.png", dpi=140)
        plt.close(fig)

    timer.plots.append(draw_lens)

    # ---- phase 3: square survey -----------------------------------------------------------------------------------
    def search(im, ro):
        n = len(tiles)
        tiles.append((im, ro))
        for hit in detect(im, disk=project_disk(im, ro, lens)):
            x, y, w = location(im, ro, hit)
            if all(abs(clamp(k, v)-v) < 1e-10 for k, v in (("stageX", x), ("stageY", y))):
                candidates.append((hit[0], n, hit, x, y, w))
    if ro["mag"] >= 180:
        search(im, ro)
    if not candidates:
        # Choose magnification from the measured diameter and actual field width.
        base_mag = ro["mag"]*ro["hfw"]/(3.45*lr)
        move(lx, ly, round(base_mag))
        im, ro = capture("survey_full", True)
        search(im, ro)
    if not candidates:
        log("No clear square in the overview. Scanning nine overlapping sections.")
        for i, (dx, dy) in enumerate((a, b) for b in (1, 0, -1) for a in (1, 0, -1)):
            move(clamp("stageX", lx+dx*.66*lr), clamp("stageY", ly+dy*.66*lr), round(base_mag*2.55))
            im, ro = capture(f"survey_{i}", True)
            search(im, ro)
    ranked = []
    for row in sorted(candidates, key=lambda row: row[0]+(.10 if not row[2][4] else 0), reverse=True):
        _, _, _, x, y, w = row
        if all(np.hypot(x-t[3], y-t[4]) > .65*max(w, t[5]) for t in ranked):
            ranked.append(row)
        if len(ranked) == 8:
            break

    def draw_survey():
        grid = int(np.ceil(np.sqrt(len(tiles))))
        fig, axs = plt.subplots(grid, grid, squeeze=False, figsize=(10, 8) if grid == 1 else (14, 11),
                                layout="constrained")
        for n, (im, ro) in enumerate(tiles):
            show(axs.flat[n], im, f"Survey {n}", [(i, r[2]) for i, r in enumerate(ranked, 1) if r[1] == n])
            mark(axs.flat[n], project_disk(im, ro, lens))
        for ax in axs.flat[len(tiles):]:
            ax.axis("off")
        fig.savefig(folder/"survey.png", dpi=160)
        plt.close(fig)
    timer.plots.append(draw_survey)
    with (folder/"candidates.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "tile", "score", "x_m", "y_m", "side_m", "darker_inside"])
        for i, (score, n, hit, x, y, w) in enumerate(ranked, 1):
            writer.writerow([i, n, score, x, y, w, hit[4]])
            log(f"#{i}  X {x*1e6:.2f}  Y {y*1e6:.2f}  side ~{w*1e6:.1f} um")
    result.update(stage='survey', n_tiles=len(tiles), n_candidates=len(ranked))
    if not ranked:
        log("No clear squares. Inspect survey.png before changing detection thresholds.")
        result['stopped'] = 'no candidate squares'
        return result

    # ---- phase 4: candidate close-ups -----------------------------------------------------------------------------
    # Inspect up to three candidates, then return to the selected one.
    reviews = {}
    closeups = {}
    for rank, (_, n, hit, x, y, w) in enumerate(ranked[:args.inspect], 1):
        survey_ro = tiles[n][1]
        mag = int(round(survey_ro["mag"]*survey_ro["hfw"]/(4*w)))
        move(x, y, mag)
        b, br = capture(f"candidate_{rank}_bse", True)
        refined = []
        for image, info in ((b, br),):
            hits = detect(image, w/info["pixel"])
            if hits:
                refined.append((hits[0], location(image, info, hits[0])))
        boxes = []
        if refined:
            best, (cx, cy, side) = max(refined)
            boxes = [(rank, best)]
            reviews[rank] = (cx, cy, side, mag, best[4])
            closeups[rank] = (b, br, best)

        def draw_zoom(b=b, rank=rank, boxes=boxes):
            fig, ax = plt.subplots(figsize=(7, 5), layout="constrained")
            show(ax, b, f"#{rank} BSE", boxes)
            fig.savefig(folder/f"candidate_{rank}.png", dpi=140)
            plt.close(fig)
        timer.plots.append(draw_zoom)
        if refined:
            log(f"Candidate {rank} confirmed at higher magnification.")
            # Skip weaker alternatives only for a clear bright, square, size-consistent match.
            rivals = [r[0] for r in ranked[rank:] if not r[2][4]]
            if (not hit[4] and not best[4] and hit[0] >= .95 and best[0] >= .99
                    and abs(side/w-1) < .15 and max(rivals, default=0) < hit[0]-.10):
                try:
                    _, _, q = measure(b, best)
                except RuntimeError:
                    continue
                if q > .04:
                    log("Strong bright match. Skipping lower-ranked candidates.")
                    break
    result.update(stage='candidates', confirmed=sorted(reviews))
    if not reviews:
        log("No square detected again at higher magnification. No submission.")
        result['stopped'] = 'no candidate confirmed'
        return result
    rank = next(iter(reviews))
    if len(reviews) > 1:
        timer.render()
        log("Multiple squares. Check candidate images before spending an answer.")
        try:
            choice = input(f"Select {list(reviews)} or Enter to stop: ").strip()
        except EOFError:
            choice = ''
        log(f"Choice: {choice!r}")
        if not choice.isdigit() or int(choice) not in reviews:
            result['stopped'] = 'several candidates, none selected'
            return result
        rank = int(choice)

    # ---- phase 5: focus probes ------------------------------------------------------------------------------------
    x, y, w, mag, polarity = reviews[rank]
    result.update(rank=rank, target_m=dict(x=x, y=y, side=w), mag=mag, polarity="dark" if polarity else "bright")
    move(x, y, mag)
    wd = s.readouts()["stage"]["wd"]
    trials = []
    saved = {}

    def evaluate(off, im, ro, hit):
        try:
            _, _, score = measure(im, hit)
        except RuntimeError:
            return
        if not ro.get("charging"):
            trials.append((score, ro["focus"]))
            saved[ro["focus"]] = (im, ro, off)
            log(f"Focus {ro['focus']*1000:.4f} mm   edge score {score:.4f}")

    # The overview candidate close-up was already acquired near working distance.
    b, br, best = closeups[rank]
    if abs(br["focus"]-wd) < 2e-6 and np.hypot(x-br["stage"]["x"], y-br["stage"]["y"]) < .10*w:
        evaluate(0, b, br, best)

    def probe(off):
        target = clamp("focus", wd+off*1e-6)
        if any(abs(f-target) < 1e-9 for f in saved):
            return
        change(focus=target)
        im, ro = capture(f"focus_{off}", True)
        hits = detect(im, w/ro["pixel"], polarity=polarity)
        if hits:
            evaluate(off, im, ro, hits[0])
    if not trials:
        probe(0)
    probe(-50)
    if len(trials) == 2 and trials[1][0] > 1.04*trials[0][0]:
        probe(-100)
    else:
        probe(50)
        if trials and max(trials)[1] > wd+30e-6:
            probe(100)
    if len(trials) < 3 or max(trials)[0] < .045:
        for off in (50, -100, -20, 20, 100):
            probe(off)
            if len(trials) >= 3 and max(trials)[0] >= .045:
                break
    if len(trials) < 2:
        raise RuntimeError("Too few usable focus measurements.")
    best = max(trials)[0]
    focus = min((f for score, f in trials if score >= .95*best), key=lambda f: abs(f-wd))
    ref, ref_ro, ref_off = saved[focus]
    if abs(previous['focus']-focus) > 1e-10:
        change(focus=float(focus))
    # Only reuse a centered focus pair, never count the same pair twice.
    reuse = (ref_off != 0 and ref_ro["mag"] == previous["mag"] and
             np.hypot(ref_ro["stage"]["x"]-x, ref_ro["stage"]["y"]-y) < .01*w)
    timer.data["reused_focus_offset_um"] = ref_off if reuse else None
    result.update(stage='focus', focus_m=focus, focus_trials=[[float(sc), float(f)] for sc, f in trials])

    # ---- phase 6: measurements at two magnifications --------------------------------------------------------------
    rows = []
    panels = []
    with (folder/"measurements.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["mag", "frame", "width_um", "height_um", "mean_um", "axis_difference_pct", "sharpness",
                         "accepted"])
        for level, factor in enumerate((1.0, 1.45)):
            if level:
                move(x, y, round(mag*factor))
            count = 0
            for i in range(4):
                if level == 0 and i == 0 and reuse:
                    im, ro = ref, ref_ro
                    log("Using the selected focus image pair for measurement 1.")
                else:
                    im, ro = capture(f"size_{level}_{i}", True)
                px = ro["pixel"]
                hits = detect(im, w/px, polarity=polarity)
                if not hits:
                    log("No matching square in this frame.")
                    continue
                try:
                    hit, edges, quality = measure(im, hits[0])
                except RuntimeError as exc:
                    log(exc)
                    continue
                l, r, t, b = edges
                width, height = (r-l)*px, (b-t)*px
                size = (width+height)/2
                delta = abs(width-height)/size
                valid = bool(delta <= .025 and abs(size/w-1) < .18 and not ro.get("charging")
                             and quality > .016 and abs(ro["stage"]["tilt"]) < 1e-5)
                writer.writerow([ro["mag"], ro["scan"]["frame"], width*1e6, height*1e6, size*1e6, delta*100,
                                 quality, valid])
                f.flush()
                log(f"{ro['mag']:.0f}x | width {width*1e6:.3f} um | height {height*1e6:.3f} um | accepted {valid}")
                if valid:
                    rows.append((level, ro["mag"], width, height, size))
                    if count == 0:
                        panels.append((im, edges, ro["mag"], width, height))
                    count += 1
                    if count >= 2:
                        break
    if not rows:
        raise RuntimeError("No reliable side measurements. Inspect the candidate images.")

    # ---- phase 7: answer ------------------------------------------------------------------------------------------
    size = float(np.median([r[4] for r in rows]))
    spread = float(np.ptp([r[4] for r in rows])/size)
    passed = bool(len(rows) == 4 and len(set(r[1] for r in rows)) == 2 and spread <= .02)
    record = dict(value_m=size, side_um=size*1e6, range_pct=spread*100, passed=passed,
                  polarity="dark" if polarity else "bright", focus_m=focus)
    (folder/"measurement.json").write_text(json.dumps(record, indent=2))
    result.update(stage='measured', measurement=record,
                  rows=[dict(level=r[0], mag=float(r[1]), width_m=r[2], height_m=r[3], size_m=r[4]) for r in rows])

    def draw_final():
        fig, axes = plt.subplots(1, len(panels), squeeze=False, figsize=(6*len(panels), 5), layout="constrained")
        for ax, (image, (l, r, t, b), m, ww, hh) in zip(axes.flat, panels):
            show(ax, ndi.gaussian_filter(image, 1.5), f"{m:.0f}x | {ww*1e6:.3f} x {hh*1e6:.3f} um")
            ax.add_patch(Rectangle((l, t), r-l, b-t, fill=False, ec="orange", lw=1.3))
        fig.suptitle(f"Estimated side {size*1e6:.3f} um | range {spread*100:.2f}%")
        fig.savefig(folder/"final.png", dpi=150)
        plt.close(fig)
    timer.plots.append(draw_final)
    log(f"Estimated side {size*1e6:.4f} um. Submission value = {size:.10g} m")
    if not passed:
        raise RuntimeError("Need two accepted measurements at each zoom and <=2% total range. No answer sent.")
    if not args.submit:
        log("Review only. No answer sent.")
        result['stopped'] = 'review only (no --submit-practice)'
        return result
    timer.budget(s, "before_submission")
    timer.mark("Submitting one practice answer")
    timer.data["writes_estimate"] += 1
    timer.data["submission_sent"] = True
    timer.flush()
    verdict = s.submit(value=size)
    timer.data["seconds_to_verdict"] = round(time.perf_counter()-timer.start, 3)
    timer.mark("Verdict received")
    (folder/"verdict.json").write_text(json.dumps(verdict, indent=2, default=str), encoding="utf8")
    log("Verdict:", verdict)
    log("SUCCESS" if verdict.get("correct") else
        "Not accepted. Check reason and attempts_left. No automatic resubmission.")
    result.update(stage='submitted', verdict=verdict)
    try:
        timer.budget(s, "after_submission")
    except Exception as exc:                            # noqa: BLE001
        log("Final counters unavailable after solve. See before_submission.", type(exc).__name__)
    return result


# ==== replay (offline) ================================================================================================

def replay(source, root=None):
    """Evaluate old survey tiles or a prior run ZIP locally without using actions."""
    import io
    import zipfile
    from contextlib import nullcontext
    output = Path(root or os.path.join(ROOT, 'hunt_runs')) / TASK / datetime.now().strftime("replay_%Y%m%d_%H%M%S")
    output.mkdir(parents=True)
    results = []
    with (zipfile.ZipFile(source) if source.is_file() else nullcontext(None)) as z:
        paths = z.namelist() if z else list(source.rglob("*.npy"))

        def load(path):
            return z.read(path.as_posix()) if z else path.read_bytes()
        files = sorted(map(Path, paths))
        meta = next((q for q in files if q.name == "lens.json"), None)
        if meta is None and not z:
            cand = [source / "lens.json", source.parent / "lens.json"]
            meta = next((q for q in cand if q.exists()), None)
        lens = None
        if meta:
            info = json.loads(load(meta))
            lens = (info["x_m"], info["y_m"], info["radius_m"])
        for path in files:
            if path.suffix != ".npy" or not path.stem.startswith(("survey_", "overview_")):
                continue
            im = np.load(io.BytesIO(load(path)), allow_pickle=False).astype(float)
            ro = json.loads(load(path.with_suffix(".json")))
            if ro["scan"]["frozen"]:
                continue
            disk = project_disk(im, ro, lens) if lens and path.stem.startswith("survey_") else lens_disk(im)
            hits = detect(im, disk=disk) if disk else []
            print(path.stem, "square detected" if hits else "no matching square")
            if hits:
                results.append((hits[0][0], path.stem, *location(im, ro, hits[0])))
                fig, ax = plt.subplots(figsize=(10, 8), layout="constrained")
                show(ax, im, path.stem, [(1, hits[0])])
                mark(ax, disk)
                fig.savefig(output/(path.stem+".png"), dpi=140)
                plt.close(fig)
    with (output/"results.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["score", "source", "x_m", "y_m", "side_m"])
        for row in sorted(results, reverse=True):
            writer.writerow(row)
            print("%s: X %.2f, Y %.2f, side ~%.2f um" % (row[1], *(v*1e6 for v in row[2:])))
    if not results:
        print("No matching squares in overview or survey frames.")
    print("Offline results:", output)
    return output


# ==== entry point =====================================================================================================

def _prepare_frames_dir(folder):
    frames = Path(folder) / 'frames'
    frames.mkdir(parents=True, exist_ok=True)
    for p in frames.iterdir():                          # only this script's own frame files
        if p.is_file() and p.suffix in ('.npy', '.json'):
            p.unlink()
    return frames


def solve(client, submit=False, sandbox=False, inspect=3, seed=None, root=None):
    """Practice (or sandbox) run. ``root``: output parent dir (default <repo>/hunt_runs; files go to
    <root>/patch_unetched/). Returns dict(result, summary, session) or None when the practice could not be opened."""
    global LOG
    HC = _HC()
    rl = HC.RunLog(TASK, root=root)
    LOG = rl
    folder = Path(rl.dir)
    try:
        log(f'{PRACTICE_ID}: {"sandbox (no answer)" if sandbox else "practice"}'
            + (', ONE answer allowed' if submit and not sandbox else ', no answer'))
        try:
            task = client.challenge(PRACTICE_ID)
            log(task.get('brief', ''))
        except Exception as exc:                        # noqa: BLE001
            log('brief unavailable:', exc)
        if sandbox:
            sess = open_patch_sandbox(client, seed=seed)
        else:
            sess = open_patch_practice(client, allow_submit=bool(submit))
            if sess is None:
                rl.save(stopped='practice not opened')
                return None
        log('Results folder:', folder)
        timer = Timing(folder, 'sandbox' if sandbox else 'practice')
        args = argparse.Namespace(inspect=int(inspect), submit=bool(submit) and not sandbox)
        result = None
        try:
            timer.mark('Connected')
            result = run(sess, folder, args, timer, frames_dir=_prepare_frames_dir(folder))
        except (RuntimeError, HC.Stop) as exc:
            if isinstance(exc, HC.SafetyError):
                raise
            log('Stopped:', exc)
            rl.summary['stopped'] = str(exc)
        finally:
            timer.flush()
            timer.render()
            log('Local duration (s):', timer.data.get('seconds_to_verdict', timer.data['local_elapsed_s']))
            log('Frames acquired:', timer.data['frames'], '| Timing report:', timer.path)
            try:
                rl.summary['run_state'] = (sess.state() or {}).get('run')
            except Exception:                           # noqa: BLE001
                pass
            rl.summary.update(result=result, writes=sess.writes, frames=timer.data['frames'],
                              milestones=timer.data['milestones'], session=sess.id)
            if result and result.get('stopped'):
                rl.summary.setdefault('stopped', result['stopped'])
            log('summary:', rl.save())
            sess.close()
        return dict(result=result, summary=rl.summary, session=sess)
    finally:
        LOG = print


def build_parser():
    ap = argparse.ArgumentParser(allow_abbrev=False,
                                 description='PRACTICE-ONLY unetched-film solver for ' + PRACTICE_ID +
                                             ' (default: find + measure, no answer).')
    g = ap.add_mutually_exclusive_group()
    g.add_argument('--submit-practice', action='store_true', help='send ONE practice answer if all checks pass')
    g.add_argument('--sandbox', action='store_true', help='unscored sandbox session, never answers')
    g.add_argument('--replay', type=Path, help='analyse a saved ZIP or results folder offline (no server)')
    ap.add_argument('--inspect', type=int, choices=range(1, 9), default=3,
                    help='number of candidates to zoom into (default 3)')
    ap.add_argument('--seed', type=int, default=None, help='sandbox seed')
    return ap


def main(argv=None):
    _purge_helper_modules()
    a = build_parser().parse_args(argv)
    if a.replay:
        replay(a.replay)
        return 0
    HC = _HC()
    client = make_client()
    try:
        from semtwin import TwinError
    except Exception:                                   # noqa: BLE001
        TwinError = RuntimeError                        # noqa: N806
    try:
        r = solve(client, submit=a.submit_practice, sandbox=a.sandbox, inspect=a.inspect, seed=a.seed)
        return 0 if r and r.get('result') and r['result'].get('stage') in ('measured', 'submitted') else 1
    except HC.SafetyError as e:
        print(f'SAFETY STOP: {e}')
        return 3
    except TwinError as e:
        print(f'server refused: {getattr(e, "status", "")} {getattr(e, "code", "")}: {getattr(e, "detail", e)}')
        return 2
    except KeyboardInterrupt:
        print('Interrupted. Check the run status before retrying.')
        return 130
    finally:
        try:
            client.close()
        except Exception:                               # noqa: BLE001
            pass


def _in_ipython():
    try:
        return __IPYTHON__                              # noqa: F821
    except NameError:
        return False


if __name__ == '__main__':
    rc = main()
    if not _in_ipython():
        sys.exit(rc)
