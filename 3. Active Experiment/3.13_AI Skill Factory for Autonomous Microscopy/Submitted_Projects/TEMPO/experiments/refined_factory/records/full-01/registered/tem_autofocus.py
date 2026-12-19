"""Simulator skill. The generated numerical planner only receives offset and contrast lists."""
import numpy as np
from autoscript_tem_microscope_client.enumerations import CameraType as C
SKILL = dict(name="tem_autofocus",task="tem_autofocus",instrument="TEM",description="History-based contrast search",parameters={})

def choose(xs, ys):
    n = len(xs)
    coarse = [-3000, -2000, -1000, 0, 1000, 2000, 3000]
    if n < 7:
        return (coarse[n], False)
    best_i = 0
    best_v = ys[0]
    for i in range(7):
        if ys[i] < best_v:
            best_v = ys[i]
            best_i = i
    cb = xs[best_i]
    c1 = cb - 300
    c2 = cb + 300
    c3 = cb - 600
    c4 = cb + 600
    if c1 < -3800:
        c1 = -3800
    if c2 > 3800:
        c2 = 3800
    if c3 < -3800:
        c3 = -3800
    if c4 > 3800:
        c4 = 3800
    if n < 11:
        cands = [c1, c2, c3, c4]
        return (cands[n - 7], False)
    best_i = 0
    best_v = ys[0]
    for i in range(11):
        if ys[i] < best_v:
            best_v = ys[i]
            best_i = i
    fb = xs[best_i]
    f1 = fb - 80
    f2 = fb + 80
    f3 = fb - 160
    f4 = fb + 160
    if f1 < -3800:
        f1 = -3800
    if f2 > 3800:
        f2 = 3800
    if f3 < -3800:
        f3 = -3800
    if f4 > 3800:
        f4 = 3800
    if n < 15:
        cands = [f1, f2, f3, f4]
        return (cands[n - 11], False)
    best_i = 0
    best_v = ys[0]
    for i in range(len(xs)):
        if ys[i] < best_v:
            best_v = ys[i]
            best_i = i
    bx = xs[best_i]
    left_y = 0.0
    right_y = 0.0
    have_left = 0
    have_right = 0
    for i in range(len(xs)):
        if abs(xs[i] - (bx - 80)) < 1:
            left_y = ys[i]
            have_left = 1
        if abs(xs[i] - (bx + 80)) < 1:
            right_y = ys[i]
            have_right = 1
    if have_left == 1 and have_right == 1:
        denom = left_y - 2.0 * best_v + right_y
        if denom > 1e-05 or denom < -1e-05:
            delta = 40.0 * (left_y - right_y) / denom
            est = bx + delta
            if est < -3800:
                est = -3800
            if est > 3800:
                est = 3800
            return (est, True)
    return (bx, True)

def run(m, **params):
    f=m.optics.focusing.tem
    initial,brightness=f.defocus,m.optics.intensity
    xs,ys=[],[]
    try:
        m.optics.intensity=.50
        for _ in range(18):
            offset,done=choose(xs[:],ys[:])
            if type(offset) not in (int,float) or not -3800<=offset<=3800 or type(done)!=bool:
                raise ValueError('Invalid planner output')
            if done:
                if len(xs)<3: raise ValueError('Insufficient measurements')
                f.defocus=float(initial+offset*1e-9)
                return dict(defocus_m=f.defocus,frames=len(xs))
            if len(xs)>=17 or any(abs(offset-x)<.01 for x in xs):
                raise ValueError('Duplicate or excess measurement')
            f.defocus=float(initial+offset*1e-9)
            a=m.acquisition.acquire_camera_image(C.BM_CETA,512,.2).data[64:-64,64:-64]
            if not np.isfinite(a).all() or a.mean()<=0 or a.std()<=0:
                raise ValueError('Invalid contrast')
            xs.append(float(offset))
            ys.append(float(a.std()/a.mean()))
    except Exception:
        f.defocus=initial
        raise
    finally:
        m.optics.intensity=brightness
