"""Second, opt-in field. Never edits the S1 observations or Q3 decisions."""
import numpy as np
import cv2 as cv
from mechanics import mechanics,slope

def high_band(a):
    # Fine detail may be noise OR real texture. Use only to choose a solver path.
    x=a.astype('f')
    return float((x-cv.GaussianBlur(x,(5,5),.8)).std()/max(1,x.std()))


def solve(ref,cur,f,window,threads=4,calibrate=True):
    from strain_maps.refine import refine
    from time import perf_counter
    from numba import config
    threads=min(threads,config.NUMBA_NUM_THREADS)
    start=perf_counter()
    valid=f['valid']
    shift=np.float32(f['offset_px'])
    seed=np.nan_to_num(f['uv']-shift)
    fine=high_band(ref),high_band(cur)
    noisy=max(fine)>.34 and abs(fine[0]-fine[1])>.055
    a,b=ref,cur
    if noisy:
        # Keep the original raw CNN measurement and all focus warnings available.
        a,b=[cv.GaussianBlur(im.astype('f'),(0,0),1.6) for im in (ref,cur)]
        seed=cv.medianBlur(seed,3)
    subset=36 if noisy else 20
    if noisy:
        # Keep the aperture fixed so variation reflects sampling and initialization.
        # These overlapping fits measure repeatability, not absolute accuracy.
        alt,quality,_,alt_change=refine(a,b,seed,steps=8,stride=3,threads=threads,radius=subset)
        seed=cv.medianBlur(np.nan_to_num(f['uv']-shift),5)
    uv,score,_,change=refine(a,b,seed,steps=10 if noisy else 8,stride=2 if noisy else 1,
                             threads=threads,radius=subset)
    if noisy:
        disparity=np.linalg.norm(uv-alt,axis=-1)
        f.update(dic_repeat_px=disparity)
    uv+=shift
    good=valid&np.isfinite(score)&np.isfinite(change)&np.isfinite(uv).all(-1)
    # Refuse to pass a coarse or failed solve as a confidence-screened strain.
    delta=np.linalg.norm(uv-f['uv'],axis=-1)
    safe=good&(score>=.9)&(change<=.05)&(delta<=.5)
    safe&=(f['flags']&7)==0
    safe&=~f['visual_sites']
    if noisy:
        stable=good&(score>.85)&(quality>.85)&(disparity<.10)&(change<.05)&(alt_change<.06)
        stable&=cv.erode(valid.astype('u1'),np.ones((3,3),'u1'),borderValue=0,borderType=cv.BORDER_CONSTANT)>0
        stable&=((f['flags']&3)==0)&~f['visual_sites']
        if f['scan_state']=='suspect':
            stable[:]=False
        f['dic_stable']=cv.erode(stable.astype('u1'),window,borderType=cv.BORDER_CONSTANT,borderValue=0).astype(bool)
    if noisy or not f['total_ok'] or f['scan_state']=='suspect':
        safe[:]=False
    radius,shape=int(f['strain_radius']),str(f['strain_shape'])
    result=mechanics(*slope(np.nan_to_num(uv),good,10,radius,shape))
    ok=cv.erode(safe.astype('u1'),window,borderType=cv.BORDER_CONSTANT,borderValue=0).astype(bool)
    f.update(dic_subset_radius=subset,dic_uv=np.where(good[...,None],uv,np.nan),dic_score=np.where(good,score,np.nan),
             dic_change=change,dic_delta=delta,dic_strain=result['strain'],dic_shear=result['max_shear'],
             dic_checked=ok,dic_coarse=noisy)
    if 'uv_um' in f:
        f['dic_uv_um']=f['dic_uv']*f['pixel_um']
    calibrated=''
    if calibrate and (radius,shape)==(2,'square') and int(f.get('depth',1))==1:
        from .calibration import score as assess,allowed
        supported=allowed(f)
        confidence=np.where(supported,assess(f),np.nan)
        f.update(checked_confidence=confidence,s1_checked=confidence>=.80)
        calibrated=int(f['s1_checked'].sum())
    from .periodic import diagnose
    diagnostic=diagnose(ref,cur,f)
    return dict(**diagnostic,s1_checked_sites=calibrated,dic_stable_sites=int(f['dic_stable'].sum()) if noisy else '',dic_method='coarse' if noisy else 'affine',dic_sites=int(ok.sum()),
                dic_ms=round(1000*(perf_counter()-start),2))

