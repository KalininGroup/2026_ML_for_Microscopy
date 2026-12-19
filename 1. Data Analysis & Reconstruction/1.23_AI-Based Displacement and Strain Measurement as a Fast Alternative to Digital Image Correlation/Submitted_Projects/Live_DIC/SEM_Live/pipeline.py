"""Stateful pair analysis. Public outputs use NaN to mark unavailable measurements."""
from time import perf_counter
import numpy as np
import cv2 as cv
from motion import Motion, coords, sample
from quality import Quality
from mechanics import supported, compose, slope, mechanics, side_jumps, split_diagnostic
from baselines import support, affine_dic

JUMP_THRESHOLD=.12
LOST_THRESHOLD=.50
USABLE_THRESHOLD=.75


def cpu(threads=4,mode='AB'):
    if threads<1:
        raise ValueError('threads must be positive')
    cv.setNumThreads(threads)
    cv.ocl.setUseOpenCL(False)
    import torch
    torch.set_num_threads(threads)


def inputs(frame,roi):
    if frame.ndim!=2 or min(frame.shape)<96 or frame.dtype!=np.float32 or not np.isfinite(frame).all():
        raise ValueError('Expected finite float32 grayscale image of at least 96 x 96')
    if roi is None:
        return np.ones(frame.shape,'u1')
    if roi.shape!=frame.shape:
        raise ValueError('ROI dimensions differ')
    return (roi!=0).astype('u1')


class Pipeline:
    def __init__(self,mode,pitch=5,*,barriers=True,retries=0,diagnostic=False,
                 finite=True,plane_strain=False):
        if pitch not in (5,10,20) or not 0<=retries<=64:
            raise ValueError('pitch must be 5/10/20, retries 0..64')
        if mode=='B' and (retries or diagnostic):
            raise ValueError('Classical corrections and split checks are A-only')
        self.mode,self.pitch=mode,pitch
        self.net,self.quality=Motion(mode,pitch),Quality(mode)
        self.barriers,self.retries=barriers,retries
        self.diagnostic,self.finite,self.plane_strain=diagnostic,finite,plane_strain
        self.ref=None

    def reference(self,frame,roi=None):
        self.r0=inputs(frame,roi)
        self.ref=frame
        self.net.reference(frame,self.r0)
        self.persistence=None

    def process(self,frame,roi=None,history=None):
        if self.ref is None:
            raise RuntimeError('Set a reference first')
        t=perf_counter()
        r1=inputs(frame,roi)
        p=self.pitch
        raw,seed,z,_=self.net.estimate(frame,r1,history)
        t1=perf_counter()
        confidence,jp,lost,usable,orientation=self.quality.predict(raw,seed,z,p)
        geometry=supported(self.r0,r1,raw,p)
        textured=(z[...,6]>.005)&(z[...,7]>.005)
        candidate=(jp>=JUMP_THRESHOLD)&geometry&textured
        # A raw candidate is still exported in the probability map. Require
        # multiple spatial votes before declaring a barrier.
        votes=cv.boxFilter(candidate.astype('u1'),-1,(5,5),normalize=False,borderType=cv.BORDER_CONSTANT)
        candidate &= votes>=3
        if self.persistence is None:
            self.persistence=np.zeros_like(jp,dtype='i4')
        self.persistence=np.where(candidate,self.persistence+1,0)
        radius=int(np.ceil(14/p))
        barrier=cv.dilate(candidate.astype('u1'),np.ones((2*radius+1,)*2,'u1')).astype(bool)
        if not self.barriers:
            barrier[:]=False
        reason=((~geometry).astype('u1')+2*(~textured).astype('u1')+
                4*(lost>=LOST_THRESHOLD).astype('u1')+8*(usable<USABLE_THRESHOLD).astype('u1')+
                16*barrier.astype('u1'))
        pre=reason==0
        out=dict(raw_uv=raw,seed_uv=seed,confidence_raw=confidence,jump_probability=jp,
                 lost_probability=lost,usable_probability=usable,candidate=candidate,
                 persistence=self.persistence,barrier=barrier,pre_valid=pre,geometry=geometry,
                 orientation=orientation,correlation=z[...,8])
        if self.diagnostic:
            out['split_gain']=split_diagnostic(raw,geometry&textured,p)
        t2=perf_counter()
        attempted=np.zeros_like(pre)
        recovered=np.zeros_like(pre)
        uv=raw.copy()
        if self.retries:
            eligible=(reason==8)&support(self.r0,26)[::p,::p]&support((~barrier).astype('u1'),int(np.ceil(26/p)))
            iy,ix=np.where(eligible)
            if len(ix):
                keep=np.argsort(-usable[iy,ix])[:self.retries]
                iy,ix=iy[keep],ix[keep]
                pts=np.column_stack([ix,iy]).astype('f')*p
                fit=affine_dic(self.ref,frame,r1,pts,workers=1)
                ok=fit['dic_valid']&(fit['dic_zncc']>.93)
                attempted[iy,ix]=True
                recovered[iy[ok],ix[ok]]=True
                uv[iy[ok],ix[ok]]=fit['dic_uv'][ok]
        t3=perf_counter()
        valid=pre|recovered
        out['jump'],out['normal']=side_jumps(uv,valid,candidate&barrier,orientation,p)
        # Recovered values have no calibrated confidence from the neural model.
        out.update(uv=np.where(valid[...,None],uv,np.nan),valid=valid,reason=reason,
                   confidence=np.where(pre,confidence,np.nan),attempted=attempted,recovered=recovered)
        out.update(mechanics(*slope(uv,valid,p),self.finite,self.plane_strain))
        out['stage_ms']=np.diff([t,t1,t2,t3,perf_counter()])*1000
        return out


class Sequence:
    """Direct mode always re-measures from frame zero. Optional incremental
    mode composes measurements at the advected material positions. Keyframes
    are re-anchors to frame zero. No interpolated confidence claim is made.
    """
    def __init__(self,pipeline,keyframe=1,max_gap=None):
        if keyframe<1:
            raise ValueError('keyframe interval must be positive')
        self.pipe,self.period,self.max_gap=pipeline,keyframe,max_gap

    def start(self,ref,roi=None,stamp=0.):
        self.origin=(ref,roi)
        self.pipe.reference(ref,roi)
        self.last=stamp
        self.count=0
        self.previous=None

    def next(self,frame,roi=None,stamp=None,skipped=False):
        if stamp is None:
            stamp=self.last+1.
        if not np.isfinite(stamp) or stamp<=self.last:
            raise ValueError('Non-monotone frame timestamps')
        gap=skipped or (self.max_gap is not None and stamp-self.last>self.max_gap)
        direct=gap or self.count%self.period==0
        if gap or (direct and self.period>1 and self.count):
            self.pipe.reference(*self.origin)
        out=self.pipe.process(frame,roi)
        if not direct:
            old,ok=self.previous
            cur=np.nan_to_num(out['uv'])
            uv,valid=compose(old,cur,ok,out['valid'],self.pipe.pitch)
            out['total_uv']=np.where(valid[...,None],uv,np.nan)
            out['total_valid']=valid
            total=mechanics(*slope(uv,valid,self.pipe.pitch),self.pipe.finite,self.pipe.plane_strain)
            out.update({'total_'+k:v for k,v in total.items()})
        else:
            uv,valid=np.nan_to_num(out['uv']),out['valid']
            for k in ('uv','valid','strain','strain_valid','principal','max_shear','eq_plane_strain'):
                if k in out:
                    out['total_'+k]=out[k]
        out.update(direct=direct,gap_reset=gap,stamp=stamp)
        self.previous=uv,valid
        self.count=1 if gap else self.count+1
        self.last=stamp
        if self.period>1:
            self.pipe.reference(frame,roi)
        return out
