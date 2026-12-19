"""Ajuste por sectores de un espectro 2D. Solo TEM con Cs y voltaje conocidos."""
from functools import lru_cache
import numpy as np
from scipy.ndimage import gaussian_filter1d

NSECTOR=12
DF=np.arange(-220.,31.,.5)
CENTER=np.arange(-165.,-44.,.5)
AST=np.arange(0.,41.,1.0)
ANG=np.deg2rad(np.arange(0,180,5))
TH=(np.arange(NSECTOR)+.5)*np.pi/NSECTOR
BAND=(.095,.35)
LAMBDA=.02508
CS_A=1.2e7
GAIN_FLOOR=.025
QUALITY_FLOOR=.22

def hp(x):
    return gaussian_filter1d(x,.65,axis=-1)-gaussian_filter1d(x,4,axis=-1)

def unit_rows(x):
    x=x-x.mean(axis=-1,keepdims=True)
    return x/np.maximum(1e-12,np.linalg.norm(x,axis=-1,keepdims=True))

@lru_cache(maxsize=8)
def prepare(n,p):
    k=np.fft.fftfreq(n,p)
    rad=np.rint(np.hypot(k[:,None],k[None,:])*n*p).astype(int)
    sec=np.floor((np.arctan2(k[:,None],k[None,:])%np.pi)*NSECTOR/np.pi).astype(int)%NSECTOR
    nr=int(rad.max()+1); idx=(sec*nr+rad).ravel()
    norm=np.bincount(idx,minlength=NSECTOR*nr).reshape(NSECTOR,nr)
    freq=np.arange(nr)/(n*p); mask=(freq>=BAND[0])&(freq<=BAND[1])
    l=min(nr,int(np.flatnonzero(mask)[-1]+9))
    freq=freq[:l]; mask=mask[:l]
    phase=np.pi*LAMBDA*(DF[:,None]*10)*freq**2+.5*np.pi*CS_A*LAMBDA**3*freq**4
    template=unit_rows(hp(np.log(np.sin(phase)**2+.12))[:,mask])
    win=np.outer(np.hanning(n),np.hanning(n))
    return idx,norm,nr,l,mask,template,win

# For each candidate mean defocus, A1, and phase axis, get the directional defocus in each sector.
direction=CENTER[:,None,None,None]+AST[None,:,None,None]*np.cos(2*(TH[None,None,None,:]-ANG[None,None,:,None]))
grid=np.clip((direction-DF[0])/.5,0,len(DF)-1.001)
low=np.floor(grid).astype(np.int16)
mix=(grid-low).astype(np.float32)
def estimate(image,pixel_A):
    if image.ndim!=2 or image.shape[0]!=image.shape[1] or not np.isfinite(image).all() or np.ptp(image)<1e-10:
        return dict(focus_nm=None,A1_nm=None,axis_deg=None,score=None,gain=None,status='SIN_SEÑAL')
    idx,norm,nr,l,mask,template,win=prepare(len(image),float(pixel_A))
    x=image.astype(float); s=abs(np.fft.fft2((x-x.mean())*win))**2
    v=np.bincount(idx,s.ravel(),minlength=NSECTOR*nr).reshape(NSECTOR,nr)/np.maximum(1,norm)
    scores=(unit_rows(hp(np.log(np.maximum(v[:,:l],1e-20)))[:,mask])@template.T).astype(np.float32)
    # Huber-like robustness: ignore the weakest two sectors of each proposed fit.
    sec=np.arange(NSECTOR)
    allv=scores[sec,low]*(1-mix)+scores[sec,low+1]*mix
    arr=np.sort(allv,axis=-1)[...,2:].mean(axis=-1)
    ii,aa,tt=np.unravel_index(np.argmax(arr),arr.shape)
    best=float(arr[ii,aa,tt]); gain=best-float(arr[:,0,:].max())
    focus=float(CENTER[ii]); amplitude=float(AST[aa]); axis=float(np.rad2deg(ANG[tt]))
    status='ESTIMADO' if best>=QUALITY_FLOOR else 'SEÑAL_DÉBIL'
    # With weak directional improvement, use the circular fit and do not report a direction.
    if gain<GAIN_FLOOR:
        focus=float(CENTER[int(np.argmax(arr[:,0,0]))]); axis=None; amplitude=0.
        if status=='ESTIMADO':status='SIN_EJE_RESUELTO'
    return dict(focus_nm=focus,A1_nm=amplitude,axis_deg=axis,score=best,gain=gain,status=status)
