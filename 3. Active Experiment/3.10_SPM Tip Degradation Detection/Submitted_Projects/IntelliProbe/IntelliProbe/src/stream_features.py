"""Incremental version of the existing physics window bank, copied from its tested extractor."""
import numpy as np
from scipy import ndimage as nd
from afm_physics_noise import tile_features,qv
import afm_line_detector as line

class WindowBank:
    def __init__(self):
        self.rows=[];self.end=[];self.forward_bank=None
    def update(self,t,r,p):
        stop=len(t);a=(t+r)/2;lev,off,slope=line.level(a);residual=line.level((t-r)/2)[0];rows=self.rows;end=self.end;forward_bank=self.forward_bank
        start=max(0,stop-64); raw=a[start:stop]; clean=lev[start:stop];res=residual[start:stop]; blocks=[]; acs=[]
        for q in np.array_split(clean,4,axis=1):
            v,ac=tile_features(q,p);blocks.append(v);acs.append(ac)
        B=np.stack(blocks); A=np.stack(acs);cy,cx=np.array(A.shape[1:])//2;yy,xx=np.ogrid[:A.shape[1],:A.shape[2]];d=np.hypot((yy-cy)*p,(xx-cx)*p);mask=(d>=5)&(d<=40)&(abs(yy-cy)<clean.shape[0]*.65)&(abs(xx-cx)<clean.shape[1]/8)&((yy>cy)|((yy==cy)&(xx>cx)))
        avg=np.median(A,axis=0);localmax=(avg==nd.maximum_filter(avg,size=3));score=np.where(mask&localmax,avg,-1);j=np.unravel_index(np.argmax(score),score.shape);valid=score[j]>0; votes=A[:,j[0],j[1]] if valid else np.zeros(4)
        # Compare adjacent row profiles within each x strip: common discontinuity, not only line mean.
        dx=np.diff(clean,axis=1);dy=np.diff(clean,axis=0);c=np.array_split(dy,8,axis=1);jumps=np.stack([np.sqrt(np.mean(q*q,axis=1)) for q in c],axis=1);jm=np.median(jumps,axis=1); spread=np.median(abs(jumps-jm[:,None]),axis=1)
        # Abrupt within-structure width change proxy: count contiguous raised runs and edge widths, per row.
        threshold=np.quantile(clean,.75,axis=1);maskr=clean>threshold[:,None]; runs=np.sum(np.diff(maskr.astype(int),axis=1)==1,axis=1);width=np.sum(maskr,axis=1)*p/np.maximum(runs,1);wdelta=np.diff(width)
        # Relative geometry fingerprint versus healthy earlier patches under hypothesized tip broadening.
        bank=lev[:min(start,64)];forward=[]
        if start>=64:
            target=np.quantile(clean,np.linspace(.05,.95,19))
            if forward_bank is None:
                forward_bank=[]
                # Fixed initial reference, only once the first 64 rows are fully acquired.
                bank=lev[:64]
                for radius in (2,10,25):
                    k=min(9,max(1,int(radius/p/3))); yy0,xx0=np.ogrid[-k:k+1,-k:k+1];struct=-(xx0*xx0+yy0*yy0)*p*p/(2*radius);pred=nd.grey_dilation(bank,structure=struct);forward_bank.append(np.quantile(pred,np.linspace(.05,.95,19)))
            forward=[np.mean(abs(q-target)) for q in forward_bank]
        else:forward=[0]*3
        rows.append(np.r_[np.median(B,axis=0),np.min(B,axis=0),np.max(B,axis=0),np.std(B,axis=0),float(valid),(j[1]-cx)*p if valid else 0,(j[0]-cy)*p if valid else 0,score[j] if valid else 0,*qv(votes),np.mean(votes>.1),*qv(jm),*qv(spread),np.max(jm),*qv(width),*qv(abs(wdelta)),*qv(np.std(raw,axis=1)),*qv(np.std(res,axis=1)),*qv(np.diff(off[start:stop])),*forward,float(start>=64)])
        end.append(stop-1)
        self.forward_bank=forward_bank
        B=np.asarray(rows,'f4');D=np.column_stack([B,B-B[0],line.rolling(B,4),np.vstack([np.zeros_like(B[:1]),np.diff(B,axis=0)])]);return np.nan_to_num(D,nan=0,posinf=0,neginf=0).astype('f4')

from scipy import ndimage as ndi
from afm_line_detector import rms,cor,level,EPS
def primitives(t,r,p):
    t=np.asarray(t,dtype=np.float64);r=np.asarray(r,dtype=np.float64)
    if t.ndim!=2 or t.shape!=r.shape or t.shape[1]<16 or not np.isfinite(t).all() or not np.isfinite(r).all() or p<=0: raise ValueError('Invalid trace/retrace/pitch')
    # Each row has independent levelling; no later rows enter calculations.
    a,offset,slope=level((t+r)/2); b,_,_=level(t-r); h=np.quantile(a,.95,axis=1)-np.quantile(a,.05,axis=1)
    scale=np.maximum(h,0.02); g=np.diff(a,axis=1)/p; c=np.diff(g,axis=1)/p
    # Rowwise frequency and horizontal autocorrelation preserve lateral evidence.
    power=abs(np.fft.rfft(a,axis=1))**2; power[:,0]=0; total=power.sum(1)+EPS
    f=np.fft.rfftfreq(a.shape[1],p)
    bands=[power[:,(f>=lo)&(f<hi)].sum(1)/total for lo,hi in [(0,.01),(.01,.03),(.03,.08),(.08,.2),(.2,10)]]
    ac=np.fft.irfft(power,n=a.shape[1],axis=1); ac/=np.maximum(ac[:,:1],EPS)
    lo=max(2,int(np.ceil(5/p)));hi=min(a.shape[1]//3,int(np.floor(70/p))+1)
    if hi>lo:
        s=ac[:,lo:hi]; ix=np.argmax(s,axis=1); strength=s[np.arange(len(a)),ix]; lag=(ix+lo)*p
        # local rather than origin shoulder peak
        pk=(ac[:,lo:hi]>ac[:,lo-1:hi-1])&(ac[:,lo:hi]>=ac[:,lo+1:hi+1]); pv=np.where(pk,s,-1); jj=pv.argmax(1); peak=pv[np.arange(len(a)),jj]; pl=np.where(peak>-1,(jj+lo)*p,0)
    else: strength=lag=peak=pl=np.zeros(len(a))
    # Local extrema, slope/curvature and trace-retrace consistency.
    sm=ndi.gaussian_filter1d(a,max(.5,1/p),axis=1); dg=np.diff(sm,axis=1)
    maxima=(dg[:,:-1]>0)&(dg[:,1:]<=0); minima=(dg[:,:-1]<0)&(dg[:,1:]>=0)
    qg=np.quantile(abs(g),.9,axis=1); qc=np.quantile(abs(c),.9,axis=1)
    noise=rms(b)/2
    prev=np.vstack([a[:1],a[:-1]]); diff=a-prev
    F=np.column_stack([h,rms(a),qg,qc,rms(g),rms(c),qg/scale,qc/scale,noise,noise/scale,cor(t,r),cor(np.diff(t,axis=1),np.diff(r,axis=1)),slope,abs(slope)/scale,np.r_[0,np.diff(offset)],rms(diff)/scale,cor(a,prev),maxima.mean(1),minima.mean(1),(abs(g)<(.05*scale[:,None]/p)).mean(1),np.mean((a/scale[:,None])**3,axis=1),strength,lag,peak,pl,*bands])
    return F
