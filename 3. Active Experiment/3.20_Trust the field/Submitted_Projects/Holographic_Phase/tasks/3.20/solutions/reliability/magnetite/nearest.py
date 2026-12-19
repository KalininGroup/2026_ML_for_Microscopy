"""Subpixel motion from within-burst wave derivatives, in reconstructed pixels."""
import numpy as np

def motion(crops,t):
    t=np.asarray(t,float)
    n=193
    y,x=np.meshgrid(np.arange(n)-96,np.arange(n)-96,indexing='ij')
    band=crops*(1+np.cos(np.pi*np.minimum(np.hypot(y,x)/64,1)))/2
    def inverse(c):
        return np.fft.ifft2(np.fft.ifftshift(c,axes=(-2,-1)))[:,39:154,39:154].reshape(len(c),-1)
    s=np.zeros((len(t),2))
    for _ in range(3):
        F=band*np.exp((-2j*np.pi/n)*(y*s[:,0,None,None]+x*s[:,1,None,None]))
        w=inverse(F)
        # Discard one nuisance complex gain per frame while fitting motion only.
        q=w@w[0].conj()
        g=q.conj()/np.maximum(abs(q),1e-18)/np.maximum(np.linalg.norm(w,axis=1),1e-18)
        w=w*g[:,None]
        m=w.mean(0)
        B=np.mean(F*g[:,None,None],axis=0)
        D=inverse(B[None,:,:]*(2j*np.pi/n)*np.stack([y,x]))
        D-=np.outer(D@m.conj(),m)/max(np.vdot(m,m).real,1e-18)
        S=(D@D.conj().T).real
        increment=((w-m)@D.conj().T).real@np.linalg.pinv(S)
        s+=increment-increment.mean(0)
    # Estimate position at the requested time by a within-burst linear fit.
    u=t-t.mean()
    velocity=u@s/(u@u)
    # Use the nearest observation as origin. Only extrapolate the last fraction
    # of a frame, or interpolate between bracketing observations.
    if min(t)<=0<=max(t):
        center=np.array([np.interp(0,t,a) for a in s.T])
    else:
        j=np.argmin(abs(t))
        center=s[j]-t[j]*velocity
    return np.clip(s-center,-2,2)
