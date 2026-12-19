"""Two-site template assignment from field_tracking, parameterized anchors."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter as gf, maximum_filter

def band(m):
    return gf(m,3)-gf(m,15)

def sq(x):
    return (x*x).sum(axis=-1)
def assignment_states(z,ref,fixed,P):
    # Reimplementation of the r5 joint displacement state space.
    fields=[]; pool=[(0,0)]
    yy,xx=np.mgrid[-22:23,-22:23]
    for y,x in P:
        s=abs(cv2.matchTemplate(z[y-34:y+35,x-34:x+35],ref[y-12:y+13,x-12:x+13],cv2.TM_CCOEFF_NORMED))
        fields.append(s)
        peaks=np.argwhere((s==maximum_filter(s,7))&(yy**2+xx**2<=22**2))
        pool.extend(tuple(u-22) for u in sorted(peaks,key=lambda u:-s[tuple(u)])[:6])
    p=np.array([(0,0)] if fixed else sorted(set(pool)))
    i,j=np.where(sq(p[:,None]-p[None,:])<=100)
    a,b=p[i],p[j]
    g=(a+b)*.5
    support=fields[0][tuple((a+22).T)]+fields[1][tuple((b+22).T)]
    return g,a-g,-support+.0003*sq(g)+.005*sq(a-b)
def assign(images,P,R):
    N=len(images)
    ref=band(images[R])
    states=[assignment_states(band(m),ref,i==R,P) for i,m in enumerate(images)]
    def traverse(step):
        result=np.empty((N,2,2))
        for parity in [0,1]:
            order=list(range(parity,N,2))[::step]
            back=[]
            for t,i in enumerate(order):
                g,r,c=states[i]
                if t:
                    u,v,_=states[order[t-1]]
                    mat=cost[:,None]+np.minimum(.9,.0075*sq(u[:,None]-g))+.005*sq(v[:,None]-r)
                    back.append(mat.argmin(axis=0))
                    cost=c+mat.min(axis=0)
                else: cost=c
            k=cost.argmin()
            for i in order[::-1]:
                g,r,_=states[i]
                result[i]=P+g[k]+np.array([r[k],-r[k]])
                if back: k=back.pop()[k]
        return result
    return traverse(1),traverse(-1)

