"""Pixel coordinates are (axis 0, axis 1) of the native Igor array."""
import numpy as np
import cv2
from scipy.ndimage import gaussian_filter as gf, maximum_filter, shift
cv2.setNumThreads(1)
P=np.array([[167,165],[70,85]])
N=82
R=18
def norm(a):
    return np.linalg.norm(a,axis=-1)
def band(m):
    return gf(m,3)-gf(m,15)
def anchors(m):
    z=abs(band(m))
    y,x=np.indices(z.shape)
    pts=np.argwhere((x>30)&(x<225)&(y>30)&(y<225)&(z==maximum_filter(z,41)))
    return np.array(sorted(pts,key=lambda p:-z[tuple(p)])[:2])

def phase_local(images):
    ref=band(images[R])
    phase=[]; local=[]; bounded=[]; bad=[]
    for m in images:
        (x,y),_=cv2.phaseCorrelate(ref.copy(),band(m),cv2.createHanningWindow(ref.shape,cv2.CV_32F))
        d=np.array([y,x])
        phase.append(P+d)
        bad.append(norm(d)>24)
        if bad[-1]: d*=0
        bounded.append(P+d)
        z=band(m if bad[-1] else shift(m,-d,order=1,mode='nearest'))
        i,j=np.mgrid[-5:6,-5:6]
        pos=[]
        for y,x in P:
            s=abs(cv2.matchTemplate(z[y-17:y+18,x-17:x+18],ref[y-12:y+13,x-12:x+13],cv2.TM_CCOEFF_NORMED))
            k=np.unravel_index((s-.005*(i*i+j*j)).argmax(),s.shape)
            pos.append([y,x]+d+np.array(k)-5)
        local.append(pos)
    return np.array(phase),np.array(bounded),np.array(local),np.array(bad)

def sq(x):
    return (x*x).sum(axis=-1)
def assignment_states(z,ref,fixed):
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
def assign(images):
    ref=band(images[R])
    states=[assignment_states(band(m),ref,i==R) for i,m in enumerate(images)]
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

def features(m):
    # Remove fast-line offsets only for detection. Photometry never sees this array.
    u=m-np.median(m,axis=0)
    z=band_small(u)
    z=z-np.median(z)
    return z/max(1.e-9,1.4826*np.median(abs(z)))
def band_small(u):
    return gf(u,3)-gf(u,12)
def spots(m):
    z=features(m)
    out=[]
    for y,x in P:
        s=abs(z[y-24:y+25,x-24:x+25])
        a,b=np.unravel_index(s.argmax(),s.shape)
        peak=s[a,b]
        v,u=np.mgrid[-24:25,-24:25]
        alt=s[(v+24-a)**2+(u+24-b)**2>=10**2].max()
        # Subpixel center of the upper part of the dominant blob.
        weights=np.maximum(s-.55*peak,0)*((v+24-a)**2+(u+24-b)**2<=8**2)
        d=np.array([(v*weights).sum(),(u*weights).sum()])/max(weights.sum(),1.e-12)
        out.append([*d,float(peak),np.sign(z[y+a-24,x+b-24]),float(alt)/max(1.e-9,peak)])
    return np.array(out)

def track(images):
    obs=np.array([spots(m) for m in images])
    offsets=obs[:,:,:2]
    strength=obs[:,:,2]
    detected=(strength>=5)&(obs[:,:,4]<.8)
    agreement=(norm(offsets[:,0]-offsets[:,1])<=6)&(obs[:,0,3]==obs[:,1,3])
    both=detected.all(1)&agreement
    def traverse(step):
        loc=np.empty_like(offsets)
        rigid=np.empty_like(offsets)
        for parity in range(2):
            mean=np.zeros(2); gap=100
            for i in list(range(parity,len(images),2))[::step]:
                q=detected[i].copy()
                if q.all() and not both[i]: q[strength[i].argmin()]=False
                if i==R:
                    mean=np.zeros(2); gap=0
                    rigid[i]=loc[i]=mean
                    continue
                if q.any():
                    w=np.minimum(strength[i,q],18)
                    center=np.average(offsets[i,q],axis=0,weights=w)
                    # Allow reacquisition after a gap, resist jumps from a lone spot.
                    if both[i] or norm(center-mean)<=5+min(18,2*gap):
                        gain=1. if gap>=3 else (.65 if both[i] else .4)
                        mean=mean+gain*(center-mean)
                        gap=0
                    else: q[:]=False
                if not q.any(): gap+=1
                rigid[i]=mean
                loc[i]=mean
                loc[i,q]+=.65*(offsets[i,q]-mean)
        return P+loc,P+rigid
    f,rf=traverse(1); b,rb=traverse(-1)
    return {'forward':f,'reverse':b,'fusion':(f+b)/2,'rigid':(rf+rb)/2},obs,both

def landmarks(m):
    # Separate return channel: native line differences, broad matched-filter maxima.
    z=gf(m-gf(m,(14,0)),4)
    z-=np.median(z)
    z/=max(1.e-9,np.median(abs(z))*1.4826)
    points=[]
    for y,x in P:
        s=z[y-28:y+29,x-28:x+29]
        q=np.unravel_index(abs(s).argmax(),s.shape)
        points.append([*(np.array(q)+[y,x]-28),s[q]])
    return np.array(points)

def predict(images):
    phase,bounded,local,bad=phase_local(images)
    a,b=assign(images)
    predictions,obs,both=track(images)
    predictions.update(raw=np.broadcast_to(P,(N,2,2)).copy(),phase=phase,bounded=bounded,
                       local=local,assignment=a,assignment_reverse=b)
    return predictions,obs,both,bad

