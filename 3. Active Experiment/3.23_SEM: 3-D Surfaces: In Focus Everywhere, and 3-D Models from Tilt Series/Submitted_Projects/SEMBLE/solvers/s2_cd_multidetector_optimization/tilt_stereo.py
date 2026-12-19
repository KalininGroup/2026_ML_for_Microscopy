"""Calibrated +5 degree plane sweep. Input heights in micrometres."""
import cv2
import numpy as np

def stereo(base, lens, tilted, meta, max_wd_mm, span):
    H,W=base.shape
    paper=span>30
    ds=(6 if meta['records'][0]['pixel_nm']<40 else 4) if paper else 3
    size=(W//ds,H//ds)
    def small(f):return cv2.resize(f.astype('f'),size,interpolation=cv2.INTER_AREA)
    def feature(f):
        a=small(f)
        return a-cv2.GaussianBlur(a,(0,0),2)
    a=feature(lens)
    pair=list(map(feature,tilted))
    prior=small(base)
    if paper:
        top=small(lens)
        views=list(map(small,tilted))
    angle=np.deg2rad(meta['angle'])
    tx,ty=np.sin(angle),-np.cos(angle)
    theta=np.deg2rad(5.)
    pitch=meta['records'][0]['pixel_nm']*.001*ds
    step=pitch/np.sin(theta)
    n=min(120,int(np.ceil(span/step))+1)
    levels=np.linspace(0,span,n)
    y,x=np.indices(a.shape,dtype='f')
    b=(x-(size[0]-1)/2)*tx+(y-(size[1]-1)/2)*ty
    zero=(meta['pivot_wd_mm']-max_wd_mm)*1000
    offset=b*(np.cos(theta)-1)-zero/step
    def avg(v):return cv2.blur(v,(9,9))
    aa=avg(a*a)
    scores=np.empty((n,*a.shape),'f')
    for j,z in enumerate(levels):
        move=offset-z/step
        u=(x+tx*move).astype('f')
        v=(y+ty*move).astype('f')
        scores[j].fill(-1)
        for i,f in enumerate(pair):
            g=cv2.remap(f,u,v,cv2.INTER_LINEAR)
            r=avg(a*g)/np.sqrt(aa*avg(g*g)+1.e-5)
            if paper:
                # Disfavor transferring a match across an occlusion edge.
                err=abs(top-cv2.remap(views[i],u,v,cv2.INTER_LINEAR))
                r-=.35*np.minimum(err/20,1)+.16*np.minimum(abs(z-prior)/20,1)
            np.maximum(scores[j],r,out=scores[j])
        scores[j][(u<5)|(v<5)|(u>=size[0]-5)|(v>=size[1]-5)]=-1
    k=scores.argmax(0)
    def take(idx):return np.take_along_axis(scores,idx[None],0)[0]
    peak=take(k)
    l,r=take(np.maximum(k-1,0)),take(np.minimum(k+1,n-1))
    sub=.5*(r-l)/np.maximum(2*peak-l-r,1e-5)
    sub[(k==0)|(k==n-1)]=0
    height=(k+sub).astype('f')*float(levels[1])
    for j in range(n): scores[j][abs(k-j)<=2]=-1
    gap=peak-scores.max(0)
    # Ignore low correlation and repetitive texture. Smooth corrections only
    # where adjacent matches support them, retaining BSD detail elsewhere.
    weight=np.clip((peak-.50)/.35,0,1)*np.clip((gap-.06)/.15,0,1)
    if paper:
        weight=np.clip((peak-.32)/.43,0,1)*np.clip((gap-.03)/.15,0,1)*np.clip((top-90)/9,0,1)
    delta=height-prior
    weight*=np.exp(-.5*(delta/(span*(.22 if paper else .35)))**2)
    def blur(v):return cv2.GaussianBlur(v,(0,0),1.2)
    mass=blur(weight)
    if paper:
        # Keep the local depth prior where the stereo support is sparse.
        correction=weight*delta
    else:
        correction=blur(weight*delta)/np.maximum(.55,mass)
    up=lambda x:cv2.resize(x,(W,H))
    return np.clip(base+.85*up(correction),0,span).astype('f'),dict(peak=peak,gap=gap,weight=weight,height=height)
