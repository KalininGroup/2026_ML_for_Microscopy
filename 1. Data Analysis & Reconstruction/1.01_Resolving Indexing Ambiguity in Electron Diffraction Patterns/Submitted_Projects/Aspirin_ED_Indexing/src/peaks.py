"""Frame -> cleaned image, direct-beam centre, background, peak list."""
import numpy as np
from scipy import ndimage as ndi
CROSS=1.59   # rows/cols 255,256 over their neighbours, median of 166 frames
def clean(img):
    a=np.asarray(img,float).copy()
    a[255:257]/=CROSS; a[:,255:257]/=CROSS            # detector cross: wide pixels
    m=ndi.median_filter(a,3)                      # dead and hot single pixels
    sd=np.sqrt(np.maximum(m,1)); bad=(a<m-6*sd)|(a>2.5*m+25*sd); bad&=~(ndi.gaussian_filter(m,1.0)>5000)
    a[bad]=m[bad]; return a
def centre(a):
    s=ndi.gaussian_filter(a,2); y,x=np.unravel_index(s.argmax(),s.shape); r=7
    for _ in range(5):
        yy,xx=np.mgrid[int(y)-r:int(y)+r+1,int(x)-r:int(x)+r+1]; w=a[yy.clip(0,511),xx.clip(0,511)]
        w=np.clip(w-0.3*w.max(),0,None); y,x=(w*yy).sum()/w.sum(),(w*xx).sum()/w.sum()
    return x,y
def background(a):
    b=ndi.median_filter(a[::2,::2],11); return ndi.zoom(ndi.gaussian_filter(b,1.0),2,order=1)[:512,:512]
def noise(res):
    c=3*np.sqrt(np.maximum(ndi.uniform_filter(np.minimum(np.abs(res),30.)**2,31),0))+1
    return np.sqrt(np.maximum(ndi.uniform_filter(np.clip(res,-c,c)**2,31),0)+0.5)
def find(img,snr=4.5,rmin=11,rmax=225,sig=1.6):
    a=clean(img); cx,cy=centre(a); bg=background(a); res=a-bg; sd=noise(res)
    yy,xx=np.mgrid[:512,:512]; r=np.hypot(xx-cx,yy-cy)
    # radial residual of the sharp central halo that the median filter cannot follow
    rb=np.minimum(r.astype(int),40); med=ndi.median(res,rb,np.arange(41)); res=res-np.where(r<40,med[rb],0)
    mf=ndi.gaussian_filter(res,sig); z=mf/(sd*1/(2*np.sqrt(np.pi)*sig))
    ring=(r>40)&(r<230); q=np.percentile(z[ring],[16,50]); z=(z-q[1])/(q[1]-q[0])   # empirical z-score
    pk=(z==ndi.maximum_filter(z,5))&(z>snr)&(r>rmin)&(r<rmax)&(xx>4)&(xx<507)&(yy>4)&(yy<507)
    out=[]
    for y,x in np.argwhere(pk):
        px,py=float(x),float(y); g=np.mgrid[-4:5,-4:5]
        for _ in range(4):                        # gaussian-weighted centroid
            y0,x0=int(round(py)),int(round(px))
            if not(4<y0<507 and 4<x0<507): break
            w=np.clip(res[y0-4:y0+5,x0-4:x0+5],0,None)*np.exp(-((g[0]+y0-py)**2+(g[1]+x0-px)**2)/(2*2.0**2))
            if w.sum()<=0: break
            px,py=(w*(g[1]+x0)).sum()/w.sum(),(w*(g[0]+y0)).sum()/w.sum()
        if np.hypot(px-x,py-y)>2.5: continue
        out.append((px,py,z[y,x],mf[y,x]*4*np.pi*sig**2))
    return dict(cx=cx,cy=cy,pk=np.array(out).reshape(-1,4),a=a,res=res,sd=sd)
