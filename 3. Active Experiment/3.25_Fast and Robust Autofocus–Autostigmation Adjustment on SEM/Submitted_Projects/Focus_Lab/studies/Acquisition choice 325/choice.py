"""Image-only decisions. One paid 388 x 388 wide uint8 image is the only argument."""
import numpy as np
import cv2
def decisions(img):
    assert img.shape==(388,388) and img.dtype==np.uint8
    a=img.astype(np.float32)
    center=np.s_[97:291,97:291]
    dx,dy=cv2.Sobel(a,cv2.CV_32F,1,0),cv2.Sobel(a,cv2.CV_32F,0,1)
    g=dx.astype('float64')**2+dy.astype('float64')**2
    sat=img==255
    area=float(sat.mean())
    dilated=cv2.dilate(sat.astype('uint8'),np.ones((3,3),np.uint8)).astype(bool)
    crest=float(g[dilated].sum()/max(g.sum(),1.e-12)/max(area,1.e-12))
    sx,sy=[np.median(abs(u-np.median(u)))*1.4826 for u in (dx,dy)]
    noise=float(np.hypot(sx,sy)/np.sqrt(2))
    occupancy=float(np.mean(g[center]>(3*noise)**2))
    smooth=cv2.GaussianBlur(a,(0,0),2)
    u,v=[cv2.Sobel(smooth,cv2.CV_32F,i,1-i).astype(float)for i in [1,0]]
    def weak(x,y):
        aa,bb,cc=np.mean(x*x),np.mean(x*y),np.mean(y*y)
        return float(max(0,(aa+cc-np.hypot(aa-cc,2*bb))/2))
    whole=weak(u,v)
    inner=weak(u[center],v[center])
    ratio=inner/whole if whole>1.e-12 else 1.
    # Ancillary sensitivity for independent additive noise. Not a calibrated detector-noise model.
    d=np.array([1.,-2.,1.],dtype=np.float32)
    resid=cv2.filter2D(a,-1,np.outer(d,d))[1:-1,1:-1]
    sd=float(np.median(np.abs(resid-np.median(resid)))*1.4826/6.)
    impulse=np.zeros((41,41),dtype=np.float32);impulse[20,20]=1.
    kernel=cv2.Sobel(cv2.GaussianBlur(impulse,(0,0),2),cv2.CV_32F,1,0)
    floor=sd**2*float(np.sum(kernel**2))
    corrected=max(inner-floor,0.)/(whole-floor) if whole-floor>1.e-12 else 1.
    def choose(condition):return 'gain_plain' if condition else 'zoom_plain'
    return dict(features=dict(weak_ratio=ratio,clip=area,crest=crest,noise=noise,occupancy=occupancy,floor=floor,corrected=corrected),
                choices=dict(texture=choose(ratio<.5),edges=choose(area>0 and crest>1 and occupancy<.1),saturation=choose(area>=.05),adjusted=choose(corrected<.5)))

