"""Observed local maxima and bounded Gaussian-plus-background centroids."""
import numpy as np
from scipy.ndimage import gaussian_filter,maximum_filter
from scipy.optimize import least_squares
def filtered(im):
    im=np.asarray(im,float)
    if im.ndim!=2 or min(im.shape)<16 or not np.isfinite(im).all():raise ValueError("Invalid image")
    f=gaussian_filter(im,1)-gaussian_filter(im,5)
    noise=max(1e-8,1.4826*np.median(abs(f-np.median(f))))
    return im,f,noise

def fit_peak(im,X,Y,noise,snr):
    H,W=im.shape
    if not (5<=X<W-5 and 5<=Y<H-5):return None
    window=im[Y-4:Y+5,X-4:X+5];v,u=np.mgrid[-4:5,-4:5];b=float(np.median(window));amp=float(window.max()-b)
    if amp<=0:return None
    def err(p):
        a,dx,dy,sx,sy,b,bx,by=p
        return (a*np.exp(-.5*((u-dx)/sx)**2-.5*((v-dy)/sy)**2)+b+bx*u+by*v-window).ravel()
    try:
        fit=least_squares(err,[amp,0,0,1.4,1.4,b,0,0],bounds=([0,-2,-2,.55,.55,-np.inf,-np.inf,-np.inf],[np.inf,2,2,3.5,3.5,np.inf,np.inf,np.inf]),loss="soft_l1",f_scale=max(noise,1),max_nfev=80)
        a,dx,dy,sx,sy,b,bx,by=fit.x
        if not fit.success or a<snr*noise or max(abs(dx),abs(dy))>1.95 or sx>3.45 or sy>3.45:return None
        sigma=max(noise,np.sqrt(np.mean(fit.fun**2)))
        cov=np.linalg.pinv(fit.jac.T@fit.jac)*sigma**2
        if not np.all(np.isfinite(cov)):return None
        uncert=max(.15,np.sqrt(max(cov[1,1],cov[2,2],0)))
        signal=window-(b+bx*u+by*v);ap=(u-dx)**2+(v-dy)**2<=min(4,2.5*max(sx,sy))**2
        counts=float(signal[ap].sum())
        if counts<=0:return None
        return dict(x=X+dx,y=Y+dy,integer_x=X,integer_y=Y,sigma_px=float(uncert),intensity=counts,model_intensity=float(2*np.pi*a*sx*sy),snr=float(a/sigma),sigma_x=float(sx),sigma_y=float(sy))
    except (ValueError,np.linalg.LinAlgError):return None

def detect(im,center=None,max_spots=80,snr=5,exclude=10):
    im,f,noise=filtered(im);H,W=im.shape
    if center is None:
        yy,xx=np.indices(im.shape);m=(abs(xx-(W-1)/2)<W*.14)&(abs(yy-(H-1)/2)<H*.14)
        z=gaussian_filter(im,1.4);y,x=np.unravel_index(np.argmax(np.where(m,z,-np.inf)),im.shape);center=(float(x),float(y))
    else:center=tuple(map(float,center))
    yy,xx=np.indices(im.shape);r=np.hypot(xx-center[0],yy-center[1])
    y,x=np.where((f==maximum_filter(f,size=7))&(f>snr*noise)&(r>exclude)&(xx>=5)&(xx<W-5)&(yy>=5)&(yy<H-5))
    order=np.argsort(f[y,x])[::-1][:max_spots];rows=[]
    for i in order:
        peak=fit_peak(im,int(x[i]),int(y[i]),noise,snr)
        if peak is not None:rows.append(peak)
    return center,rows

def manual_peak(im,f,noise,x,y,center,exclude=10,snr=3.,radius=4.):
    """Search only nearby measured pixels. Never use click itself as a spot."""
    H,W=im.shape
    if not np.isfinite([x,y]).all() or not (0<=x<W and 0<=y<H):
        return None,"Outside detector"
    if np.hypot(x-center[0],y-center[1])<=exclude:return None,"Inside direct-beam exclusion"
    x0,x1=max(5,int(np.floor(x-radius))),min(W-5,int(np.ceil(x+radius))+1)
    y0,y1=max(5,int(np.floor(y-radius))),min(H-5,int(np.ceil(y+radius))+1)
    if x0>=x1 or y0>=y1:return None,"Too close to detector edge"
    yy,xx=np.mgrid[y0:y1,x0:x1];z=f[y0:y1,x0:x1]
    local=f==maximum_filter(f,size=3)
    ok=local[y0:y1,x0:x1]&((xx-x)**2+(yy-y)**2<=radius**2)&(np.hypot(xx-center[0],yy-center[1])>exclude)&(z>snr*noise)
    if not ok.any():return None,"No local measured peak above manual signal threshold"
    j,i=np.unravel_index(np.argmax(np.where(ok,z,-np.inf)),z.shape)
    peak=fit_peak(im,int(xx[j,i]),int(yy[j,i]),noise,snr)
    if peak is None or peak["snr"]<snr:return None,"Local subpixel fit or signal quality failed"
    if np.hypot(peak["x"]-x,peak["y"]-y)>radius+1:return None,"Refined centroid too far from click"
    if np.hypot(peak["x"]-center[0],peak["y"]-center[1])<=exclude:return None,"Refined centroid inside direct-beam exclusion"
    return peak,"Measured local maximum; manual proposal"
