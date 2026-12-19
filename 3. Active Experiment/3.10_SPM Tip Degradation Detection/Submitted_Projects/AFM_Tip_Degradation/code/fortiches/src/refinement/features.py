import numpy as np
from scipy.ndimage import gaussian_filter
def stats(z,pitch):
    if z.shape!=(96,1024) or not np.isfinite(z).all() or pitch not in (1,5):raise ValueError("Invalid AFM strip")
    out=[]
    s=gaussian_filter(z.astype('f'),.8)
    for k in (1,2,4,8,12,16,24,32,40):
        l=s[:,k:-k]-s[:,:-2*k]
        r=s[:,k:-k]-s[:,2*k:]
        for v in (np.minimum(l,r),l+r,np.abs(l),-l-r):
            tail=np.partition(v.ravel(),[-1000,-100,-10])[[ -1000,-100,-10 ]]
            out.extend([*tail,v.mean(),v.std(),np.mean(abs(v)<.15)])
    return np.arcsinh(np.array(out,dtype='f'))
def describe(before,after,pitch):
    a=stats(before,pitch)
    b=stats(after,pitch)
    return np.r_[pitch,a,b,b-a,(b-a)/(abs(a)+.01)].astype('f')
