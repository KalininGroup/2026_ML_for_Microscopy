import numpy as np
from scipy.ndimage import convolve1d,gaussian_filter,gaussian_filter1d
def reconstruct(z,m,g):
    # Pilot reference statistics remain identical under both detectors.
    y,x=g['_y'],g['_x'];v=z[y,x].astype(float)
    def avg(a):return gaussian_filter1d(np.bincount(y,a,minlength=1024).astype(float),12,mode='nearest')
    n=avg(None);mu=avg(v)/n;sd=np.sqrt(np.maximum(1e-20,avg(v*v)/n-mu*mu))
    yy,xx=np.nonzero(m);obs=(z[yy,xx]-mu[yy])/sd[yy]
    # Pixel-center coordinates folded into the registered cell. All observations contribute once.
    dx=np.arange(1024)[None,:]+.5-g['drift'][:,None]-g['offset'][0]
    dy=np.arange(1024)[:,None]+.5-g['offset'][1]
    def component(q):
        phase=dx*q[0]+dy*q[1]
        return np.floor((phase-np.rint(phase)+.5)*80).astype(np.int32)%80
    a,b=g['reciprocal'];idx=80*component(a)+component(b)
    key=idx[yy,xx]
    def fold(w=None):
        h=np.bincount(key,weights=w,minlength=6400).astype(float).reshape(80,80)
        return gaussian_filter(h,1.15,mode='wrap').ravel()
    cell=fold(obs)/np.maximum(fold(),1e-10)
    mean=cell[idx]
    kernel=np.array([1,4,6,4,1])/16.
    def smooth(r):
        return convolve1d(convolve1d(r,kernel,axis=1,mode='constant'),kernel,axis=0,mode='constant')
    residual=np.zeros(z.shape);residual[yy,xx]=obs-mean[yy,xx]
    dense=mean+smooth(residual)/(smooth(m.astype(float))+1/64)
    image=(dense*sd[:,None]+mu[:,None]).astype(np.float32)
    image[yy,xx]=z[yy,xx]
    assert np.isfinite(image).all() and np.array_equal(image[m],z[m])
    return image
