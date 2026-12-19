"""Image-only spatial extractor. fit takes measured STM images without labels."""
from itertools import product
import numpy as np
from scipy import ndimage as ndi
from scipy.special import expit
from sklearn.cluster import MiniBatchKMeans
from sklearn.linear_model import LogisticRegression
from notebooks import spatial

PITCH=8
def sites(image):
    a=np.asarray(image,dtype=np.float64)
    if a.ndim!=2 or any(n%PITCH for n in a.shape): raise ValueError('Expected a 2D pitch-8 periodic STM image.')
    # Register sublattice phase to the brightest cell in the mean unit cell.
    cell=a.reshape(a.shape[0]//8,8,a.shape[1]//8,8).mean(axis=(0,2))
    r,c=np.unravel_index(cell.argmax(),cell.shape)
    detail=ndi.gaussian_filter(a,.7,mode='wrap')-ndi.gaussian_filter(a,3.,mode='wrap')
    peaks=detail[r::8,c::8]
    low,high=np.quantile(peaks,[.25,.75])
    for _ in range(10):
        split=peaks>(low+high)*.5
        if split.all() or not split.any(): break
        low,high=peaks[~split].mean(),peaks[split].mean()
    return split.astype(np.int8), (peaks-(low+high)*.5)/max(high-low,1e-8)

def patches(a):
    return np.stack([np.roll(a,(dy,dx),(0,1)).ravel() for dy,dx in product((-1,0,1),repeat=2)],axis=1)

def patterns(s):
    return patches(s) @ (2**np.arange(9))

def covariates(s):
    a=2*s.astype(float)-1
    return [np.mean(a*np.roll(a,d,(0,1))) for d in [(1,0),(0,1),(1,1),(1,-1),(2,0),(0,2),(2,2),(2,-2)]]

def conditional(s):
    x=2*patches(s).astype(float)-1
    return LogisticRegression(C=.25,solver='lbfgs',tol=1e-8).fit(np.delete(x,4,axis=1),s.ravel()).coef_[0]

class Extractor:
    def fit(self, imgs):
        lattice=[sites(a) for a in imgs]
        x=np.concatenate([patches(v) for _,v in lattice]).astype('float32')
        self.km=MiniBatchKMeans(32,n_init=5,batch_size=2048,random_state=42).fit(x)
        h=np.stack([np.bincount(patterns(s),minlength=512)/s.size for s,_ in lattice])
        scale=np.sqrt(h.mean(0)+.001)
        self.pattern_axis=np.linalg.svd((h-h.mean(0))/scale,full_matrices=False)[2][0]/scale
        features=np.stack([conditional(s) for s,_ in lattice])
        self.linear_axis=np.linalg.svd(features-features.mean(0),full_matrices=False)[2][0]
        self.linear_bias=features.mean(0)
        src=spatial()
        self.lut=np.array([src['code_to_index'][src['canonical_config'](v[4],(v[7],v[3],v[1],v[5]))] for v in ((i>>np.arange(9))%2 for i in range(512))])
        return self

    def lattice_descriptor(self,s,v,method):
        if method=='textbook': return np.bincount(self.lut[patterns(s)],minlength=12)/s.size
        if method=='kmeans': return np.bincount(self.km.predict(patches(v).astype('float32')),minlength=32)/s.size
        if method=='pattern':
            q=expit(self.pattern_axis[patterns(s)].mean())
        elif method=='conditional':
            q=expit((conditional(s)-self.linear_bias)@self.linear_axis)
        elif method=='energy':
            q=.5+.25*sum(covariates(s)[:2])
        elif method=='correlation':
            z=(1+np.asarray(covariates(s)))*.5
            return np.r_[z,1-z]/len(z)
        elif method=='radial':
            p=np.abs(np.fft.fft2(s-s.mean()))**2
            fy,fx=np.meshgrid(np.fft.fftfreq(s.shape[0]),np.fft.fftfreq(s.shape[1]),indexing='ij')
            radius=(np.hypot(fy,fx)*min(s.shape)).astype(int)
            hist=np.bincount(radius.ravel(),weights=p.ravel())
            return hist/(hist.sum()+1e-30)
        else: raise ValueError(method)
        return np.array([q,1-q])

    def describe(self,image,method='conditional',augment=False):
        s,v=sites(image)
        if augment:
            return np.mean([self.lattice_descriptor(np.rot90(s,k),np.rot90(v,k),method) for k in range(4)],0)
        return self.lattice_descriptor(s,v,method)

def distance(x,y):
    # Organizer's Bhattacharyya angle. Last dimension is histogram bins.
    return np.arccos(np.clip(np.sqrt(np.clip(x,0,None)*np.clip(y,0,None)).sum(-1),0,1))
