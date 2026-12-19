"""One image in. One intensity image out. Coordinates come only from the fixed finder."""
import numpy as np
from scipy.ndimage import gaussian_filter as blur, median_filter
from starter.baseline import predict

def clean(im):
    mixed=np.diff(np.diff(im,axis=1),axis=0)
    noise=np.median(np.abs(mixed-np.median(mixed)))/1.349
    med=median_filter(im,3)
    clipped=np.minimum(im,med+np.maximum(.55,4*noise))
    # Suppress broad row offsets and illumination gradients.
    rows=np.quantile(clipped,.28,axis=1)
    offsets=rows-median_filter(rows,9)
    z=clipped-offsets[:,None]*.82
    # Lower tail for Gaussian noise with positive sparse peaks.
    bg=np.quantile(z,.18,axis=0)
    bg=np.polyval(np.polyfit(np.arange(z.shape[1]),bg,1),np.arange(z.shape[1]))
    return z-bg-.78*noise,noise

def simple(im):
    z,n=clean(im)
    v=blur(z,.82)
    return np.maximum(v-max(.035,.87*n),0)

def detect(im, method):
    if method == 'gauss1':
        return predict(im, 1., 4, .25)
    transform = {'raw1': lambda x: x, 'simple1': simple, 'crystal1': crystal}
    return predict(transform[method](im), 0., 4, .25)


def lattice(z):
    """Estimate orthogonal fundamental frequencies, then register their phases."""
    size=256
    f=np.abs(np.fft.fft2(z,s=(size,size),axes=(0,1)))
    a,b=np.indices((60,60))
    power=np.sqrt(f[a,b]*f[b,-a])
    radius=np.hypot(a,b)/size
    power[(radius<.09)|(radius>.235)]=0
    j,i=np.unravel_index(power.argmax(),power.shape)
    def refine(v,u):
        tri=np.log(f[(v+np.arange(-1,2))%size,u%size]+1e-8)
        return v+np.clip(.5*(tri[0]-tri[2])/min(-1e-6,tri[0]-2*tri[1]+tri[2]),-.5,.5)
    # Spectrum coordinates are row and column. The second peak is at (i,-j).
    def dx(v,u):
        tri=np.log(f[v%size,(u+np.arange(-1,2))%size]+1e-8)
        return u+np.clip(.5*(tri[0]-tri[2])/min(-1e-6,tri[0]-2*tri[1]+tri[2]),-.5,.5)
    y=(refine(j,i)-dx(i,-j))/(2*size)
    x=(dx(j,i)+refine(i,-j))/(2*size)
    k=np.array([[y,x],[x,-y]])
    yy,xx=np.indices(z.shape)
    pix=np.stack([yy.ravel(),xx.ravel()],axis=1)
    phase=-np.angle(np.exp(-2j*np.pi*(k@pix.T))@z.ravel())/(2*np.pi)
    grid=np.indices((49,49)).reshape(2,-1).T-24
    q=(grid+phase)@np.linalg.inv(k.T)
    return q[((q>=1)&(q<np.array(z.shape)-1)).all(axis=1)]

def crystal(im):
    """Alternating fit of positive spot intensities and positions to one noisy frame."""
    z,n=clean(im)
    q=lattice(z)
    p=q.copy()
    H,W=z.shape
    offsets=np.indices((9,9)).reshape(2,-1).T-4
    ij=np.round(q).astype(int)[:,None,:]+offsets
    ok=((ij>=0)&(ij<[H,W])).all(axis=-1)
    ind=np.clip(ij[...,0]*W+ij[...,1],0,H*W-1)
    a=np.zeros(len(q))
    w=1.13
    # Fit the low background jointly so vacant sites can remain empty.
    field=np.zeros_like(z)
    y,x=np.indices(z.shape)
    basis=np.stack([np.ones_like(x),x/W],axis=2).reshape(-1,2)
    inv=np.linalg.pinv(basis)
    obs=im.copy()
    obs=np.minimum(obs,median_filter(obs,3)+max(.55,4*n))
    for it in range(10):
        delta=ij-p[:,None,:]
        d2=np.sum(delta**2,axis=2)
        g=np.exp(-.5*d2/w**2)*ok
        def render(v):
            return np.bincount(ind.ravel(),weights=(g*v[:,None]).ravel(),minlength=H*W).reshape(H,W)
        field=render(a)
        r=(obs-field).ravel()
        bg=basis@(inv@r)
        r=(r-bg).reshape(H,W)
        row=np.median(r,axis=1)
        r-=row[:,None]*np.clip(1-2*n*n/(W*(np.var(row)+1e-9)),0,.95)
        e=r.ravel()[ind]
        a=np.maximum(0,a+.92*np.sum(e*g,axis=1)/np.sum(g*g,axis=1))
        if it<1: continue
        grad=g[:,:,None]*a[:,None,None]*delta/(w*w)
        prior=(max(n,.03)/.32)**2
        step=((grad*e[...,None]).sum(axis=1)-prior*(p-q))/((grad**2).sum(axis=1)+prior)
        p=q+np.clip(p-q+.75*step,-.93,.93)
        dw=g*a[:,None]*(d2/w**2-1)/w
        w=np.clip(w+.5*(dw*e).sum()/max(.01,(dw**2).sum()),.93,1.4)
    # Smooth bounded response keeps weak supported sites visible after percentile scaling.
    keep=a>max(.14,1.25*n)
    g=np.exp(-.5*((ij-p[:,None,:])**2).sum(axis=2)/.88**2)*ok
    return render(np.sqrt(a)*keep)
