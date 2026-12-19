"""AFM-grid reconstruction with explicit forward model and ambiguity witness."""
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d, map_coordinates
from run import centers

def forward(fine,loc):
    return map_coordinates(gaussian_filter(fine,2),loc.T,order=1,mode='nearest').reshape(22,40)

def ambiguity(fine,loc):
    # Project an oscillatory row into the null space of the exact 40×128
    # horizontal blur and linear sampling matrix. Gaussian blur is separable.
    x=loc[:40,1].clip(0,127)
    i=np.floor(x).astype(int)
    kernel=gaussian_filter1d(np.eye(128),2,axis=0)
    op=kernel[i]+(x-i)[:,None]*(kernel[np.minimum(i+1,127)]-kernel[i])
    v=(-1.)**np.arange(128)
    v-=np.linalg.lstsq(op,op@v,rcond=None)[0]
    v/=np.sqrt(np.mean(v**2))
    if fine.min()<=0:
        raise ValueError('nonpositive fit cannot certify this positive witness')
    scale=min(100.,.9*fine.min()/np.max(np.abs(v)))
    return fine+scale*v

def reconstruct(model,maps,pl):
    pos=centers()
    y=pl.ravel()
    inputs=model.features(maps)
    _,optical,fine=inputs
    grid=np.stack(fine,axis=-1).reshape(8192,-1)
    f,d,a=model.fit(inputs,pos,y)
    loc=pos+d
    inside=((loc>=0)&(loc<=[63,127])).all(axis=1)
    latent=f(grid).reshape(64,128)
    blurred=gaussian_filter(latent,2)
    projected=forward(latent,loc)
    X=model.sample(optical,pos,d)
    np.testing.assert_allclose(projected.ravel(),f(X),rtol=0,atol=1e-8)
    # Conditional Bayesian ridge scale with empirical residual variance.
    mu,sd=X.mean(0),X.std(0)+1e-12
    Z=(X-mu)/sd
    gram=Z.T@Z
    inv=np.linalg.inv(gram+a*np.eye(gram.shape[0]))
    df=1+np.trace(inv@gram)
    var=np.sum((y-f(X))**2)/max(1,len(y)-df)
    q=(grid-mu)/sd
    cond=np.sqrt(var*(1/len(y)+np.sum((q@inv)*q,axis=1)))
    # Sensitivity of the *same* fit and alignment to deleting five columns.
    groups=np.floor(pos[:,1]/16)
    residual,deleted,translations=[],[],[]
    for g in np.unique(groups):
        keep=groups!=g
        f_i,d_i,_=model.fit(inputs,pos[keep],y[keep])
        residual.extend(abs(f_i(model.sample(optical,pos[~keep],d_i))-y[~keep]))
        deleted.append(f_i(grid))
        translations.append(d_i)
    w=np.sort(residual)[int(np.ceil(.9*(len(residual)+1)))-1]
    yy,xx=np.indices((64,128))
    rc=np.array([(yy-d[0]+.5)*22/64-.5,(xx-d[1]+.5)*40/128-.5])
    registered=map_coordinates(pl,rc,order=1,mode='constant',cval=np.nan)
    witness=ambiguity(latent,loc)
    np.testing.assert_allclose(forward(witness,loc),projected,rtol=0,atol=1e-7)
    return dict(method=model.METHOD,topo_m=maps['pub_topo'],topo_detrended_m=model.static(maps)[0],
                pl_registered=registered,registered_mask=np.isfinite(registered),
                fine=latent,fine_conditional_sd=cond.reshape(64,128),
                fine_deletion_sd=np.std(deleted,axis=0,ddof=1).reshape(64,128),
                deletion_shifts=np.array(translations),alternative_fine=witness,
                blurred=blurred,projection=projected,optical_lower=projected-w,optical_upper=projected+w,
                inside=inside.reshape(22,40),afm_yx=loc.reshape(22,40,2),shift_yx=np.array(d),alpha=a)
