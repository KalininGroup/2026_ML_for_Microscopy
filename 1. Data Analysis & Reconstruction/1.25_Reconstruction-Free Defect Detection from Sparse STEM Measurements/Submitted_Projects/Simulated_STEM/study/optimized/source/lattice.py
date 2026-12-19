"""Measured-only WSe2 lattice registration. No references or checkpoint data."""
import numpy as np
from scipy.fft import fft2
from scipy.ndimage import gaussian_filter,gaussian_filter1d
from scipy.interpolate import CubicSpline
TAU=2*np.pi
FIRST=np.array([[1.,0.],[0.,1.],[-1.,1.]])
SECOND=np.array([[1.,1.],[2.,-1.],[-1.,2.]])
PIX=np.arange(1024)+.5
BC=np.arange(32)*32+16
ROW,COL=np.indices((32,32))
X=BC[COL]-512
Y=BC[ROW]-512
J,I=np.mgrid[-65:66,-65:66]
IJ=np.column_stack([I.ravel(),J.ravel()])
def failed(reason):
    return dict(ok=False,reason=reason,xy=np.empty((0,2)),wxy=np.empty((0,2)),ij=np.empty((0,2),int),
                basis=np.zeros((2,2)),reciprocal=np.zeros((2,2)),offset=np.zeros(2),drift=np.zeros(1024))
def wave(f,x,y,drift=None):
    ax=np.exp((-1j*TAU*f[0])*PIX)
    ay=np.exp((-1j*TAU)*(f[1]*PIX-(0 if drift is None else f[0]*drift)))
    return ax[x]*ay[y]
def phasefit(f,obs,x,y,bins):
    u=obs*wave(f,x,y)
    c=(np.bincount(bins,u.real,minlength=1024)+1j*np.bincount(bins,u.imag,minlength=1024)).reshape(32,32)
    gx=np.angle((c[:,1:]*c[:,:-1].conj()).sum())/(32*TAU)
    gy=np.angle((c[1:,:]*c[:-1,:].conj()).sum())/(32*TAU)
    phase=gx*X+gy*Y
    a=c*np.exp((-1j*TAU)*phase)
    residual=np.angle(a*a.sum().conj())/TAU
    w=np.minimum(abs(a),np.median(abs(a))*1.5)
    d=np.stack([X,Y,np.ones_like(X)],axis=-1).reshape(-1,3)
    beta=np.linalg.lstsq(d*w.ravel()[:,None],(residual*w).ravel(),rcond=None)[0]
    return f+np.array([gx,gy])+beta[:2],c
def register(z,m):
    if m.shape!=(1024,1024) or z.shape!=m.shape or m.dtype!=bool:raise ValueError('Expected Boolean support and aligned 1024² observations.')
    y,x=np.nonzero(m)
    v=z[y,x].astype(float)
    if len(v)<30000 or not np.isfinite(v).all() or v.std()<=0:return failed('insufficient signal')
    den=np.bincount(y,minlength=1024)
    smooth=lambda q:gaussian_filter1d(q.astype(float),12.,mode='nearest')
    den=smooth(den)
    if den.min()<1.:return failed('row coverage')
    avg=smooth(np.bincount(y,v,minlength=1024))/den
    scale=np.sqrt(np.maximum(smooth(np.bincount(y,v*v,minlength=1024))/den-avg**2,1e-20))
    obs=(v-avg[y])/scale[y]
    raw=np.zeros(m.shape,np.float32);raw[y,x]=obs
    spectrum=fft2(raw,workers=1,overwrite_x=True)
    freq=np.arange(-96,97)
    power=abs(spectrum[np.ix_(freq,freq)])
    radius2=freq[:,None]**2+freq[None,:]**2
    keep=(radius2>=(1024*.060)**2)&(radius2<=(1024*.085)**2)
    ry,rx=np.unravel_index(np.argmax(power*keep),power.shape)
    phi=(np.arctan2(freq[ry],freq[rx])+np.pi/6)%(np.pi/3)-np.pi/6
    r=np.sqrt(radius2[ry,rx])
    strengths=[];coarse=[];fit=[];blocks=[]
    bins=(y//32)*32+x//32
    for theta in phi+np.array([0,1,2])*np.pi/3:
        cx,cy=np.rint(r*np.array([np.cos(theta),np.sin(theta)])).astype(int)+96
        jj,ii=np.unravel_index(np.argmax(power[cy-5:cy+6,cx-5:cx+6]),(11,11))
        a,b=cx+ii-5,cy+jj-5
        f=np.array([freq[a],freq[b]])/1024
        strengths.append(power[b,a]/np.sqrt(len(v)))
        adj,c=phasefit(f,obs,x,y,bins)
        fit.append(adj);blocks.append(c);coarse.append(f)
    if min(strengths)<5:return failed('no first triad')
    F=np.linalg.pinv(FIRST)@np.array(fit)
    if abs(np.linalg.det(F))<.003 or abs(np.linalg.det(F))>.006:return failed('unsupported scale')
    truefreq=FIRST@F
    if np.max(np.linalg.norm(truefreq-fit,axis=1))>.00035:return failed('inconsistent triad')
    diff=truefreq-np.asarray(coarse)
    a=np.array(blocks)*np.exp(-1j*TAU*(diff[:,0,None,None]*X+diff[:,1,None,None]*Y))
    ph=np.angle(a.sum(2)*a.sum((1,2)).conj()[:,None])/TAU
    fx=truefreq[:,0]
    shift=-(fx@ph)/(fx@fx)
    shift=gaussian_filter1d(shift,.45,mode='nearest')
    drift=CubicSpline(BC,shift,bc_type='natural')(PIX)
    # Three second-shell modes have identical W and Se phases. Their origin has three possible cosets.
    terms=np.array([(obs*wave(f,x,y,drift)).mean() for f in (SECOND@F)])
    if min(abs(terms))*np.sqrt(len(v))<3:return failed('no second triad')
    psi=-np.angle(terms)/TAU
    origin=np.linalg.solve(SECOND[:2],psi[:2])
    origin+=np.linalg.pinv(SECOND)@((psi-SECOND@origin+.5)%1-.5)
    options=origin+np.arange(3)[:,None]*np.array([1/3,-1/3])
    u=np.array([(obs*wave(f,x,y,drift)).mean() for f in truefreq])
    response=np.real(np.exp(1j*TAU*(options@FIRST.T))@u)
    hollow,se,w=np.argsort(response)
    if min(response[w]-response[se],response[se]-response[hollow])<.02:return failed('coset degeneracy')
    basis=np.linalg.inv(F).T
    def sites(t):
        off=(options[t]+np.rint(np.array([512,512])@F.T-options[t]))@basis
        xy=IJ@basis+off
        xy[:,0]+=np.interp(xy[:,1],PIX,drift)
        include=((xy>=0)&(xy<1024)).all(1)
        return xy[include],IJ[include],off
    xy,ij,offset=sites(se)
    wxy,_,woff=sites(w)
    return dict(ok=True,reason='',xy=xy,wxy=wxy,basis=basis,reciprocal=F,offset=offset,drift=drift,ij=ij,
                w_offset=woff,contrast=response,strength=np.asarray(strengths),_x=x,_y=y,_obs=obs)

def standard(raw):
    center=np.median(raw)
    return (raw-center)/max(1.4826*np.median(abs(raw-center)),1e-7)
def physical_scores(z,m,g,extra=True):
    if not g['ok']:raise ValueError('Failed registration')
    y,x=g['_y'],g['_x'];v=g['_obs'];F=g['reciprocal']
    dx=x+.5-g['drift'][y]-g['offset'][0]
    dy=y+.5-g['offset'][1]
    u=dx*F[0,0]+dy*F[0,1];w=dx*F[1,0]+dy*F[1,1]
    i=np.rint(u).astype(np.int32);j=np.rint(w).astype(np.int32)
    fold=(i+j)&1
    # Complementary cell groups. Each Se center and its inner samples enter one group.
    k=80
    fi=np.floor((u-i+.5)*k).astype(np.int32)%k
    fj=np.floor((w-j+.5)*k).astype(np.int32)%k
    pixel=fi*k+fj
    index=fold*(k*k)+pixel
    def pool(weights=None):
        h=np.bincount(index,weights,minlength=2*k*k).reshape(2,k,k)
        return gaussian_filter(h.astype(float),(0,1.15,1.15),mode='wrap')
    support=np.maximum(pool(),1.e-10)
    profile=pool(v)/support
    var=np.maximum(pool(v*v)/support-profile**2,.002)
    lookup=(1-fold)*(k*k)+pixel
    mu=profile.ravel()[lookup]
    residual=mu-v
    line=fold*1024+y
    nrow=np.bincount(line,minlength=2048)
    row=np.bincount(line,residual,minlength=2048)/np.maximum(nrow,1.)
    corrected=residual-row[(1-fold)*1024+y]
    # Use only measured points falling in each projected Se neighborhood.
    table=np.full(256**2,-1,np.int32)
    table[(g['ij'][:,0]+128)*256+g['ij'][:,1]+128]=np.arange(len(g['ij']))
    address=(i+128)*256+j+128
    ids=table[address]
    xy=g['xy'][ids]
    r2=(x+.5-xy[:,0])**2+(y+.5-xy[:,1])**2
    keep=(ids>=0)&(r2<=30.25)
    ids=ids[keep];r2=r2[keep];dev=corrected[keep]
    n=len(g['ij'])
    agg=lambda a:np.bincount(ids,a,minlength=n)
    total=agg(np.ones(len(ids)))
    bg=np.quantile(profile,.05)
    h=np.maximum(mu[keep]-bg,.0)*np.exp(-r2/48.)
    g2=np.exp(-r2/8.)
    prec=1./var.ravel()[lookup[keep]]
    def test(h,resid,wt=1.):
        val=agg(h*wt*resid)/np.sqrt(np.maximum(agg(wt*h*h),1.e-10))
        return standard(val)
    result={'weighted':test(h,dev,prec)}
    if extra:
        core=(r2<10.24).astype(float)
        ring=(r2>16).astype(float)
        observed=v[keep]
        def avg(h):
            return agg(h*observed)/np.maximum(agg(h),.01)
        result.update(center=standard(-avg(core)),ring=standard(avg(ring)-avg(core)),
               gaussian=test(g2,dev),weighted_gaussian=test(g2,dev,prec),
               plain=test(h,dev),nocorrect=test(h,residual[keep],prec))
    return result
def score(z,m,g):
    return physical_scores(z,m,g,False)['weighted']
