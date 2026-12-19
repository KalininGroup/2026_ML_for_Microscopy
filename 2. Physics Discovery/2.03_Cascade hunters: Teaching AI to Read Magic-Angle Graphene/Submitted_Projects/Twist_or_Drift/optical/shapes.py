"""Independent, empirical step fits to Hu reflectance with peak position controls.

Usage: python optical/shapes.py --out shape_fit --device 2
Pass --device cpu for the same equations via NumPy. No training.
"""
from pathlib import Path
import numpy as np
from scipy.interpolate import make_smoothing_spline
from scipy.ndimage import gaussian_filter1d
from cascade_hunters.io import data_dir
import json,argparse,itertools,hashlib
CENTRES=np.arange(-90,91)*.05
WIDTHS=np.geomspace(.35,5.,24)
NAMES=['raw','filtered']
SCALES=[.035,.05,.075]
BASE=['gaussian','spline']
MODELS=['fixed','step','even']
GUIDE=(-24.,24.)
LIM=.38
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def orth(A):
    u=A.mean(-1,keepdims=True)
    t=np.linspace(-1.,1.,A.shape[-1])
    return A-u-((A@t)/(t@t))[...,None]*t

def fit(D,t,kind,xp):
    # Variable projection. First remove constant and slope, then project onto
    # a unit vector for the step and optionally an orthonormal shape vector.
    widths=WIDTHS if kind!='fixed' else np.array([2.])
    c=np.repeat(CENTRES,len(widths))
    w=np.tile(widths,len(CENTRES))
    z=(t[None,:]-c[:,None])/w[:,None]
    F=orth(-np.arctan(z))
    v=np.linalg.norm(F,axis=1)
    Q=F/v[:,None]
    E=orth(D)
    y=xp.asarray(E)
    a=y@xp.asarray(Q.T.copy())
    improvement=a*a
    if kind=='even':
        B=orth(1./(1.+z*z))
        b=(B*Q).sum(1)
        V=B-b[:,None]*Q
        n=np.linalg.norm(V,axis=1)
        Q2=V/n[:,None]
        h=y@xp.asarray(Q2.T.copy())
        improvement+=h*h
        # The positive sign applies to the actual atan amplitude, after
        # subtracting the projection of the even term along Q.
        ok=(a-h*xp.asarray(b/n))>0.
    else:ok=a>0.
    score=xp.where(ok,improvement,-xp.inf)
    ii=xp.argmax(score,axis=1)
    yy=score[xp.arange(len(ii)),ii]
    if xp is not np:ii,yy=xp.asnumpy(ii),xp.asnumpy(yy)
    assert np.isfinite(yy).all()
    loss=(E*E).sum(1)-yy
    errors=[]
    for j in np.unique(np.linspace(0,len(ii)-1,11,dtype=int)):
        zz=z[ii[j]]
        X=[np.ones_like(t),t,-np.arctan(zz)]
        if kind=='even':X.append(1./(1.+zz*zz))
        X=np.array(X).T
        beta=np.linalg.lstsq(X,D[j],rcond=None)[0]
        assert beta[2]>0
        delta=abs(np.linalg.norm(D[j]-X@beta)**2-loss[j])
        errors.append(float(delta))
    assert max(errors)<2e-10
    boundary=(abs(c[ii])>4.49)
    if kind!='fixed':boundary|=np.isin(w[ii],[widths[0],widths[-1]])
    return c[ii],w[ii],np.sqrt(np.maximum(loss,0.)/len(t)),boundary,max(errors)

def control(xp):
    rng=np.random.default_rng(81462)
    n=192;t=np.arange(-80,81)*.125
    c=rng.choice(CENTRES[10:-10],n);w=rng.choice(WIDTHS[1:-1],n)
    z=(t[None,:]-c[:,None])/w[:,None]
    A=rng.uniform(.004,.012,(n,1))
    D=rng.normal(.008,.003,(n,1))+t*rng.normal(0.,.0004,(n,1))-A*np.arctan(z)+A*rng.uniform(-.9,.9,(n,1))/(1.+z*z)
    out={}
    for mode,s in [('clean',0.),('noise',.00045)]:
        d=D+rng.normal(0,s,D.shape)
        out[mode]={}
        for kind in MODELS:
            cc,ww,res,b,check=fit(d,t,kind,xp)
            u=abs(cc-c)
            out[mode][kind]=dict(n=n,median=float(np.median(u)),mean=float(u.mean()),p90=float(np.quantile(u,.9)),
                                 hits=int(b.sum()),max_ls=check,exact_both=int(((cc==c)&(ww==w)).sum()))
            if kind=='even' and not s:assert np.all(cc==c) and np.all(ww==w)
    return out

def trace(E,R,nu,half,kind,remove,xp):
    dx=np.median(np.diff(E))
    if remove:
        mean=R.mean(1)
        R=R-(mean-gaussian_filter1d(mean,1.8/dx))[:,None]
    der=-np.gradient(gaussian_filter1d(R,.95/dx,axis=0),E,axis=0)
    idx=np.where((E>=GUIDE[0])&(E<=GUIDE[1]))[0]
    guide=E[idx[np.argmax(der[idx],axis=0)]]
    t=np.arange(-8*half,8*half+1)*.125
    # A fit within the measured energy range only. Refuse to extrapolate.
    guide=np.clip(guide,E[0]+half,E[-1]-half)
    rows=np.stack([np.interp(g+t,E,r,left=np.nan,right=np.nan) for g,r in zip(guide,R.T)])
    assert np.isfinite(rows).all()
    c,w,err,b,check=fit(rows,t,kind,xp)
    q=[float(np.mean(b[abs(nu-n)<=LIM])) for n in range(1,4)]
    return c+guide,dict(width_median=float(np.median(w)),width_q10_q90=np.quantile(w,[.1,.9]).tolist(),
              boundary_by_peak=q,flag=bool(max(q)>.1),hits=int(b.sum()),rmse_median=float(np.median(err)),max_ls=check)

def locate(x,y):
    idx=[np.flatnonzero(abs(x-n)<=LIM+1.e-9) for n in range(1,4)]
    pos=np.array([x[j[np.argmax(y[j])]] for j in idx])
    residual=pos-np.arange(1,4)
    return residual,(abs(residual)>=LIM-.02-1e-8)

def analyze(nu,c,Z,scale,base):
    axis=np.arange(-2700,2701)*.002
    x=np.arange(0,2001)*.002
    curve=np.interp(axis,nu,c)
    if base=='gaussian':
        trend=gaussian_filter1d(curve,.75/.002,mode='reflect')
    else:
        # Match the half-power length scale approximately to the Gaussian baseline.
        length=.75/np.sqrt(2*np.log(2.))
        trend=make_smoothing_spline(nu,c,lam=length**4/np.median(np.diff(nu)))(axis)
    y=gaussian_filter1d(curve-trend,scale/.002)
    u=Z['nu'];v=Z['mu_meV'][np.argmin(Z['T_K'])]
    assert np.all(np.diff(u)>=0.) and u[0]<=x.min() and u[-1]>=x.max()
    g=gaussian_filter1d(np.interp(x,u,v),scale/.002,order=1)/.002
    h,c1=locate(axis,y);z,c2=locate(x,g)
    d=z-h
    return dict(hu=h.tolist(),zhang=z.tolist(),censored=(c1|c2).tolist(),n_valid=int((~(c1|c2)).sum()),
               offset=float(d.mean()),mae=float(np.mean(abs(d))),integer=float(np.mean(abs(h))),
               centred=float(np.mean(abs(d-d.mean()))),spacings_hu=(1+np.diff(h)).tolist(),
               spacings_zhang=(1+np.diff(z)).tolist(),spacing_mae=float(np.mean(abs(np.diff(d)))))

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--out',type=Path,required=True)
    p.add_argument('--device',default='cpu')
    a=p.parse_args()
    a.out.mkdir(parents=True,exist_ok=True)
    if a.device=='cpu':xp=np
    else:
        import cupy as xp
        xp.cuda.Device(int(a.device)).use()
        xp.get_default_memory_pool().set_limit(size=700*2**20)
    x=control(xp)
    print('control',x['clean']['even'],x['noise']['even'],flush=True)
    files=[data_dir()/'experiment'/file for file in ('hu2025/fig1c.npz','zhang2026/fig2c_mu.npz')]
    with np.load(files[0],allow_pickle=False) as src:
        nu=src['nu'];E=(src['photon_energy_eV']-1.77)*1000.;R=src['dR_over_R0']
        np.testing.assert_allclose((src['gate']-.02)/1.34*.8704/2.77*4.,nu,atol=1.e-10)
    with np.load(files[1],allow_pickle=False) as src:Z={k:src[k] for k in ('T_K','nu','mu_meV')}
    assert R.shape==(len(E),len(nu)) and np.all(np.diff(E)>0)
    traces={};score={};arr={}
    for filt,half,kind in itertools.product((0,1),(6,10,14),MODELS):
        tag='%s_%d_%s'%(NAMES[filt],half,kind)
        curve,meta=trace(E,R,nu,half,kind,filt,xp)
        traces[tag]=meta
        arr[tag]=curve
        for s,b in itertools.product(SCALES,BASE):
            key='%s_%s_%g'%(tag,b,s)
            score[key]=dict(track=tag,base=b,sigma=s,**analyze(nu,curve,Z,s,b))
        print(tag,meta['hits'],meta['flag'],score[tag+'_gaussian_0.05']['hu'],flush=True)
    selected='raw_10_even_gaussian_0.05'
    report=dict(method='Empirical shape diagnostic, filling axis from the supplied data. Tracks share all observations.',
           selected=selected,controls=x,inputs={f.name:digest(f) for f in files},
           centres_meV=CENTRES.tolist(),widths_meV=WIDTHS.tolist(),tracks=traces,score=score)
    (a.out/'report.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n')
    np.savez_compressed(a.out/'fit.npz',nu=nu,**arr)
    print(score[selected])
if __name__=='__main__':main()
