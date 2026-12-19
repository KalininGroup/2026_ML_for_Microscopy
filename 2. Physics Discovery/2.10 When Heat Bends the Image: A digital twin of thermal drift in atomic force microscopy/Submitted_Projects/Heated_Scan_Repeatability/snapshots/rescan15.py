"""Restart decisions from the stage program and a prefix of holder thermometry."""
from pathlib import Path as P
import numpy as np
from scipy.signal import lfilter
import math,csv
import reset_bound as proof
import robust_bound as robust
import physics as ph
END=1800
START=96.+.525/128
TIMES=(96+1.25*np.arange(128)[:,None]+1.05*(np.arange(128)[None]+.5)/128.).ravel()
LIM=1.
TICKS=np.arange(END+1)
def setup():
    n=ph.apparatus();r,U,b=ph.modes(n);k=list(ph.CORNERS.values());D,A=robust.six_loads(n)
    box=robust.robust_factors(n,r,U,k,ph.LAG,START,mechanical=.05,source_fraction=.05,rate_range=(.95,1.05))
    f=box['upper_nm_per_K'];assert 54.86<f[-1]<54.865
    # Resolve all temperature inputs in the same normalized modal basis.
    gamma=np.linspace(.95,1.05,9)
    slow=gamma[:-1,None]*r;fast=gamma[1:,None]*r
    factor=(abs(b)+.05*(abs(U).T@n.S))*np.linalg.norm(abs(U.T@n.P)+.05*abs(U.T@D)@abs(A),axis=1)
    x0=U.T@n.C;carry=x0[:,None]*(U.T@n.P)
    forecast=np.linalg.norm(np.exp(-np.outer(TIMES,r))@carry,axis=1).max()
    # A pressure-free decay, no new external heating during the wait.
    return dict(n=n,r=r,U=U,b=b,ids=k,D=D,A=A,box=f,low=slow,high=fast,scale=factor,
           env=np.exp(-(TICKS[:,None,None]+START)*slow[None,:,:]),uniform=np.linalg.norm(n.P.sum(0)),delay=forecast)
def spec(i,seed):
    v=np.random.default_rng(np.random.SeedSequence([seed,i]));seq=[[0.,0.]]
    duration=0
    for _ in range(int(v.integers(1,3))):
        height=v.uniform(3.,15.);a=int(v.integers(20,81));b=int(v.integers(15,161));c=int(v.integers(30,121));d=int(v.integers(0,91))
        seq.extend([[duration+a,height],[duration+a+b,height],[duration+a+b+c,0.]])
        duration+=a+b+c+d
        if d:seq.append([duration,0.])
    return dict(i=i,profile=seq,rate=v.uniform(.95,1.05),source=v.uniform(.95,1.05,36),
                loads=v.uniform(.95,1.05,(6,3)),bias=v.uniform(-.003,.003,4))
def forcing(q):return np.interp(np.arange(int(q[-1,0])+1),q[:,0],q[:,1])
def weights(r):
    # Exact state transition under a linearly interpolated unit-length input.
    r=np.asarray(r);h=-np.expm1(-r)/r;b=(1.-h)/r
    return h-b,b
def terminal(knots,rate):
    # Integral at the terminal time. All contributions are positive.
    h=float(knots[-1,0]);a=knots[:,0];dh=np.diff(a);v=knots[:,1]
    decay=rate[...,None]*dh
    w0,w1=weights(decay)
    return np.sum(np.exp(-rate[...,None]*(h-a[1:]))*dh*(w0*v[:-1]+w1*v[1:]),axis=-1)
def thermal(z,r,v):
    c,d=weights(r)
    x=np.zeros((len(v),len(r)))
    e=np.exp(-r)
    inc=(c*v[:-1,None]+d*v[1:,None])*z
    for k,y in enumerate(inc):x[k+1]=x[k]*e+y
    return x
def readout(q,m):
    p=np.array(q['profile']);z=m['U'].T@(m['n'].S*np.r_[q['source'],[1.]*4]);r=m['r']*q['rate']
    y=thermal(q['rate']*z,r,forcing(p));coeff=y[-1]
    assert np.max(abs(coeff-q['rate']*z*terminal(p,r)))<2e-9
    M=m['D']@(m['A']*q['loads'])
    a=coeff[:,None]*(m['U'].T@M)
    x=np.concatenate([y@ m['U'][m['ids']].T,(np.exp(-np.outer(TICKS[1:],r))*coeff)@m['U'][m['ids']].T])
    T=np.empty_like(x)
    for j,tau in enumerate(ph.LAG):
        alpha=np.exp(-1/tau)
        T[:,j]=lfilter([1.-alpha],[1.,-alpha],x[:,j])
    assert np.min(T)>-1.e-9
    current=T[-(END+1):]+q['bias']+ph.BIAS
    return r,a,np.asarray(current),np.asarray(T[0]+q['bias']+ph.BIAS)
def command(m,seq):
    p=np.asarray(seq)
    upper=m['scale']*terminal(p,m['low'])*m['high']/m['r'][None,:]
    return np.einsum('tbj,bj->tb',m['env'],upper).max(1)
def actual(r,a):
    # When the signed derivative is proved, all subsequent pixel norms are no larger.
    # Without that proof, check the finite raster directly whenever a decision may hinge on it.
    e=np.exp(-np.outer(START+TICKS,r))
    peak=np.linalg.norm(e@a,axis=1)
    v,c=proof.norm_sign_terms(r,a,START)
    good=(v>c)
    if not good:
        upper=e@np.linalg.norm(a,axis=1)
        for t in np.flatnonzero((peak<=LIM)&(upper>LIM)):
            peak[t]=exact(r,a,int(t))
    return peak,good
def exact(r,a,w):return float(np.linalg.norm(np.exp(-np.outer(TIMES+w,r))@a,axis=1).max())
def first_safe(values):
    earlier=np.flatnonzero(values>LIM)
    return int(earlier[-1])+1 if len(earlier)else 0
def first(x,lim=1.):
    idx=np.flatnonzero(x<=lim);return int(idx[0])if len(idx)else END+1
def predict(m,knots,readings,baseline):
    T=readings-baseline
    mx=T.max(1);ne=T[:,-1]
    history=command(m,knots)
    neb=m['box'][-1]*ne;corners=(T*m['box']).min(1)
    carry=np.exp(-TICKS*m['r'][0]*.95)
    carried=carry*np.minimum.accumulate(corners/carry)
    xx=(readings[:,-1]-ph.BIAS[-1]+.003)*m['box'][-1]
    b=m['b']*terminal(np.asarray(knots),m['r'])
    nominal,_=actual(m['r'],b[:,None]*(m['U'].T@m['n'].P))
    return dict(HF=np.minimum(carried,history),command=history,NE=neb,four=carried,four_now=corners,NE_3mK=xx,
          uniform=mx*m['uniform'],uniform_clock=mx*m['delay'],nominal=nominal,
          empirical_NE=ne,empirical_max=mx,empirical_model=nominal)
def fit(m,N,seed,heartbeat):
    cut={k:np.inf for k in ['empirical_NE','empirical_max','empirical_model']};tape=[]
    for i in range(N):
        if i%8==0: heartbeat()
        q=spec(i,seed);r,a,y,y0=readout(q,m);peaks,monotone=actual(r,a);w=first_safe(peaks)
        assert w<=END
        scores=predict(m,q['profile'],y,y0)
        row=dict(id=i,required=w,monotone=monotone)
        for k in cut:
            b=float(np.min(scores[k][:w]))if w else 1.e6
            row[k]=b;cut[k]=min(cut[k],b)
        tape.append(row)
    vals=[r['required']for r in tape]
    return dict(cuts={k:float(np.nextafter(v,-np.inf))for k,v in cut.items()},maximum=max(vals),percentile99=int(np.quantile(vals,.99,method='higher'))),tape
def policies(m,knots,y,y0,fit):
    v=predict(m,knots,y,y0)
    w={k:first(x,fit['cuts'].get(k,1.))for k,x in v.items()}
    w.update(immediate=0,fixed=fit['maximum'],fixed99=fit['percentile99'])
    return w
