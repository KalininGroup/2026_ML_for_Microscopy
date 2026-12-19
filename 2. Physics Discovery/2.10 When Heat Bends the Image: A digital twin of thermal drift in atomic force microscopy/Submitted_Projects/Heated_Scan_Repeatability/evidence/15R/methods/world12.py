"""Simulated instrument. Only observables cross to the estimator."""
import engine,acquisition as acq,schedule,casebook
import numpy as np
from camera import X,Y
from design12 import route
def world(i,stress=None):
    p=engine.rng(19,i,1)
    j=int(p.integers(3));code=schedule.PROGRAMMES[j];ann=int(p.choice(casebook.ANNOUNCED))
    sign=p.choice([-1.,1.]);thermal_sign=p.choice([-1.,1.])
    trans=bool(p.integers(2))
    if stress=='transfer':trans=True
    if stress=='severe':trans=False
    cond='transfer_early' if trans else 'harsh_late'
    dev=acq.prepare(acq.family(cond),i)
    lag,bias,creep=acq.scenario(cond)
    event=ann+lag
    t,H,D,err=engine.temporal(dev,code,event,.5)
    assert err<2e-10
    sensors=engine.sensors(dev,t,H,engine.rng(5,i,j,21))
    survey=engine.landmark(t,D,None,engine.rng(5,i,j,31))
    tau=np.exp(engine.rng(5,i,71).uniform(np.log(8.),np.log(60.)))
    amp=engine.rng(5,i,303).uniform(1.8,4.2) if trans else 3.
    D[:,2]+=thermal_sign*amp*(-np.expm1(-np.maximum(0.,t-event)/tau))
    plane=p.choice([-1.,1.])*.20*((np.arange(961)+.5)/480.5-1.)
    onset=int(p.integers(96,233))
    pix=p.normal(0,.25,(2,961));lat=p.normal(0,1.5,(5,2));off=p.normal(0,.20,5)+bias*p.normal()
    drift=p.choice([-1.,1.])*creep
    off[1:]+=drift*(np.arange(1,5)**(.5 if trans else 1.))
    truth=dict(trajectory=D,clock=t,thermal=H,actual_event=event,axis=plane,delta=sign,reference_motion=onset)
    return dict(code=code,ann=ann,i=i,ts=t,D=D,sensor=sensors,survey=survey,plane=plane,lat=lat,off=off,pix=pix,sign=sign,cross=p.choice([-1.,1.]),onset=onset,truth=truth,cond=cond)
def raw(w,path,kind):
    common=[];vs=path.visits()
    for j,v in enumerate(vs):
        ids=route(v,j,kind);times=v.pixels
        xx,yy,zz=(np.interp(times,w['ts'],a)for a in w['D'].T)
        x=X.ravel()[ids]+xx+w['lat'][j,0];y=Y.ravel()[ids]+yy+w['lat'][j,1]
        h=8*np.exp(-(x*x+y*y)/(2.*65.**2))
        z=h+zz+w['pix'][int(j>0),ids]+w['plane'][ids]+w['off'][j]
        common.append(z)
    return common
def alter(w,path,kind,common,law):
    visits=path.visits();xs=[];acc=0.;q=0;first=900.
    for j,v in enumerate(visits):
        t=v.pixels;z=common[j].copy()
        if law=='tilt':z+=w['cross']*.25*X.ravel()[route(v,j,kind)]/336
        if law=='preexisting'or (law not in ('clean','tilt')and j>0 and t[0]>=w['onset']):
            speed=w['sign']*(.06 if law=='slow' else .12)
            if law=='alternating' and q%2:speed*=-1
            if law=='offset':
               z+=acc+speed*(t-t[0]);acc+=speed*np.ptp(t)
            else:z+=speed*(t-v.center)
            first=min(first,v.release);q+=1
        xs.append(z)
    survey=w['survey'] if law!='tilt'else w['survey']+w['cross']*.25*X/336
    return survey,xs,int(first)

# Additional laws in the independent comparison. The clean and prior controlled
# slip treatments above remain unchanged. The global clock laws are evaluated
# directly in physical sample time, through the middle of a visit when applicable.
standard_alter=alter
def alter(w,path,kind,common,law):
    if law not in ('ramp','sweep','quiet_lag','pulse'):
        return standard_alter(w,path,kind,common,law)
    survey=w['survey'].copy();xs=[];first=900.
    for j,v in enumerate(path.visits()):
        t=v.pixels;z=common[j].copy();ids=route(v,j,kind)
        if law=='quiet_lag':
            # Finite first-order carry from the preceding pixel, correlated
            # detector perturbation and a small signed trace bias.
            prev=np.r_[z[0],z[:-1]]
            direction=np.sign(np.diff(np.r_[ids[0]%31,ids%31]))
            r=engine.rng(20,w['i'],j,173)
            from scipy.signal import lfilter
            jitter=lfilter([.045],[1.,-.70],r.normal(size=len(t)))
            z+=.065*(prev-z)+.025*direction+jitter
        elif j:
            if law=='pulse':
                if t[0]>=w['onset'] and first==900:
                    z+=w['sign']*.12*(t-v.center);first=v.release
            elif t[-1]>w['onset']:
                elapsed=np.maximum(0.,t-w['onset'])
                delta=elapsed if law=='ramp' else 12.-np.abs(12.-np.mod(elapsed,24.))
                z+=w['sign']*.12*delta;first=min(first,v.release)
        xs.append(z)
    return survey,xs,int(first)

# Additional continuous-time motion in the presence of directional and correlated error.
base_alter=alter
def alter(w,path,kind,common,law):
    if law not in ('lag_ramp','lag_sweep','lag_pulse','lag_slow'):
        return base_alter(w,path,kind,common,law)
    z=law[4:]
    if z=='slow':z='ramp'
    survey,xs,first=base_alter(w,path,kind,common,z)
    if law=='lag_slow':xs=[p+.5*(x-p) for x,p in zip(xs,common)]
    survey,ys,_=base_alter(w,path,kind,xs,'quiet_lag')
    return survey,ys,first
# Distinguish continuous slow motion from the release-centered law in 12B.
with_lag=alter
def alter(w,path,kind,common,law):
    if law!='half_ramp':return with_lag(w,path,kind,common,law)
    survey,xs,first=base_alter(w,path,kind,common,'ramp')
    return survey,[p+.5*(x-p)for x,p in zip(xs,common)],first

# Study 14: new movement laws, precommitted separately from previous panels.
old_alter=alter
def alter(w,path,kind,common,law):
    if law in ('lag_reset','lag_weak','weak_sweep','held_slow','weak_alt','lag_alt','powerless','jump_quiet','jump_slow'):
        first=900;survey=w['survey'].copy();xs=[]
        for j,v in enumerate(path.visits()):
            t=v.pixels;z=common[j].copy()
            if j:
                added=t-t[0]-np.arange(len(t))*4./961
                start=w['onset']
                if law in ('lag_reset','held_slow','weak_alt','lag_alt','powerless','jump_slow') and t[0]>=start:
                    tau=t-v.center
                    if law in ('held_slow','powerless'):
                        tau=tau-(.50 if law=='held_slow'else 1.)*(added-(added[0]+added[-1])*.5)
                    delta=w['sign']*.06*tau
                    if law in ('weak_alt','lag_alt') and first!=900:delta*=-1
                    z+=delta;first=min(first,v.release)
                elif law in ('weak_sweep','lag_weak')and t[-1]>start:
                    dur=np.maximum(0.,t-start)
                    delta=12.-np.abs(12.-np.mod(dur,24.))
                    z+=w['sign']*.06*delta;first=min(first,v.release)
                if law in ('jump_quiet','jump_slow'):
                    # One +/- 0.05 nm restart bias after a >50ms interior halt.
                    z+=.05*w['cross']*(np.cumsum(np.r_[False,np.diff(t)>.05])>0)
            xs.append(z)
        if law.startswith('lag_'):
            _,xs,_=old_alter(w,path,kind,xs,'quiet_lag')
        return survey,xs,int(first)
    return old_alter(w,path,kind,common,law)

prior_alter=alter
def alter(w,path,kind,common,law):
    if law not in ('quiet_bias','quiet_biaslag','bias_reset','biaslag_ramp'):
        return prior_alter(w,path,kind,common,law)
    mode={'quiet_bias':'clean','quiet_biaslag':'clean','bias_reset':'slow','biaslag_ramp':'half_ramp'}[law]
    survey,xs,first=prior_alter(w,path,kind,common,mode)
    for j,v in enumerate(path.visits()):
        if not j:continue
        dt=np.maximum(0.,np.diff(v.pixels)-4/961.)
        if dt.sum()>1e-8:
            xs[j]=xs[j]+.020*w['cross']*(np.r_[0.,np.cumsum(dt)]/dt.sum()-.5)
    if law in ('quiet_biaslag','biaslag_ramp'):
        _,xs,_=prior_alter(w,path,kind,xs,'quiet_lag')
    return survey,xs,first
