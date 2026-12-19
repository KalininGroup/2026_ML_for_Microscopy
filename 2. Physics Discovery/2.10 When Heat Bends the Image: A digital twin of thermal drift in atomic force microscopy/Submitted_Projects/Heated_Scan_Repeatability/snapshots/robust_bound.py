"""Calibration-box version of the sensor conversion in SENSORS.md.

Only NumPy algebra on the specified apparatus. No observations or state
histories. The rate interval scales the ENTIRE thermal generator, not its
individual links. The input box changes the stage source, not the sink.
"""
import numpy as np


def six_loads(net):
    """D maps node rises to six thermal contrasts; A maps contrasts to XYZ."""
    D = np.zeros((40,6),dtype=float)
    D[[0,8,27,35],0]=.25
    D[:,1]=D[:,0]
    D[38,1]=-1
    D[36,2],D[37,2]=1,-1
    D[0,3],D[35,3]=1,-1
    D[38,4],D[39,4]=1,-1
    D[:,5]=-D[:,0]
    D[39,5]=1
    A=np.array([[3.1,-1.5,.55],[2.6,3.,-.4],[15.,-8.,1.2],
                [1.2,2.,.2],[.9,-.6,.2],[.4,-.8,.2]])
    if np.shape(net.P)!=(40,3) or not np.allclose(D@A,net.P,rtol=0,atol=1.e-13):
        raise ValueError("Nominal mechanical map differs from the six-load fixture")
    return D,A


def _load_ratios(U,S,e):
    """Extrema of (U_j' f)/(U_1' f) for |f/S-1|<=e on heated sites."""
    active=S>0
    v=U[active]
    mass=v[:,0]*S[active]
    if not len(mass) or np.any(mass<=0):
        raise ValueError("Need an excited, strictly positive first mode")
    nominal=(v.T@S[active])/mass.sum()
    if e==0:
        return nominal,nominal.copy(),nominal.copy()
    ratios=v/v[:,0,None]
    order=np.argsort(ratios,axis=0)
    x=np.take_along_axis(ratios,order,axis=0)
    w=mass[order]
    P=np.vstack([np.zeros(v.shape[1]),np.cumsum(x*w,axis=0)])
    Q=np.vstack([np.zeros(v.shape[1]),np.cumsum(w,axis=0)])
    # Extremal weights put all lower ratios at one endpoint of the box
    # and all upper ratios at the opposite endpoint. Include both constants.
    lower=((1-e)*P[-1]+2*e*P)/((1-e)*Q[-1]+2*e*Q)
    upper=((1+e)*P[-1]-2*e*P)/((1+e)*Q[-1]-2*e*Q)
    lo,hi=lower.min(axis=0),upper.max(axis=0)
    lo[0]=hi[0]=nominal[0]=1.
    return nominal,lo,hi


def _sensor_prefix(c,blo,bhi,qlo,qhi):
    lower=np.minimum(c*blo,c*bhi)
    return np.cumsum(np.where(lower>=0,lower*qlo,lower*qhi),axis=1)


def _factor(prefix,margin,attenuation,older):
    out=np.full(len(prefix),np.inf)
    if older:
        valid=prefix.min(axis=1)>0
        out[valid]=np.max(margin[None,:]/prefix[valid],axis=1)
    else:
        suffix=np.minimum.accumulate(prefix[:,::-1],axis=1)[:,::-1]
        lower=np.max(attenuation[None,:]*suffix,axis=1)
        valid=(prefix.min(axis=1)>=0)&(lower>0)
        out[valid]=margin[-1]/lower[valid]
    return out


def robust_factors(net,rates,U,corners,lags,first_time_s,*,mechanical=.05,
                   source_fraction=0.,rate_range=(1.,1.),bins=60,loads=None):
    """Give simultaneous per-corner XYZ factors (nm/K) for a calibration box.

    mechanical: one relative half-width, one per row, or one per coefficient.
    source_fraction: independent relative half-width on effective source S.
    rate_range: positive lower and upper multipliers of all eigen-rates.
    loads: optionally a custom factorization (D,A) of the nominal P.
    See ROBUST.md for required signs, filtering, bounds, units and scope.
    """
    D,A=six_loads(net) if loads is None else (np.asarray(z,float) for z in loads)
    err=np.asarray(mechanical,float)
    if err.shape==(len(A),):
        err=err[:,None]
    e=np.broadcast_to(err,A.shape)
    E=np.abs(A)*e
    r,V,S,tau=map(lambda x:np.asarray(x,float),(rates,U,net.S,lags))
    ids=np.asarray(corners)
    t=float(first_time_s)
    l,h=map(float,rate_range)
    z=float(source_fraction)
    if (not all(np.isfinite(a).all() for a in (r,V,S,tau,D,A,E,e,t,l,h,z)) or
        t<0 or l<=0 or h<l or z<0 or z>=1 or np.any(e<0) or np.any(S<0) or
        np.any(tau<=0) or np.any(r<=0) or np.any(np.diff(r)<=0) or
        ids.ndim!=1 or ids.dtype.kind not in "iu" or len(ids)<1 or len(ids)>4 or
        ids.min()<0 or ids.max()>=len(S) or tau.shape!=ids.shape or
        len(S)!=len(r) or V.shape!=(len(S),len(S)) or int(bins)!=bins or bins<1 or
        not np.allclose(D@A,net.P,rtol=0,atol=1.e-13)):
        raise ValueError("Check the nominal factorization, modes, clock and half-widths")
    V=V.copy()
    if V[:,0]@S<0:
        V[:,0]*=-1
    if np.any(V[:,0]<=0):
        raise ValueError("Need a connected passive network with positive first mode")
    b0,blo,bhi=_load_ratios(V,S,z)
    mid=(blo+bhi)/2
    radius=(bhi-blo)/2
    W=V.T@D
    W0=W@A
    alpha=np.exp(-1/tau)
    gap=r-r[0]
    qlo=qhi=np.zeros((len(ids),len(r)))
    older=np.full(len(ids),np.inf)
    young=np.zeros(len(ids))
    attenuation=np.exp(-h*r)
    for n in range(int(bins)):
        # Divide all terms by the same positive exp(-rate*r[0]*n)
        # to avoid paying twice for slow-mode uncertainty.
        qlo=((1-alpha)[:,None]*np.exp(-h*gap*n)
              + (alpha*np.exp(l*r[0]))[:,None]*qlo)
        qhi=((1-alpha)[:,None]*np.exp(-l*gap*n)
              + (alpha*np.exp(h*r[0]))[:,None]*qhi)
        direct=_sensor_prefix(V[ids],blo,bhi,qlo,qhi)
        nominal=_sensor_prefix(V[ids],b0,b0,qlo,qhi)
        # Each candidate norm bound holds on an entire spectral prefix.
        u=np.exp(-l*(gap*n+r*t))
        contrast=np.cumsum(W*(mid*u)[:,None],axis=0)
        contrast_error=np.cumsum(np.abs(W)*(radius*u)[:,None],axis=0)
        source_error=np.cumsum(np.abs(W0)*(radius*u)[:,None],axis=0)
        worst=np.abs(contrast@A)+source_error+(np.abs(contrast)+contrast_error)@E
        M=np.maximum.accumulate(np.linalg.norm(worst,axis=1))
        is_old=n+1==bins
        direct_factor=_factor(direct,M,attenuation,is_old)
        # Cone positivity compares complete sensor responses, not each
        # individual modal coefficient. Take the better complete bound.
        nominal_factor=_factor(nominal,M,attenuation,is_old)*(1+z)/(1-z)
        bound=np.minimum(direct_factor,nominal_factor)
        if is_old:
            older=bound
        else:
            young=np.maximum(young,bound)
    # The long-cooled pulse realizes the worst allowed mechanical response
    # on mode one. Taking the slower thermal clock gives a necessary floor.
    floor=np.zeros(len(ids))
    ok=alpha<np.exp(-l*r[0])
    mech1=np.linalg.norm(np.abs(W0[0])+np.abs(W[0])@E)
    floor[ok]=(mech1*np.exp(-l*r[0]*t)
               *(1-alpha[ok]*np.exp(l*r[0]))/(V[ids[ok],0]*(1-alpha[ok])))
    return dict(upper_nm_per_K=np.maximum(young,older),young_nm_per_K=young,
                old_nm_per_K=older,slow_lower_nm_per_K=floor,
                slow_rate_per_s=l*r[0])
