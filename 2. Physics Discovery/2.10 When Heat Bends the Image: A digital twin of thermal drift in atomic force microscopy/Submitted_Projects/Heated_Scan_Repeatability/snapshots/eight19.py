"""Eight declared hot and cooling snapshots. Read exactly the released sensor columns."""
import numpy as np
import lag19 as l

def epochs(knots):
    p=np.asarray(knots)
    # Six quantiles up to heater end. Use the last maximum index as the timing anchor.
    H=int(p[-1,0]);v=float(p[np.flatnonzero(p[:,1]==p[:,1].max())[-1],0])
    s=np.rint([v*.25,v*.5,v*.75,v,(H+v)*.5,H,H+15,H+64]).astype(int)
    if s[0]<1 or np.min(np.diff(s))<1:raise ValueError('Need eight distinct reporting epochs')
    return s
def acquire(knots,y,ix):
    times=epochs(knots)
    return y[np.ix_(times,ix)].copy()
def at(g,p,ids,y,err,n,l0,h0,low,high,lp):
    C0,A0=l._response(g,p,l0);C1,A1=l._response(g,p,h0)
    F=(h0-l0)**2*p.peak/8
    ce=g.cpad*F+3.e-9
    R0,R1=A0[ids[:n]],A1[ids[:n]]
    eps=err+g.ypad[ids[:n]%4]*F+3.e-9
    B,d,e,cost=l._affine(C0,C1,R0,R1,y[:n],eps)
    w,resid=l._propose(B,d,e,cost)
    labels=np.arange(5)
    if lp:
        extras,conflict=l._dual_proposals(B,d,e,cost,np.arange(n))
        if conflict:return l0,h0,True
        if extras:
            labels=np.r_[labels,[j for j,v in extras]]
            w=np.vstack([w]+[v for j,v in extras])
    u,v,t0,t1,a,b=l._screen(R0,R1,y[:n],eps,w)
    if u>v or not np.isfinite(w).all():return l0,h0,True
    l._modes(C0,C1,ce,u,v,t0,t1,a,b,labels,low,high)
    q=h0-l0
    i=max(l0,l0+q*u-1.e-10);j=min(h0,l0+q*v+1.e-10)
    return i,j,bool(i>j or np.any(low>high)or not np.isfinite(low+high).all())
def predict(g,knots,indices,reports,baseline,error_K=.001,last=1800):
    """Output column of nm bounds up through last whole-second wait inclusive."""
    p=l._profile(knots);ix=np.array(indices,dtype=int);e=float(error_K)+1.e-10
    if (not 0<=last<=1800 or last!=int(last)or not np.isfinite(e)or e<1e-10 or
        len(ix)not in (1,2,4) or np.any(ix<0)or np.any(ix>3)or len(set(ix))!=len(ix)):
        raise ValueError('Check reporting interval, thermometer indices or error')
    cols=len(ix);t=epochs(knots)
    t=t[t<=p.H+last];N=last+1
    data=np.asarray(reports,float);cold=np.asarray(baseline,float)
    if data.shape!=(len(t),cols)or cold.shape!=(cols,)or not np.isfinite(cold).all():raise ValueError('Need all snapshots due to date and cold reference')
    T=data-cold;bad=(~np.isfinite(T)).any(1)|(T< -e).any(1)|(T>l._HI*p.peak+e).any(1)
    invalid=np.zeros(N,bool);invalid[np.maximum(0,t[bad]-p.H)]=True
    invalid=np.maximum.accumulate(invalid)
    idx=(4*t[:,None]+ix[None,:]).ravel()
    low=np.full(4,-np.inf);high=-low
    lo,hi=l._LO,l._HI
    output=np.full(N,np.inf)
    for begin,end,count in ((0,min(N,64),3),(64,N,2)):
        if begin>=end or invalid[begin]:break
        n=int(np.sum(t<=p.H+begin))*cols
        for k in range(count):
            lo,hi,conflict=at(g,p,idx,T.ravel(),e,n,lo,hi,low,high,begin==64 and k==count-1)
            if conflict:
                invalid[begin:]=True;break
        if invalid[begin]:break
        output[begin:end]=l._curve(g,begin,end,lo,low,high,p.peak)
    # Only the readings in this packet can trigger the old corner-gain fallback.
    for j,clock in enumerate(t):
        if clock>=p.H and not bad[j]:
            k=clock-p.H
            output[k]=min(output[k],float(np.min((T[j]+e)*g.probe[ix])))
    carry=g.carry[:N]
    out=carry*np.minimum.accumulate(output/carry)
    out[invalid]=np.inf
    return out,invalid
