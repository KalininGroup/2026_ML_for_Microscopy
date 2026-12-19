"""Pre-fitted parameter corrections from count and residual diagnostics, using only camera-derived quantities."""
from estimate import *
def features(t):
    # Positions in the design array are deterministic, indexed by C1 and C2 drive settings.
    a,b,c=t['raw'][:,2:5].T
    weak=np.isclose(a,.7)&np.isclose(c,0.)
    assert weak.sum()==4
    on=(c>0)
    # Use relative intensity to the average observation plus measured physical contrast.
    first=t['current'][weak][0]
    current=t['current'][weak].mean()
    weak_radius=(t['r'][weak][0])
    e=t['error'][weak];w=t['shot'][weak]
    x=t['raw'][weak,5]
    # Compare measured high-current radial excess to paired C3 log scale drift.
    coef=t['grad'][on]/t['sd'][on]
    dc=-(coef@(t['error'][on]/t['sd'][on]))/(coef@coef)
    return {'count':np.exp(first),'mean_count':np.exp(current),'radius':weak_radius,
            'heavy':np.mean(e),'first2':np.mean(e[:2]),'first3':np.mean(e[:3]),
            'contrast':np.mean(e[:2])+dc*.3,'c3':dc}
def calibrate(X,y,v):
    fx=features(v);out={}
    for k in fx:
        x=np.array([features(a)[k] for a in X])
        slope=((x-x.mean())@(y-y.mean()))/np.square(x-x.mean()).sum()
        out[k]=np.clip(y.mean()+slope*(fx[k]-x.mean()),-.0015,.0015)
    return out
def offset(t,target):
    g=t['v']
    return (target-t['q'])@g/(g@g)
