"""New forecasts. Read target labels on the six development columns only."""
import copy,sys,hashlib
from surrogate import *
from calibration.apply import variants
from common import save
def valq(doc):
    return S.vector({e:{k:p[0] for k,p in row.items()} for e,row in doc['estimates'].items()})
def alter(doc,q):
    result=copy.deepcopy(doc);values=P.MU+P.SD*q
    for i,e in enumerate(P.NAMES):
        for j,k in enumerate(P.KEYS):
            result['estimates'][e][k][0]=float(values[i*4+j])
    result['estimates']['c2_aperture']['z_mm'][0]=float(values[-1])
    return result
def correct(base,rows,train):
    X,Y,T=train
    fixed=variants(base,read(L/'calibration/factors.json'))['scale']
    try:
        q=valq(base);x=package(rows,q)
        assert len(x['r'])==38
        raw=calibrate(X,Y,x)['count']
        mu,cov=model(T,x,'kernel',.1)
        k=step(x,mu,cov,.1)
        mask=x['raw'][:,4]>0
        g=x['grad']*1000;w=g*mask/x['sd']**2
        c3=np.clip(w@x['error']/(w@g),-.0015,.0015)
        offsets={'current':float(raw),'kernel':float(k),'blend':float((raw+k)/2),'c3':float(c3)}
        assert all(np.isfinite(t) for t in offsets.values())
        forecasts={key:alter(base,q+s*x['v']) for key,s in offsets.items()}
        meta={'offset':offsets,'cosine':x['cosine'],'singular':x['singular'],'z0':224.2304352558187}
    except (AssertionError,ValueError,np.linalg.LinAlgError,FloatingPointError) as exc:
        forecasts={key:base for key in ['current','kernel','blend','c3']};meta={'exception':repr(exc)}
    return {'original':base,'fixed':fixed,**forecasts},meta
