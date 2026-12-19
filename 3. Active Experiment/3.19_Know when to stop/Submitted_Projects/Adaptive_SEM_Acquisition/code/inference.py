import numpy as np
from sem_io import layout,label,cost
from estimates import image,train_arrays,fit_model,target
from models import base,combine,desc,fixed,mask
from selection import Rule,decide
RULE=Rule.parse('adaptive|10|5|1|all')
def prepare(paths,tr):
    X={k:base(image(paths,k,'bse_low')) for k in tr}
    P={k:combine([X[k],base(image(paths,k,'se_low'))]) for k in tr}
    Y={k:target(paths,k) for k in tr}
    return tr,X,P,Y
def fit(train,seed):
    x,p,y=train_arrays(*train,seed)
    return fit_model(x,y,1.),fit_model(p,y,1.)
def decide_ab(B,x):
    a=fixed([x]);b=B.predict_proba(x)[:,1]
    u,v=desc(a),desc(b)
    d=100*abs(u['fraction']-v['fraction']);s=u['sensitivity']
    route,ok=decide(u['fraction'],v['fraction'],s,RULE)
    assert ok
    return route,d,s,a,b
def decision(B,bse):
    x=base(bse)
    return x,decide_ab(B,x)
def extra(C,x,se):
    return C.predict_proba(combine([x,base(se)]))[:,1]
