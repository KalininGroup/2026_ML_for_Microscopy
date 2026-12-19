"""Predict one unobserved length parameter from camera radii conditional on the precise current fit."""
from diagnose import *
from scipy.linalg import solve
from functools import lru_cache
def jac(p,q):
    eps=.0001
    return np.array([(np.stack(p.predict(q+d))-np.stack(p.predict(q-d)))/(2*eps) for d in np.eye(13)*eps]).transpose(1,2,0)
def pixelslope(r):
    return (S.radii(abs(r)+1e-6)-S.radii(abs(r)-1e-6))/2e-6*np.sign(r)
def package(frames,q,cal=False):
    p=design(frames)
    Ji,Jr=jac(p,q)
    _,sig,axes=np.linalg.svd(Ji,full_matrices=False)
    g=(affine(q,.00001)-affine(q,-.00001))/.00002
    v=axes[-1]
    v*=g@g/(v@g)
    assert (v@g)**2/(v@v)/(g@g)>.98
    I,R=p.predict(q)
    tr=P.forward(q,p.rows,p.h)
    h=tr[:,0]
    x=tr[:,3]*p.coeff
    grad=Jr@v
    shot=np.maximum(.00001,np.hypot(abs(x),.04)/np.sqrt(12.*p.count))
    raw=np.stack([x,np.log(p.count/8e5),p.rows[:,0],p.rows[:,2],p.rows[:,4],1/h*100,tr[:,1],tr[:,5]*1.e4],axis=1)
    U=pixelslope(x)
    # Linear optical learners model corrections to the signed, pre-pixel radius.
    return dict(q=q,v=v,grad=grad,error=(p.obs-R)*1000,shot=1000*shot,
                r=x,raw=raw,unit=U,sd=p.sr*1000,obs=p.obs,
                cosine=abs(v@g)/(np.linalg.norm(v)*np.linalg.norm(g)),
                current=I,singular=sig[-1],qprior=q@v/(v@v))
def embedding(t,mode):
    x,y,a,b,c,H,S,r=t['raw'].T
    u=t['unit']
    s=np.abs(x)
    cur=np.exp(y)
    on=(c==0).astype(float)
    if mode=='simple':return np.column_stack([u*x,u*x*on])
    if mode=='blur':return np.column_stack([u*x,u*x*on,u*x*cur,u*np.sign(x)*cur,u*np.sign(x)*on])
    if mode=='physical':return u[:,None]*np.column_stack([x,x*on,x*cur,H,cur*H,cur*r,H*on,H*cur*on,x*y])
    if mode=='plain':return np.column_stack([np.ones(len(x)),s,on,cur,s*cur,s*on])
    if mode=='kernel':return np.column_stack([x/.25,y/.6,a/.3,b/.75,c/.12,H,r/1.5])
    raise ValueError(mode)
def model(cases,t,mode,extra=.03):
    A=np.vstack([embedding(v,mode) for v in cases])
    B=embedding(t,mode)
    W=np.concatenate([v['shot'] for v in cases])
    Y=np.concatenate([v['error'] for v in cases])
    if mode=='kernel':
        from scipy.spatial.distance import cdist
        kernel=lambda x,y:np.exp(-.5*cdist(x,y,'sqeuclidean'))
        K=kernel(A,A);G=kernel(B,A);L=kernel(B,B)
        U=np.concatenate([v['unit'] for v in cases]);V=t['unit']
        K*=U[:,None]*U;G*=V[:,None]*U;L*=V[:,None]*V
    else:
        K=A@A.T;G=B@A.T;L=B@B.T
    K+=np.diag(W**2+extra**2)
    x=solve(K,G.T,assume_a='pos').T
    return x@Y,L-x@G.T

def step(t,mu,cov,extra,cap=.0015):
    g=t['grad']*1000
    C=cov+np.diag(t['shot']**2+extra**2)
    k=solve(C,g,assume_a='pos')
    delta=k@(t['error']-mu)/(k@g)
    return np.clip(delta,-cap,cap)
def predict(cases,t):
    out={'zero':0.}
    for extra in [.03,.1]:
        out[f'raw_{extra}']=step(t,0,0,extra)
        for name in ['simple','plain','blur','physical','kernel']:
            mu,cov=model(cases,t,name,extra)
            out[f'{name}_{extra}']=step(t,mu,cov,extra)
    g=t['grad']*1000;err=t['error']
    for tag,mask in [('C3',t['raw'][:,4]>0),('source',t['raw'][:,4]==0),('low',t['raw'][:,1]<.6)]:
        k=g*mask/t['sd']**2;out[tag]=np.clip(k@err/(k@g),-.0015,.0015)
    return out
