"""UW 1.5. Fixed surface registration, grouped ridge and nested training residuals."""
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates, laplace

METHOD = 'scaleamp'
ALPHAS = np.logspace(-2,4,25)

def static(maps):
    t = maps['pub_topo']
    yy,xx = np.mgrid[:64,:128]
    A = np.c_[xx.ravel(), yy.ravel(), np.ones(8192)]
    height = t-(A@np.linalg.lstsq(A,t.ravel(),rcond=None)[0]).reshape(64,128)
    g = gaussian_filter(height,2)
    gy,gx = np.gradient(g)
    return height,[g,-laplace(g),np.hypot(gy,gx)]

def sample(maps, yx, d):
    coords=(yx+np.array(d)).T
    return np.stack([map_coordinates(m,coords,order=1,mode='nearest') for m in maps],1)

def ridge(X,y,a):
    mu,sd=X.mean(0),X.std(0)+1e-12
    Z=(X-mu)/sd
    w=np.linalg.solve(Z.T@Z+a*np.eye(Z.shape[1]),Z.T@(y-y.mean()))
    return lambda x: y.mean()+((x-mu)/sd)@w

def penalty(X,y,g):
    best=None
    for a in ALPHAS:
        e=0.
        for q in np.unique(g):
            tr=g!=q
            e+=((ridge(X[tr],y[tr],a)(X[~tr])-y[~tr])**2).sum()
        if best is None or e<best[0]:
            best=(e,a)
    return best[1]


def features(maps):
    height,st=static(maps)
    slope=np.hypot(*np.gradient(gaussian_filter(height,1.5)))
    fine=[height,-laplace(height),slope]
    if True:
        fine.append(maps['h_amplitude'])
    if METHOD in ('alternative','morphology'):
        q=np.stack([gaussian_filter(m,1.5) for m in fine],-1)
        z=(q-q.mean((0,1)))/q.std((0,1))
        prototypes=z[8::16,8::16].reshape(-1,len(fine))
        fine=[np.exp(-np.sum((z-p)**2,axis=-1)/(2*len(p))) for p in prototypes]
    if METHOD in ('timing','shuffled'):
        from scipy.stats import rankdata
        timing=(rankdata(maps['h_dip'])+rankdata(maps['pub_dip'])).reshape(64,128)/16384
        if METHOD=='shuffled':
            blocks=timing.reshape(8,8,16,8).transpose(0,2,1,3).reshape(128,8,8)
            perm=np.random.default_rng(1505).permutation(128)
            timing=blocks[perm].reshape(8,16,8,8).transpose(0,2,1,3).reshape(64,128)
        fine.append(timing)
    for s in (4,10):
        g=gaussian_filter(height,s)
        fine.extend([g,-laplace(g),np.hypot(*np.gradient(g))])
        fine.append(gaussian_filter(maps["h_amplitude"],s))
    return st,[gaussian_filter(m,2) for m in fine],fine

# Appended to the selected frozen feature and ridge definitions by build.py.
def indexes(pos):
    return np.floor((pos+.5)*[22/64,40/128]).astype(int).T
def prepare(maps,pos):
    st,optical,fine=features(maps)
    shifts=[(dy,dx) for dy in range(-14,7) for dx in range(-14,15)]
    bank=np.array([sample(st,pos,d) for d in shifts]).transpose(1,0,2).copy()
    return bank,shifts,optical,fine
def register(inputs,pos,y):
    bank,shifts,_,_=inputs
    r,c=indexes(pos)
    X=bank[40*r+c].transpose(1,0,2)
    Z=(X-X.mean(1,keepdims=True))/(X.std(1,keepdims=True)+1e-12)
    G=Z.transpose(0,2,1)@Z
    v=Z.transpose(0,2,1)@(y-y.mean())
    w=np.linalg.solve(G+np.eye(3),v[:,:,None])[:,:,0]
    loss=np.sum(w*((G@w[:,:,None])[:,:,0]-2*v),axis=1)
    return shifts[np.argmin(loss)]
def fit(inputs,pos,y):
    d=register(inputs,pos,y)
    X=sample(inputs[2],pos,d)
    a=penalty(X,y,np.floor(pos[:,1]/16))
    return ridge(X,y,a),d,a
def inner(pos):
    r,c=indexes(pos)
    for a,b in ((0,6),(6,16),(16,22)):
        for i in range(0,40,10):
            te=(r>=a)&(r<b)&(c>=i)&(c<i+10)
            tr=(r<a-3)|(r>=b+3)|(c<i-3)|(c>=i+13)
            if te.any():
                assert tr.sum()>30
                yield tr,te
def predict(inputs,pos,y,test):
    f,d,a=fit(inputs,pos,y)
    p=f(sample(inputs[2],test,d))
    errors=[]; counts=[]
    for tr,te in inner(pos):
        g,s,_=fit(inputs,pos[tr],y[tr])
        errors.extend(abs(g(sample(inputs[2],pos[te],s))-y[te]))
        counts.append([int(tr.sum()),int(te.sum()),*s])
    assert len(errors)==len(y)
    w=float(np.sort(errors)[min(len(y)-1,int(np.ceil(.90*(len(y)+1)))-1)])
    return p,w,dict(shift=d,alpha=float(a),cal=counts,train=len(y))
