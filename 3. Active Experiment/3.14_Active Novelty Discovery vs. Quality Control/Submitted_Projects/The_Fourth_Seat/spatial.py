"""Challenge 3.14. Fixed-cost verification after an incoming alert."""
import csv, hashlib, io, itertools, os, platform, sys, zipfile
from pathlib import Path

import numpy as np
import sklearn
from sklearn.ensemble import ExtraTreesClassifier, ExtraTreesRegressor
from threadpoolctl import threadpool_limits

SHA = 'ed6371e94f01071d23db17d30d9154261a9ab6e4ec648338647e26c848d6230e'
N = 64
SCENARIOS = ('mixed','held','tilt','brief','alias')
FIELDS = ('1d3um','1d7um','3um')


def load(path):
    if hashlib.sha256(path.read_bytes()).hexdigest()!=SHA:
        raise ValueError('unexpected data bundle')
    with zipfile.ZipFile(path) as z:
        for name,p in zip(FIELDS,[64,32,64]):
            with np.load(io.BytesIO(z.read('mexpsimu/data/PTO_BEPS_'+name+'.npz')),allow_pickle=False) as d:
                v=d['vstep'].reshape(-1,p)
                assert np.allclose(v,v[0])
                x=d['spectra'].astype(float)
                yield x.reshape(*x.shape[:2],*v.shape)


def episode(x,seed,mode):
    g=np.random.default_rng(seed)
    h,w,r,p=x.shape
    pool=np.mgrid[:h-4:6,:w-4:6].reshape(2,-1).T
    xy=pool[g.choice(len(pool),N,replace=False)]
    loc=xy[:,None,:]+np.array([[0,0],[0,1],[1,0],[0,4],[4,0]])
    for i,b in enumerate((h,w)):
        if g.integers(2):
            loc[:,:,i]=b-1-loc[:,:,i]
    mask=np.ones((h,w),bool)
    mask[tuple(loc.reshape(-1,2).T)]=False
    assert mask.size-mask.sum()==N*5
    ids=g.choice(mask.sum(),256,replace=False)
    refs=x[mask][ids[:128]]
    donors=x[mask][ids[128:]]
    ref=np.median(refs,axis=0)
    scale=np.sqrt(np.median(np.mean((refs-ref)**2,axis=(1,2))))
    bank=(refs-ref)/scale
    raw=(x[loc[:,:,0],loc[:,:,1]]-ref)/scale
    label=g.permutation(np.arange(N)%2).astype(bool)
    axis=g.integers(0,2,N)
    kinds=g.integers(0,3,N)
    # Same marginal waveform distribution for both classes.
    u=(np.arange(p)/p-g.uniform(.18,.82,(N,1)))/g.uniform(.04,.10,(N,1))
    wave=np.exp(-.5*u*u)
    if mode!='mixed':
        wave=(donors[:N]-donors[N:]).mean(1)
    wave/=np.sqrt(np.mean(wave**2,axis=1,keepdims=True))
    wave*=g.choice([-.5,.5,-1,1,-2,2],(N,1))
    a=g.uniform(0,np.pi,N)
    b=axis*np.pi/2+g.uniform(-1,1,N)*(.30 if mode=='tilt' else 0)
    dy,dx=(loc-loc[:,:1]).transpose(2,0,1)
    def envelope(angle,length,width):
        c,s=np.cos(angle[:,None]),np.sin(angle[:,None])
        return np.exp(-.5*(((dx*c+dy*s)/length[:,None])**2+((dy*c-dx*s)/width[:,None])**2))
    blob=g.uniform(.8,1.6,N)
    length=g.uniform(1.5,3,N)*(3 if mode=='tilt' else 1)
    pos=envelope(a,np.where(kinds==0,blob,length),np.where(kinds==0,blob,g.uniform(.32,.8,N)))
    neg=envelope(b,np.where(kinds==0,g.uniform(7,18,N),.23),np.where(kinds==0,g.uniform(.18,.55,N),.23))
    env=np.where(label[:,None],pos,neg)
    transient=(~label)&(kinds==2)
    if mode=='brief':
        transient|=label&(kinds==1)
    if mode=='alias':
        env=pos
        transient[:]=False
    amp=np.ones((N,r))
    amp[transient]=0
    amp[transient,g.integers(r,size=transient.sum())]=np.sqrt(r)
    obs=raw+env[:,:,None,None]*wave[:,None,None,:]*amp[:,None,:,None]
    return obs,bank,label


def feature(obs,bank):
    a=bank.mean(1)
    w,u=np.linalg.eigh(a.T@a/len(a))
    mat=(u/np.sqrt(np.maximum(w,0)+.01*w.mean()))@u.T
    def project(a):
        return (a*a[:,:1]).mean(-1)/np.maximum((a[:,:1]**2).mean(-1),1e-12)
    def calc(v):
        z=v.mean(2)@mat
        e=np.sqrt((z*z).mean(-1))
        return np.stack((e,project(z),project(np.diff(z,axis=-1))),axis=-1)
    t=obs[:,0]
    m=t.mean(1)
    power=(t*t).mean((1,2))
    early=np.column_stack((power,(m*m).mean(1)/power,np.std(t,axis=1).max(1),
        np.abs(m).max(1),np.diff(m,axis=1).std(1),calc(obs[:,:1])[:,0,0]))
    near=calc(obs[:,:3])[:,1:]
    axis=(near[:,1,1:].sum(1)>near[:,0,1:].sum(1)).astype(int)
    # Precompute both potential outcomes for evaluation only.
    first=np.column_stack((early,near.reshape(len(obs),-1)))
    def after(which):
        v=obs[np.arange(len(obs)),3+which]
        return np.column_stack((first,which,calc(np.stack([obs[:,0],v],1))[:,1]))
    return early,after(axis),after(np.zeros_like(axis))


def batch(x,seed,mode):
    obs,bank,y=episode(x,seed,mode)
    return (*feature(obs,bank),y)

def merge(samples):
    return tuple(np.concatenate(col) for col in zip(*samples))


def fit(fields,hold):
    def build(seed,n):
        return merge([batch(x,seed+100*j+i,'mixed' if i%2==0 else 'held')
            for j,x in enumerate(fields) if j!=hold for i in range(n)])
    a,b,c,y=build(314100,40)
    def train(v):
        return ExtraTreesClassifier(n_estimators=64,min_samples_leaf=12,random_state=314,n_jobs=1).fit(v,y)
    models=[train(v) for v in (a,b,c)]
    a,b,c,y=build(315100,24)
    p=models[0].predict_proba(a)[:,1]
    hit=(models[1].predict(b)==y).astype(float)
    gain=hit-((p>=.5)==y).astype(float)
    gate=ExtraTreesRegressor(n_estimators=64,min_samples_leaf=60,random_state=314,n_jobs=1)
    gate.fit(np.column_stack([a,p]),gain)
    return models,gate


def run_test(models,gate,field,mode,seed):
    draws=64
    a,b,c,y=merge([batch(field,seed+i,mode) for i in range(draws)])
    p=models[0].predict_proba(a)[:,1]
    scores={'random':np.random.default_rng(seed+975).random(len(y)),
            'deviation':a[:,0],'uncertainty':-abs(p-.5),
            'gain':gate.predict(np.column_stack([a,p]))}
    base=p>=.5
    # Offline potential outcomes never enter the choice of centers.
    post=models[1].predict(b)
    fixed=models[2].predict(c)
    for name in [*scores,'gain_fixed','positive']:
        s=scores.get(name,scores['gain']).reshape(draws,N)
        order=np.argsort(-s,axis=1,kind='stable')
        ranks=np.argsort(order,axis=1)
        for k in (0,8,16,32,64):
            chosen=(ranks<k)
            if name=='positive':
                chosen &= s>0
            take=chosen.ravel()
            out=np.where(take,fixed if name=='gain_fixed' else post,base)
            for invert in ([False,True] if mode=='alias' else [False]):
                truth=~y if invert else y
                ok=(out==truth)
                for i in range(draws):
                    sl=slice(i*N,(i+1)*N)
                    good=truth[sl]
                    pred=out[sl]
                    spent=int(take[sl].sum())
                    yield [mode,seed+i,int(invert),name,k,spent,192+3*spent,
                        ok[sl].mean(),pred[good].mean(),pred[~good].mean(),
                        int((ok[sl]&(base[sl]!=good)).sum()),int((~ok[sl]&(base[sl]==good)).sum())]


def main():
    print(platform.system(),sys.version.split()[0],np.__version__,sklearn.__version__,flush=True)
    fields=list(load(Path('mex.whl')))
    results=[]
    with open('trials.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('field mode seed invert policy k selected cost accuracy recall fpr fixed_errors new_errors'.split())
        for j,field in enumerate(fields):
            models,gate=fit(fields,j)
            for mode in SCENARIOS:
                r=list(run_test(models,gate,field,mode,316100+100*j))
                w.writerows([[FIELDS[j],*row] for row in r])
                for policy,k in itertools.product(['random','deviation','uncertainty','gain','gain_fixed','positive'],[0,8,16,32,64]):
                    data=np.array([v[5:] for v in r if v[3]==policy and v[4]==k])
                    if policy!='positive':
                        assert (data[:,1]==192+3*k).all()
                    assert np.allclose(data[:,2],(1+data[:,3]-data[:,4])/2)
                    if mode=='alias':
                        assert data[:,2].mean()==.5
                    results.append([j,mode,policy,k,*data.mean(0)])
            print(FIELDS[j],'ok',flush=True)
    with open('summary.csv','w',newline='') as f:
        w=csv.writer(f)
        w.writerow('field_idx mode policy k selected cost accuracy recall fpr fixed_errors new_errors'.split())
        w.writerows(results)
    for mode in SCENARIOS:
        for policy in ['random','deviation','uncertainty','gain','gain_fixed','positive']:
            data=np.array([row[4:] for row in results if row[1:4]==[mode,policy,16]])
            print(mode,policy,*data.mean(0).round(5))
    print('summary',hashlib.sha256(Path('summary.csv').read_bytes()).hexdigest())


if __name__=='__main__':
    with threadpool_limits(1):
        main()
