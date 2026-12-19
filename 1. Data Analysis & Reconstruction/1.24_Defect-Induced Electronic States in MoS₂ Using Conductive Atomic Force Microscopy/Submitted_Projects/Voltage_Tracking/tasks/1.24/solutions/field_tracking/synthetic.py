"""Known motion with line noise, polarity change, missing spots and decoys."""
import sys
import numpy as np
from scipy.ndimage import gaussian_filter as gf
from models import predict,P,N,R,norm
from measure import write_csv

def simulate(seed):
    rng=np.random.default_rng(seed)
    y,x=np.indices((256,256))
    t=(np.arange(N)-R)/10.
    common=np.stack([6*np.sin(t),-2*t+3*np.sin(.6*t)],1)
    common+=rng.normal(0,.35,(N,2))
    common[R]=0
    q=np.stack([1.3*np.sin(1.7*t),1.6*np.sin(t)],1)
    xy=P+common[:,None]+np.stack([q,-q],1)
    visible=np.ones((N,2),bool)
    visible[38:44]=False
    visible[55:64,1]=False
    variant=np.full(N,'clean',dtype='U14')
    variant[22:32]='decoy'
    variant[38:44]='missing'
    variant[55:64]='single'
    variant[66:76]='weak'
    imgs=[]
    for i in range(N):
        z=.075*rng.normal(size=y.shape)+.09*rng.normal(size=(1,256))
        z+=gf(rng.normal(size=y.shape),2)*.14
        z+=.2*np.sin(x/18+i*.06)
        def blob(p,w):
            return np.exp(-.5*((y-p[0])**2+(x-p[1])**2)/w**2)
        for k,pos in enumerate(xy[i]):
            amp=(-1 if i<41 else 1)*(.78-.23*k)
            if variant[i]=='weak': amp*=.12
            if visible[i,k]: z+=amp*blob(pos,rng.uniform(4.5,7.5))
            if k==1 and variant[i] in ('decoy','single'):
                z+=amp*1.25*blob(pos+[13,-8],5.5)
        imgs.append(z.astype('float32'))
    return np.array(imgs),xy,visible,variant

def run(seeds,out):
    rows=[]
    for seed in seeds:
        imgs,xy,present,category=simulate(seed)
        pred,obs,both,_=predict(imgs)
        flag=both[:,None]&(norm(pred['forward']-pred['reverse'])<=2)
        for name,pos in pred.items():
            error=norm(pos-xy)
            for i,k in np.ndindex(N,2):
                rows.append(dict(seed=seed,method=name,scan=i+24,track=k,regime=category[i],
                        visible=int(present[i,k]),error_px=float(error[i,k]),accepted=int(flag[i,k]) if name=='fusion' else ''))
        print('completed',seed,flush=True)
    write_csv(out,rows)
if __name__=='__main__': run(list(map(int,sys.argv[2:])),sys.argv[1])

