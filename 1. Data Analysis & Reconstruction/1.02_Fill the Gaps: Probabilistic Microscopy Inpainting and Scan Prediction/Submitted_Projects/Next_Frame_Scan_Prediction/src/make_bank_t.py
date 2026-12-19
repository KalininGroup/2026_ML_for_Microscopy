"""Phase 5 training bank: current frame + degraded previous frame (train scenes only). usage: make_bank_t.py N seed"""
from make_bank import *
from next_frame import grid, pick, smooth
def rowmask(sh,rng):
    H=sh[0]; n=max(6,int(round(H*rng.uniform(.06,.6)))); t=rng.random()
    if t<.35: k=np.zeros(H,bool); k[rng.choice(H,n,replace=False)]=True
    elif t<.65: k=grid(H,n,rng.random())
    else: d=np.exp(smooth(rng.standard_normal(H),rng.uniform(4,20))*rng.uniform(3,12)); d=np.clip(d/d.mean(),0,8)+.25; k=pick(d,n)     # uneven spacing, as adaptive scans
    return np.repeat(~k[:,None],sh[1],1)
def job(a):
    kc,kp,seed=a; rng=np.random.default_rng(seed); g=images()[kc].astype(float); q=images()[kp].astype(float); m=rowmask(g.shape,rng)
    x=np.where(m,0,g); mu=x[~m].mean(); sd=x[~m].std()+1e-6; b,l=prefill(x,m)
    if rng.random()<.8: pm=rowmask(q.shape,rng); q=np.where(pm,prefill(np.where(pm,0,q),pm)[0],q)
    A=np.c_[q[~m],np.ones((~m).sum())]; c,*_=np.linalg.lstsq(A,x[~m],rcond=None); q=q*c[0]+c[1]
    i=int(rng.integers(0,g.shape[0]-W[0]+1)); j=int(rng.integers(0,g.shape[1]-W[1]+1)); s=np.s_[i:i+W[0],j:j+W[1]]; f=lambda a:np.clip((a[s]-mu)/sd,-60,60).astype(np.float16)
    return f(g),f(np.where(m,b,g)),f(np.where(m,l,g)),m[s],f(q)
if __name__=="__main__":
    N,seed=int(sys.argv[1]),int(sys.argv[2]); rng=np.random.default_rng(seed); f=frames(); f=f[f.use&(f.split=="train")]; by={}
    for s,g in f.groupby("seq"): k=g.key.tolist(); by[s]=[(k[i],k[i-d]) for i in range(1,len(k)) for d in (1,2) if i>=d]
    seqs=sorted(by); pw=np.array([PW[s] for s in seqs]); pw/=pw.sum(); J=[(*by[s][rng.integers(len(by[s]))],int(rng.integers(2**62))) for s in rng.choice(seqs,N,p=pw)]
    o=[np.lib.format.open_memmap(ROOT/f"data/bank_temporal_{n}.npy","w+",t,(N,)+W) for n,t in (("g",np.float16),("b",np.float16),("l",np.float16),("m",bool),("p",np.float16))]
    with Pool(5) as po:
        for i,r in enumerate(po.imap_unordered(job,J,chunksize=8)):
            for a,v in zip(o,r): a[i]=v
    print("done",N)
