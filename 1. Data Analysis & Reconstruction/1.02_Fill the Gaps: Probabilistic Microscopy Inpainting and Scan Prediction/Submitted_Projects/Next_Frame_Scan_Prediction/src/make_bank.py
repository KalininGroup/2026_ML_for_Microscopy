"""Phase 2: training bank. Official-tool masks are drawn on the FULL training frame, holes pre-filled by
biharmonic + line interpolation, then a 200x256 window is stored. Train scenes only. usage: make_bank.py {sicm|stem} N seed [bank name]"""
from core import *
from multiprocessing import Pool
import os; W=(200,256); CONT=bool(os.environ.get('CONTAMINATE')); LAT=bool(os.environ.get('LATTICE'))      # LATTICE=1: also store the lattice part; CONTAMINATE=1: simulated clusters in 60 % of STEM samples
PW={"S1_0604":.2,"S3_0609":.4,"S6_dense":.25,"S7_NN":.15,"STEM_L":1.}
def rand_specs(rng):
    if rng.random()<.5: return scar.random_specs(rng,k=(1,3))
    p=rng.choice(["random_rows","random_rows","regular_rows","pixel_runs","random_cols","cut"]); f=float(rng.uniform(.1,.92))
    if p=="cut": f=float(rng.uniform(.05,.4))
    if p=="random_cols": f=min(f,.6)
    s=pattern_specs(p,f)
    if p=="regular_rows": s[0][1]["offset"]=int(rng.integers(0,2))
    return s
def clipfill(r,x,m):
    v=x[~m]; lo,hi=v.min(),v.max(); d=.5*(hi-lo); return np.clip(r,lo-d,hi+d)
def prefill(x,m):
    return clipfill(biharmonic(x,m),x,m), clipfill(interp_lines(x,m),x,m)
def job(a):
    key,seed=a; rng=np.random.default_rng(seed); g=images()[key].astype(float)
    if key.startswith('STEM') and CONT and rng.random()<.6: g=contaminate(g,rng)
    while True:
        m=scar.make_mask(g.shape,rand_specs(rng),seed=int(rng.integers(2**32)))
        if .03<m.mean()<.95: break
    x=np.where(m,0,g); mu=x[~m].mean(); sd=x[~m].std()+1e-6*max(1,abs(mu))
    b,l=prefill(x,m); i=int(rng.integers(0,g.shape[0]-W[0]+1)); j=int(rng.integers(0,g.shape[1]-W[1]+1)); s=np.s_[i:i+W[0],j:j+W[1]]
    f=lambda a:np.clip((a[s]-mu)/sd,-60,60).astype(np.float16)
    return f(g),f(np.where(m,b,g)),f(np.where(m,l,g)),m[s],*([np.clip(lattice_part(x,m,b)[s]/sd,-60,60).astype(np.float16)] if LAT else [])
if __name__=="__main__":
    mod,N,seed=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); out=sys.argv[4] if len(sys.argv)>4 else mod; rng=np.random.default_rng(seed)
    f=frames(); f=f[f.use&(f.split==("train" if mod=="sicm" else "stem_train"))]
    seqs=sorted(f.seq.unique()); pw=np.array([PW[s] for s in seqs]); pw/=pw.sum()
    by={s:f[f.seq==s].key.tolist() for s in seqs}
    J=[(str(rng.choice(by[s])),int(rng.integers(2**62))) for s in rng.choice(seqs,N,p=pw)]
    o=[np.lib.format.open_memmap(ROOT/f"data/bank_{out}_{n}.npy","w+",t,(N,)+W) for n,t in (("g",np.float16),("b",np.float16),("l",np.float16),("m",bool),("p",np.float16))[:5 if LAT else 4]]
    with Pool(8) as po:
        for i,r in enumerate(po.imap_unordered(job,J,chunksize=8)):
            for a,v in zip(o,r): a[i]=v
            if i%1000==0: print(i,flush=True)
    print("done",mod,N,"mean missing",np.mean(o[3][:500]).round(3))
