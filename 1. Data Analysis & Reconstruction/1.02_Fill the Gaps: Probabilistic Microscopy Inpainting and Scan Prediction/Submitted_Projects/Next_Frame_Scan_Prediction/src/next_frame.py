"""Phase 5: choose which rows to measure in frame t+1 from what was actually measured/reconstructed up to frame t.
Closed loop: no strategy except 'oracle' ever sees the true previous or next frame.
 uniform  : regular grid (phase alternates every frame)     random : random rows
 adaptive : 'virtual scan' of the previous RECONSTRUCTION with regular grids -> predicted variance per row
            (+ virtual error, + frame-to-frame change), turned into a line density, rows placed at its quantiles
 '+prev'  : same lines, but the reconstruction network also receives the previous reconstruction (temporal model)
 '+copy'  : naive reference, skipped lines are copied from the previous reconstruction
 checked  : guided rows, or regular rows when the model predicts a lower error with them (virtual scan of the last reconstruction)
 oracle   : same density rule, computed on the true next frame (reference only: not usable in practice, and not a strict upper bound)
usage: next_frame.py tag models seqs budgets strategies [w_var,w_motion,power]   (env TEMPORAL=model name)"""
from model import *; import time, os
def pick(dens, n):
    H=len(dens); c=np.cumsum(dens)/dens.sum(); r=np.searchsorted(c,(np.arange(n)+.5)/n); used=np.zeros(H,bool)
    for q in r:
        q=min(int(q),H-1)
        if used[q]:
            free=np.flatnonzero(~used); q=free[np.argmin(np.abs(free-q))]
        used[q]=True
    return used
def grid(H,n,phase): 
    u=np.zeros(H,bool); u[np.clip(((np.arange(n)+phase)*H/n).astype(int),0,H-1)]=True; return u
def anchor(k):
    """Every strategy must measure the first and last row (row 0 carries an instrumental offset in several recordings, so
    measuring it or not is worth several dB for reasons unrelated to the strategy). Budget unchanged: the nearest inner row is given up."""
    k=k.copy(); H=len(k)
    for b,o in ((0,1),(H-1,-1)):
        if not k[b]:
            q=np.flatnonzero(k); q=q[(q!=0)&(q!=H-1)]; k[q[0] if o==1 else q[-1]]=False; k[b]=True
    return k
def smooth(v,s=2.):
    from scipy.ndimage import gaussian_filter1d; return gaussian_filter1d(v,s,mode="nearest")
def density(models,img,prev2,n,w):
    """Expected squared error per row if it were skipped, at a uniform line spacing."""
    wv,wm,p=w; H=len(img); acc=np.zeros(H); cnt=np.zeros(H)
    for ph in (.25,.75):
        k=grid(H,n,ph); m=np.repeat(~k[:,None],img.shape[1],1); r,a,e=predict(models,np.where(m,0,img),m,0)
        v=(wv*(a**2+e**2)+(1-wv)*(r-img)**2).mean(1); acc+=np.where(k,0,v); cnt+=~k
    s=acc/np.maximum(cnt,1); s=np.where(cnt>0,s,np.interp(np.arange(H),np.flatnonzero(cnt>0),s[cnt>0]))
    if prev2 is not None and wm>0: s=s+wm*((img-prev2)**2).mean(1)
    d=smooth(s)**p; return d/d.mean()+.25                       # floor: every region keeps some lines
def align(a,ref,k):
    """Least-squares offset/gain of a previous frame onto the rows measured now (frames are exported with their own scale)."""
    A=np.c_[a[k].ravel(),np.ones(a[k].size)]; c,*_=np.linalg.lstsq(A,ref[k].ravel(),rcond=None); return a*c[0]+c[1]
def reconstruct(models,tm,how,x,m,k,hist):
    if not how or not hist: return predict(models,x,m,0)
    p=align(hist[-1],x,k)
    if how=="copy": z=np.zeros_like(x); return np.where(m,p,x),z,z
    pre=prepare(x,m); b,l,mu,sd=pre; return predict(tm,x,m,0,pre=pre,extra=[(p-mu)/sd-b,np.ones_like(b)])
def run(a):
    names,seq,B,full,w,seed=a; strat,_,how=full.partition('+'); tm=[load(os.environ['TEMPORAL'])] if how=='prev' else None; models=[load(n) for n in names]; f=frames(); f=f[(f.seq==seq)&f.use]
    X=[images()[k].astype(float) for k in f.key]; H=X[0].shape[0]; n=int(round(B*H)); rng=np.random.default_rng(seed); R=[]; hist=[]; rows=[]
    for t,(g,key) in enumerate(zip(X,f.key)):
        if strat=="random": k=np.zeros(H,bool); k[rng.choice(H,n,replace=False)]=True
        elif strat=="uniform" or (t==0 and strat!="oracle"): k=grid(H,n,(.25,.75)[t%2])
        elif strat=="oracle": k=pick(density(models,g,None,n,w),n)
        elif strat=="checked":                                           # 18 Dec: keep guided rows only if the model predicts a lower error with them
            kg=anchor(pick(density(models,hist[-1],align(hist[-2],hist[-1],slice(None)) if len(hist)>1 else None,n,w),n)); ku=anchor(grid(H,n,(.25,.75)[t%2]))
            pv=lambda q:(lambda r,a,e:float((a**2+e**2).mean()))(*predict(models,np.where(np.repeat(~q[:,None],g.shape[1],1),0,hist[-1]),np.repeat(~q[:,None],g.shape[1],1),0))
            k=kg if pv(kg)<=pv(ku) else ku
        else: k=pick(density(models,hist[-1],align(hist[-2],hist[-1],slice(None)) if len(hist)>1 else None,n,w),n)
        k=anchor(k); m=np.repeat(~k[:,None],g.shape[1],1); r,al,ep=reconstruct(models,tm,how,np.where(m,0,g),m,k,hist); hist=(hist+[r])[-2:]
        R.append(dict(seq=seq,budget=B,strategy=full,t=t,key=key,w=str(w),seed=seed,**compute_metrics(g,r,m,np.sqrt(al**2+ep**2)),**{'interior_'+q:v for q,v in compute_metrics(g[4:-4],r[4:-4],None).items() if q in('PSNR','SSIM','MSE')})); rows.append(k)
    return R,(seq,B,full,seed,np.array(rows))
if __name__=="__main__":
    from multiprocessing import Pool
    tag,names,seqs,Bs,st=sys.argv[1],sys.argv[2].split(","),sys.argv[3].split(","),[float(b) for b in sys.argv[4].split(",")],sys.argv[5].split(",")
    Ws=[tuple(float(v) for v in w.split(",")) for w in (sys.argv[6].split(";") if len(sys.argv)>6 else ["1,0,0.5"])]
    J=[(names,s,B,q,w,sd) for s in seqs for B in Bs for q in st for w in (Ws if q.split("+")[0] in("adaptive","oracle") else Ws[:1]) for sd in ((0,1,2) if q.startswith("random") else (0,))]
    t0=time.time()
    with Pool(int(os.environ.get("NP","4"))) as po: O=po.map(run,J,chunksize=1)
    d=pd.DataFrame([x for r,_ in O for x in r]); d.to_csv(ROOT/f"results/next_frame_{tag}.csv",index=False)
    np.savez_compressed(ROOT/f"results/next_frame_{tag}_rows.npz",**{f"{s}_{B}_{q}_{i}_{sd}":v for i,(_,(s,B,q,sd,v)) in enumerate(O)})
    d=d[d.t>0]; print(f"{time.time()-t0:.0f}s; metrics on the WHOLE frame are the fair ones here (masks differ between strategies)")
    print(d.groupby(["seq","budget","strategy","w"])[["full_PSNR","full_SSIM","interior_PSNR","interior_SSIM","full_MSE","coverage_90"]].mean().round(4).to_string())
