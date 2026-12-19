"""One-time final check for 1.14.
  python check.py --dry modA.py [modB.py ...]      rehearsal inside DEV: train rows 0-39, test rows 45-69
  python check.py --locked modA.py [modB.py ...]   THE final run: train rows 0-69 (Forward), test rows 75-99, Forward and Backward
A module provides  positions(m, train) -> m sample indices   and   fit_predict(train, kept_values, idx) -> (n_test, 150).
`train` is the Forward training map in scan order, 100 curves per row (row of curve i = i // 100). fit_predict gets kept values only.
Give all finalists in one call: --locked refuses to run twice (marker file LOCKED_RUN.json next to this script).
Not a sandbox: a module could import the data itself, so read its source first; mentions of "locked" or direct data loading are refused."""
import sys,re,json,time,hashlib,pathlib,importlib.util
import numpy as np
HERE=pathlib.Path(__file__).resolve().parent; sys.path.insert(0,str(HERE.parent/"common"))
from scipy.linalg import qr
from score114 import curves,uniform,errors,N
MS=(8,15,38); KEYS=("rmse","peak","adhesion","adh_area_rel"); SIG=10.0**np.arange(-5,1.01,.5)

def linear(Y,idx): return Y@np.stack([np.interp(np.arange(N),idx,e) for e in np.eye(len(idx))])
def gp(Y,i,mu,C,g):
    R=mu+(Y-mu[i])@np.linalg.solve(C[np.ix_(i,i)]+g*np.eye(len(i)),C[i]); R[:,i]=Y; return R
def qrpos(F,m):
    w,V=np.linalg.eigh(np.cov(F.T)); return np.sort(qr(V[:,::-1][:,:m].T,pivoting=True)[2][:m])
class Gauss:
    """same method as common/p13_t114_pod.py; noise variance chosen on the last 20 % of the training rows"""
    def __init__(s,q): s.q=q
    def positions(s,m,F): return qrpos(F,m) if s.q else uniform(m)
    def fit_predict(s,F,Y,idx):
        c=int(.8*(len(F)//100))*100; A,B=F[:c],F[c:]; i=s.positions(len(idx),A); mu,C=A.mean(0),np.cov(A.T)
        g=min(SIG,key=lambda g:np.median(errors(gp(B[:,i],i,mu,C,g),B)["rmse"])); return gp(Y,idx,F.mean(0),np.cov(F.T),g)
class Linear:
    positions=staticmethod(lambda m,F:uniform(m)); fit_predict=staticmethod(lambda F,Y,idx:linear(Y,idx))

def load_mod(p):
    p=pathlib.Path(p).resolve(); src=p.read_text()
    if re.search(r"locked|LOCKED|nsdata|\.nhf|curves\s*\(",src): sys.exit(f"REFUSED {p.name}: source mentions locked data or loads data itself; check by hand")
    sys.path.insert(0,str(p.parent)); sp=importlib.util.spec_from_file_location("cand_"+p.stem,p); m=importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return f"{p.parent.name}/{p.stem}",m,hashlib.sha256(p.read_bytes()).hexdigest()
def predict(M,train,T,m):
    idx=np.asarray(M.positions(m,train.copy())); 
    assert idx.shape==(m,) and np.issubdtype(idx.dtype,np.integer) and len(set(idx.tolist()))==m and 0<=idx.min() and idx.max()<N,f"bad positions {idx}"
    idx=np.sort(idx); K=T[:,idx].copy(); R=np.asarray(M.fit_predict(train.copy(),K.copy(),idx.copy()),float)
    assert R.shape==T.shape and np.isfinite(R).all(),f"bad output {R.shape}"
    few=np.asarray(M.fit_predict(train.copy(),K[:40].copy(),idx.copy()),float)      # does a curve's result depend on the other test curves?
    return idx,R,float(np.abs(few-R[:40]).max()/np.ptp(T)),float(np.abs(R[:,idx]-K).max())
def ci(d,blk,n=4000):
    """median paired difference (candidate - baseline), 95 % interval, resampling whole 5-row blocks"""
    u=np.unique(blk); ix=[np.flatnonzero(blk==b) for b in u]; g=np.random.default_rng(0)
    s=[np.median(d[np.concatenate([ix[j] for j in g.integers(len(u),size=len(u))])]) for _ in range(n)]
    return float(np.median(d)),*map(float,np.percentile(s,[2.5,97.5])),int(sum(np.median(d[i])<0 for i in ix)),len(u)
def main(a):
    if len(a)<2 or a[0] not in ("--dry","--locked"): sys.exit(__doc__)
    final=a[0]=="--locked"; C=[load_mod(p) for p in a[1:]]; mark=HERE/"LOCKED_RUN.json"
    F,r=curves("Forward","dev")
    if final:
        if mark.exists(): sys.exit(f"REFUSED: the locked rows were already used, see {mark}")
        for nm,M,_ in C:                                   # rehearse on DEV first, so a crash cannot burn the locked run
            for m in MS: predict(M,F[r<40],F[(r>=45)&(r<47)],m)
        mark.write_text(json.dumps(dict(time=time.ctime(),modules={n:h for n,_,h in C}),indent=1))
        train=F; test={s:curves(s,"locked") for s in ("Forward","Backward")}; out=HERE/"result_locked.json"
    else:
        train=F[r<40]; B,_=curves("Backward","dev"); q=r>=45; test={"Forward":(F[q],r[q]),"Backward":(B[q],r[q])}; out=pathlib.Path("result_dry.json").resolve()   # dry output goes to the current folder
    base={"linear":Linear,"gauss-u":Gauss(0),"gauss-qr":Gauss(1)}; res={}
    print("FINAL, LOCKED rows 75-99" if final else "DRY RUN inside DEV, not a result",f"| train {len(train)} Forward curves | medians, % of each curve's range (adh_area_rel: % of the true area)")
    for seg,(T,rt) in test.items():
        blk=(rt-rt.min())//5
        for m in MS:
            E={}
            for nm,M in {**base,**{n:M for n,M,_ in C}}.items():
                idx,R,dep,keep=predict(M,train,T,m); E[nm]=errors(R,T); e=E[nm]
                res[f"{seg}|{m}|{nm}"]={"positions":idx.tolist(),**{k:[float(np.median(e[k])),float(np.percentile(e[k],95))] for k in KEYS}}
                print(f"{seg:8s} {m:2d} {nm:22s} "+" | ".join(f"{k} {np.median(e[k]):6.3f} p95 {np.percentile(e[k],95):6.2f}" for k in KEYS)+("  WARNING result depends on other test curves" if dep>1e-6 else "")+(f"  note: kept samples changed by up to {keep:.2g} nN" if keep>1e-9 else ""))
            for nm,_,_ in C:
                for b in base:
                    v={k:ci(E[nm][k]-E[b][k],blk) for k in KEYS}; res[f"{seg}|{m}|{nm} - {b}"]=v
                    print(f"{'':12s}{nm} - {b:8s} "+" | ".join(f"{k} {x[0]:+.3f} [{x[1]:+.3f},{x[2]:+.3f}] better in {x[3]}/{x[4]}" for k,x in v.items()))
    out.write_text(json.dumps(res,indent=1)); print("wrote",out,"\nOnly 5 row blocks: the intervals are rough and probably too narrow. Same sample, probe and scan as training.")
if __name__=="__main__": main(sys.argv[1:])
