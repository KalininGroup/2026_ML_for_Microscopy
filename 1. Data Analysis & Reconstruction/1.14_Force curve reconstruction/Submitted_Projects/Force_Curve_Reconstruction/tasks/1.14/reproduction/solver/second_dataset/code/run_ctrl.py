"""Controls added after DEV results (see PLAN addendum)."""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from methods import *
import pickle,importlib.util,warnings; warnings.filterwarnings("ignore")
sp=importlib.util.spec_from_file_location("afin",pathlib.Path(__file__).resolve().parents[2]/"a/a.py"); A_=importlib.util.module_from_spec(sp); sp.loader.exec_module(A_); A_.N=N; A_.X=np.arange(N)
maps=sys.argv[1].split(","); fin=maps[0] in LOCKED; D={m:load(m)["F"] for m in DEV}; out=[]
for m in maps:
    d=load(m,fin); F=d["F"].astype("f8"); M=measure(F,m); ok=contact(M,m); te0=d["row"]>=64
    old=np.mean([np.cov(thin(D[s]).T) for s in DEV if s!=m and GROUP[s]!=GROUP[m]],0)
    for k in MS:
        i=uniform(k)
        for n in (50,200):
            a=int(np.ceil(np.sqrt(n))); st=128/a
            for rep in range(5):
                r=np.random.default_rng(100*rep+n); oy,ox=r.random(2); yy=((np.arange(a)+oy)*st).astype(int); xx=((np.arange(a)+ox)*st).astype(int)
                pos=(yy[:,None]*128+xx[None]).ravel(); pos=pos[np.round(np.linspace(0,len(pos)-1,n)).astype(int)]; K=F[pos]; te=te0.copy(); te[pos]=False      # calibration pixels never scored here
                Y=F[np.ix_(te,i)]; mu=K.mean(0); y=Y-Y.mean(1,keepdims=True); z=mu[i]-mu[i].mean(); g=(y@z/(z@z))[:,None]
                R=dict(linear=lin(Y,i),T1=mu-mu[i].mean()+Y.mean(1,keepdims=True),T2=g*(mu-mu[i].mean())+Y.mean(1,keepdims=True),mix=Few(K,i,old).rec(Y),only=Few(K,i).rec(Y))
                for t in ("T1","T2"): R[t][:,i]=Y
                if rep==0 and k<64:
                    for nm,fp,fr in (("A1",A_.positions,A_.fit_predict),("A2",A_.positions2,A_.fit_predict2)):
                        try: p=fp(k,K); R[nm]=fr(K,F[np.ix_(te,p)],p)
                        except Exception as ex: print(m,k,n,nm,"failed:",repr(ex)[:100])
                Mt={q:v[te] for q,v in M.items()}; o=ok[te]
                for nm,x in R.items():
                    e=errs(x,F[te],Mt,m); out.append(dict(map=m,m=k,n=n,rep=rep,method=nm,**summ(e,o),**{"r_"+q:np.corrcoef((e[q]+Mt[q])[o],Mt[q][o])[0,1] for q in Mt}))
    print(m,flush=True)
t="final" if fin else "dev"; pickle.dump(out,open(H/f"out/ctrl_{t}.pkl","wb"))
maps=list(dict.fromkeys(o["map"] for o in out)); g=lambda q,**k:np.mean([o[q] for o in out if all(o[a]==b for a,b in k.items())] or [np.nan])
for q in ("rmse","rmse_p95","adhesion","adhesion_p95","peak","peak_p95","work","work_p95","r_adhesion","r_peak","r_work"):
    for k in MS:
        for n in (50,200):
            ns=("linear","T1","T2","mix","only","A1","A2"); print(f"{q} m={k} n={n} ["+" ".join(ns)+"] "+" | ".join(f"{m} "+" ".join(f"{g(q,map=m,m=k,n=n,method=s):.3g}" for s in ns) for m in maps))
