"""Questions b and c: new map, zero / 10 / 50 / 200 full curves; alarm. Usage: run_b.py map,map"""
import sys,pathlib; sys.path.insert(0,str(pathlib.Path(__file__).resolve().parent))
from methods import *
import pickle,time
maps=sys.argv[1].split(","); fin=maps[0] in LOCKED; D={m:load(m)["F"] for m in DEV}; out=[]; PC={}; sbs=None
def al(S,s,t):      # header-only alignment: shift by sync distance, scale by setpoint
    sh=int(round(I(t)["sync"]-I(s)["sync"])); return np.roll(np.c_[S[:,:1],S],sh,1)[:,1:]*I(t)["setpoint_nN"]/I(s)["setpoint_nN"]
def sbs_curves(t):
    global sbs
    if sbs is None:
        sys.path.insert(0,str(pathlib.Path(__file__).resolve().parents[2]/"common")); from score114 import curves; sbs=thin(curves("Forward","dev")[0])
    S=sbs; pk=np.median(S.argmax(1)); tt=(T-I(t)["sync"])*150/256+pk; P=np.c_[S,S[:,:1]]; u=tt%150; j=u.astype(int); w=u-j
    return (P[:,j]*(1-w)+P[:,j+1]*w)*I(t)["setpoint_nN"]/np.median(S.max(1)-S[:,:37].mean(1))
for m in maps:
    t0=time.time(); d=load(m,fin); F=d["F"].astype("f8"); M=measure(F,m); ok=contact(M,m); te=d["row"]>=64; Ft=F[te]; Mt={k:v[te] for k,v in M.items()}; okt=ok[te]
    oth=[s for s in DEV if s!=m]; newp=[s for s in oth if GROUP[s]!=GROUP[m]]
    old=np.mean([np.cov(thin(D[s]).T) for s in newp],0)            # pooled within-map covariance, for "mix"
    for k in MS:
        i=uniform(k); Y=Ft[:,i]; base=None
        def rec(R,meth,n=0,rep=0,g=None,**kw):
            global base
            e=errs(R,Ft,Mt,m); o=dict(q="b",map=m,m=k,method=meth,n=n,rep=rep,**summ(e,okt),**kw)
            if meth=="linear": base=e
            o["d_rmse"]=np.median((e["rmse"]-base["rmse"])[okt])
            if g is not None: f=g.flag(Y); o.update(flag_maha=f["maha"].mean(),flag_loo=f["loo"].mean(),flag_maha_c=f["maha"][okt].mean(),flag_loo_c=f["loo"][okt].mean(),tau=getattr(g,"t",np.nan),sig=g.s)
            out.append(o)
            if rep==0: PC[m,k,meth,n]={z:v.astype("f4") for z,v in e.items()}
        rec(lin(Y,i),"linear"); rec(cub(Y,i),"cubic")
        for nm,src in (("zero-newprobe",newp),("zero-othermaps",oth)): g=GM([thin(D[s],1000) for s in src],i); rec(g.rec(Y),nm,g=g)
        g=GM([al(thin(D[s],1000),s,m) for s in newp],i); rec(g.rec(Y),"zero-newprobe-aligned",g=g)
        for s in oth: g=GM([thin(D[s])],i); rec(g.rec(Y),"pair:"+s,g=g)
        g=GM([sbs_curves(m)],i); rec(g.rec(Y),"SBS",g=g)
        rc=(d["row"]-2)//4; cc=(d["col"]-1)//4
        for n in (10,50,200):
            a=int(np.ceil(np.sqrt(n))); st=128/a
            for rep in range(5):
                r=np.random.default_rng(100*rep+n); oy,ox=r.random(2); yy=((np.arange(a)+oy)*st).astype(int); xx=((np.arange(a)+ox)*st).astype(int)
                pos=(yy[:,None]*128+xx[None]).ravel(); pos=pos[np.round(np.linspace(0,len(pos)-1,n)).astype(int)]; K=F[pos]
                for nm,C0 in (("few-only",None),("few-mix",old)): g=Few(K,i,C0); rec(g.rec(Y),nm,n,rep,g)
            pos=np.round(np.linspace(0,(128 if n<=50 else 256)-1,n)).astype(int); g=Few(F[pos],i,old); rec(g.rec(Y),"firstlines-mix",n,0,g)
    print(m,round(time.time()-t0),"s",flush=True)
t="final" if fin else "dev"; pickle.dump(out,open(H/f"out/b_{t}.pkl","wb")); pickle.dump(PC,open(H/f"out/b_{t}_curves.pkl","wb"))
