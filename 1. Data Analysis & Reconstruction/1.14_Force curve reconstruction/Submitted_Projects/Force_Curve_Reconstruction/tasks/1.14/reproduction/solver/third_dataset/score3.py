"""Part 2 scorer. Usage: score3.py 00031   (development)  |  score3.py final   (once)"""
from fvreader import *
import pickle,time,json,warnings; warnings.filterwarnings("ignore")
from scipy.interpolate import CubicSpline
import flib, a
import methods as e_       # e's Few (unchanged); only its curve length is not needed there
ID={re.search(r"_(\d{5})\.spm",p.name)[1]:p for p in D3.glob("*.spm") if re.search(r"_(\d{5})\.spm",p.name) and "Quantitative" not in p.name}
FINAL=["00032","00014","00015","00096","00097","00030","00029"]; KS=("rmse","adhesion","work","peak")
def getmap(q):
    i=info(ID[q]); F=force(i,i["nx"]//128).reshape(-1,int(i["n"])); na,nr=i["na"],i["nr"]; A=F[:,:na][:,::-1]; R=F[:,na:na+nr]; ms=np.isnan(A).sum(1)
    d=int(np.percentile(ms,99)); C=np.c_[A[:,d:],R]; return i,C,~np.isnan(C).any(1),np.arange(len(C))//128,na-d,dict(missing=int((ms>0).sum()),cut=d)
def measure(C,na,i):
    R=C[:,na:]; nr=R.shape[1]; b=R[:,-(nr//5):].mean(1,keepdims=True); G=R-b; sep=np.arange(nr)*i["ramp_nm"]/nr+G/i["k"]; P=np.clip(-G,0,None)
    return dict(adhesion=-G.min(1),peak=C.max(1)-b[:,0],work=((P[:,1:]+P[:,:-1])/2*np.diff(sep,axis=1)).sum(1))
def even(N,m): return np.unique(np.round(np.linspace(0,N-1,m)).astype(int))
def lin(Y,idx,N): return Y@np.stack([np.interp(np.arange(N),idx,e) for e in np.eye(len(idx))])
def t2(Y,idx,K):
    mu=K.mean(0); z=mu[idx]-mu[idx].mean(); y=Y-Y.mean(1,keepdims=True); R=(y@z/(z@z))[:,None]*(mu-mu[idx].mean())+Y.mean(1,keepdims=True); R[:,idx]=Y; return R
def grid(n,rep):
    c=int(np.ceil(np.sqrt(n))); st=128/c; r=np.random.default_rng(100*rep+n); oy,ox=r.random(2); yy=((np.arange(c)+oy)*st).astype(int); xx=((np.arange(c)+ox)*st).astype(int)
    p=(yy[:,None]*128+xx[None]).ravel(); return p[np.round(np.linspace(0,len(p)-1,n)).astype(int)]
def regions(C,ok,na,i):
    b=C[:,-(C.shape[1]-na)//5:].mean(1,keepdims=True); Z=(C-b)[ok]/np.median(np.ptp(C[ok],axis=1)); adh=Z.min(1); c=Z[[np.argsort(Z[:,na:].sum(1))[int(.02*len(Z))],np.argsort(Z[:,na:].sum(1))[int(.98*len(Z))]]]
    for _ in range(50): l=((Z[:,None,::2]-c[None,:,::2])**2).sum(2).argmin(1); c=np.stack([Z[l==k].mean(0) for k in (0,1)])
    o=np.full(len(C),-1); o[ok]=l if (l==0).sum()>=(l==1).sum() else 1-l; return o      # 0 = larger region
def run(q,train=None):
    t0=time.time(); i,C,comp,row,na,meta=getmap(q); N=C.shape[1]; M=measure(np.nan_to_num(C),na,i); ok=comp&(M["adhesion"]>.2*np.median(M["adhesion"][comp])); reg=regions(C,ok,na,i); out=[]; PC={}
    flib.N=a.N=N; flib.X=a.X=np.arange(N); pct=[(f"{p}%",int(round(p/100*N))) for p in (5,10,25)]; cnt=[(lab,m) for lab,m in pct]+[(str(m),m) for m in (13,26)]
    S=C if train is None else getmap(train)[1]; sc=comp if train is None else ~np.isnan(S).any(1)
    for rep in range(5):
        p=grid(50,rep); p=p[sc[p]]; K=S[p]; te=comp.copy(); te[p]=False; F=C[te]; T={k:v[te] for k,v in M.items()}; o=ok[te]; rg=reg[te]; done={}
        for lab,m in cnt:
            if m in done: out+= [dict(x,lab=lab) for x in done[m]]; [PC.__setitem__((lab,nm),PC[dl,nm]) for (dl,nm) in list(PC) if dl==done[m][0]["lab"]] if rep==0 else None; continue
            idx=even(N,m); Y=F[:,idx]; c=CubicSpline(idx,Y,axis=1)(np.arange(N)); g=e_.Few(K,idx); Rs=dict(linear=lin(Y,idx,N),cubic=c,T2=t2(Y,idx,K),GW=g.rec(Y))
            if rep==0 and m<=51 and train is None:
                for nm,fp,md in (("A1",a.positions,"plain"),("W2",flib.positions_wide,"wide")):
                    try: pp=fp(m,K); G=flib.fit(K,pp,md); Rs[nm]=G.predict(F[:,pp],pp,G.sig)
                    except Exception as ex: print(q,lab,nm,"failed",repr(ex)[:90])
            rs=[]
            for nm,R in Rs.items():
                r=np.sqrt(((R-F)**2).mean(1)); mr=measure(R,na,i); er=dict(rmse=r,**{k:np.abs(mr[k]-T[k]) for k in T}); rel=100*r/np.ptp(F,axis=1)
                d=dict(map=q,train=train,lab=lab,m=m,N=N,rep=rep,method=nm,rel=np.median(rel[o]),rmse_all=np.median(r),r_adh=np.corrcoef(mr["adhesion"][o],T["adhesion"][o])[0,1])
                for k in KS: d[k]=np.median(er[k][o]); d[k+"_p95"]=np.percentile(er[k][o],95); d[k+"_r0"]=np.median(er[k][rg==0]); d[k+"_r1"]=np.median(er[k][rg==1])
                rs.append(d)
                if rep==0: PC[lab,nm]={k:v.astype("f4") for k,v in er.items()}
            done[m]=rs; out+=rs
        if rep==0: PC["row"]=row[te]; PC["ok"]=o; PC["rg"]=rg
    meta.update(N=N,na=na,complete=int(comp.sum()),scored=int(ok.sum()),region1=float((reg==1).sum()/ok.sum()),range=float(np.median(np.ptp(C[ok],axis=1))),medians={k:float(np.median(v[ok])) for k,v in M.items()},
      level=[float(x) for x in np.percentile(C[comp][:,-(i["nr"]//5):].mean(1),[5,50,95])],reg_medians={k:[float(np.median(v[reg==z])) for z in (0,1)] for k,v in M.items()},
      neighbour_adh=float(np.median(np.abs(np.diff(M["adhesion"].reshape(128,128),axis=1))[(ok.reshape(128,128)[:,1:]&ok.reshape(128,128)[:,:-1])])))
    print(q,"train",train,meta,round(time.time()-t0),"s",flush=True); return out,PC,meta
if __name__=="__main__":
    if sys.argv[1]=="final":
        assert not os.path.exists(OUT/"score3_final.pkl"), "already scored once"
        res={(q,None):run(q) for q in FINAL}; res.update({(b,x):run(b,x) for x,b in (("00014","00015"),("00096","00097"))}); pickle.dump(res,open(OUT/"score3_final.pkl","wb"))
    else:
        assert sys.argv[1]=="00031"; pickle.dump({("00031",None):run("00031")},open(OUT/"score3_dev.pkl","wb"))
