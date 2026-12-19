"""Usage: run_offset.py m   -> out/offset_m.npz (per-curve errors). Then ana_offset.py m prints offset_m.txt"""
from flib import *
import h5py,time,nanosurf,pathlib
m=int(sys.argv[1]); t0=time.time(); F,r=curves(); MR=np.median(np.ptp(F,axis=1)); U=np.random.default_rng(7).uniform(-.25,.25,(len(F),1))*MR
g=h5py.File(pathlib.Path(nanosurf.__file__).parent/"apps/wavemode_nma_analysis/example_data/SBS-PS_example_data.nhf","r")["measurement_0"]
RAW=(g["segment_0/dataset_3"][:1050000].reshape(7000,150)-g["dataset_0"][:].astype(float))*10/65536*2.1529964550029692e-08*2.3128524906772827*1e9   # real deflection minus free wave, baseline NOT removed
c=RAW-F; assert np.ptp(c,axis=1).max()<.01, np.ptp(c,axis=1).max()
OFF={"normal":0*U}|{f"{o:+d}%":0*U+o/100*MR for o in (-50,-25,-10,-5,5,10,25,50)}|{"random +-25%":U}
E={}; pos=[]
def put(v,case,b,e):
    for k in KEYS: E.setdefault(f"{v}|{case}|{k}",np.full(len(F),np.nan))[b]=e[k]
def models(T):
    i=a.positions(m,T); w=positions_wide(m,T); o={}
    for nm,p,md in (("A1",i,"plain"),("W1",i,"wide"),("W2",w,"wide"),("G1",i,"gate")):
        M=fit(T,p,md); o[nm]=(p,lambda Y,M=M,p=p:M.predict(Y,p,M.sig))
    for nm,p,kp in (("S1",i,BW),("S2",w,BW),("S3",i,X)):
        f=sub_model(T,p,kp)
        if f: o[nm]=(p,f)
        else: print("   ",nm,"not possible in this fold: no kept baseline point",p.tolist())
    u=uniform(m); o["linear"]=(u,lambda Y:lin(Y,u)); return o,i,w
for f in range(7):
    tr=(r<10*f-5)|(r>=10*f+15); b=r//10==f; o,i,w=models(F[tr]); pos.append((i.tolist(),w.tolist()))
    for case,d in OFF.items():
        T=F[b]+d[b]
        for v,(p,q) in o.items(): put(v,case,b,errors(q(T[:,p]),T))
    T=RAW[b]
    for v,(p,q) in o.items(): put(v,"real: stored->raw",b,errors(q(T[:,p]),T))
    o,_,_=models(RAW[tr])
    for v,(p,q) in o.items(): put(v,"real: raw->raw",b,errors(q(T[:,p]),T))
    print("fold",f,"A1 pos",i.tolist(),"W2 pos",w.tolist(),round(time.time()-t0),"s",flush=True)
np.savez(OUT/f"offset_{m}.npz",r=r,**E)
