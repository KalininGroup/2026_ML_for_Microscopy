"""Task 1.13 on the new maps: frozen package counter, comparisons, forward/backward agreement, label maps for registration.
usage: c113.py KEY|KEY:R|KEY:L ...   -> out/c113_<key>.json and out/lab_<key>.npz"""
import sys,json,hashlib,time; sys.path.insert(0,__file__.rsplit('/',1)[0])
from nsio import *
from crops import box,flat
sys.dont_write_bytecode=True
PK=pathlib.Path(__file__).resolve().parent/"frozen"
HASH=dict(l.split()[::-1] for l in (PK/"frozen_hashes.txt").read_text().splitlines() if len(l.split())==2)
for f in ("features.py","methods.py"):
    h=hashlib.sha256((PK/f).read_bytes()).hexdigest(); assert h in (PK/"frozen_hashes.txt").read_text(),f
sys.path.insert(0,str(PK)); import methods as V
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score as ARI
def phase(F,n=150):
    N=F.shape[-1]; x=np.linspace(0,N-1,n); i=np.minimum(x.astype(int),N-2); w=(x-i).astype("f4"); return F[...,i]*(1-w)+F[...,i+1]*w
def load(target,native=False):
    key,_,crop=target.partition(":"); P={}
    for s in ("fwd","bwd"):
        M=Map(key,s)
        if crop: r0,r1,c0,c1=box(Map(key),crop); F=M.rows(r0,r1)[:,c0:c1]; T=M.topo()[r0:r1,c0:c1]; step=1
        else: step=M.nx//128; F=M.cube(step); T=M.topo()[::step,::step]
        fw=M.free_nm
        if not native: F=phase(F); fw=phase(fw[None])[0]
        P[s]=(F.astype("f8"),fw+F.astype("f8")/M.k,T)
    a,b=P["fwd"],P["bwd"]; ny,nx,n=a[0].shape
    return dict(name=target,kind="wavemode",ny=ny,nx=nx,F_a=a[0],d_a=a[1],topo_a=a[2],F_b=b[0],d_b=b[1],topo_b=b[2],pass_mode="fb",meta=dict(k_N_m=M.k,n=n)),M,step
def swap(M): return {**M,**{f"{q}_{x}":M[f"{q}_{y}"] for q in("F","d","topo") for x,y in("ab","ba")}}
def otsu(v): t=V.otsu_threshold_1d(v.ravel()); return (v>t).astype(int)
def small(r): return dict(k=r["k"],low=r["k_low"],high=r["k_high"],status=r["status"],reason=r["reason"],pass_ari=None if np.isnan(r["ver_pass_ari"]) else round(r["ver_pass_ari"],3),areas=[round(x,3) for x in r["area_fracs"]],
    regions=r["region_stats"],decisions={p:(d["k"],d["reason"],{str(a):b for a,b in d["artifacts"].items()}) for p,d in r["decisions"].items()},cand=r["cand_summary"])
def run(target,native=True):
    t=time.time(); M,m,step=load(target); P=V.prepare_map(M,smooth=True,slope_correct=False); r=V.run_vpr(P); o=dict(target=target,shape=[M["ny"],M["nx"]],ours=small(r),
      diag={q:(round(v,3) if isinstance(v,float) else v) for q,v in P["diagnostics"].items() if not isinstance(v,(dict,list))},shift=list(map(int,P["shift"])),r_pass=[round(x,2) for x in P["r_pass_ch"]])
    Q=V.prepare_map(swap(M),smooth=True,slope_correct=False); o["ours_bwd"]=small(V.run_vpr(Q)); r2=V.run_vpr(Q)
    o["ours"]["fb_ari"]=float(ARI(r["labels"].ravel(),r2["labels"].ravel())) if min(r["k"],r2["k"])>1 else None    # whole pipeline on each scan
    if native: o["ours_native"]=small(V.run_vpr(V.prepare_map(load(target,True)[0],smooth=True,slope_correct=False)))
    lab=dict(ours=r["labels"],ours_b=r2["labels"])
    from sklearn.metrics import silhouette_score
    for q,Z in (("",P["full_Za_sm"]),("_b",Q["full_Za_sm"])):
        X=Z.reshape(-1,Z.shape[2]); S={}
        for k in range(2,7): l=KMeans(k,n_init=10,random_state=0).fit_predict(X); S[k]=(silhouette_score(X,l,sample_size=3000,random_state=0),l)
        k=max(S,key=lambda i:S[i][0]); lab["kmeans"+q]=S[k][1].reshape(Z.shape[:2]); lab["kmeans2"+q]=S[2][1].reshape(Z.shape[:2]); o["kmeans_k"+q]=int(k); o["sil"+q]={i:round(float(v[0]),3) for i,v in S.items()}
    lab["height"],lab["height_b"]=otsu(flat(M["topo_a"])),otsu(flat(M["topo_b"])); lab["otsu_adh"],lab["otsu_adh_b"]=otsu(P["full_X_raw"][:,:,0]),otsu(Q["full_X_raw"][:,:,0])
    o["fb"]={q:round(float(ARI(lab[q].ravel(),lab[q+"_b"].ravel())),3) for q in("kmeans","kmeans2","height","otsu_adh")}
    if ":" not in target:
        X,Y=m.pos(); lab.update(x=X.mean(0)[::step],y=Y.mean(1)[::step])
    np.savez_compressed(f"out/lab_{target.replace(':','_')}.npz",topo=M["topo_a"],feat=P["full_X_raw"].astype("f4"),feat_b=Q["full_X_raw"].astype("f4"),**lab)
    json.dump(o,open(f"out/c113_{target.replace(':','_')}.json","w"),indent=1,default=float)
    print(target,o["shape"],"ours",o["ours"]["k"],[o["ours"]["low"],o["ours"]["high"]],o["ours"]["status"],o["ours"]["areas"],"passARI",o["ours"]["pass_ari"],o["ours"]["fb_ari"],"| bwd",o["ours_bwd"]["k"],"| native",o.get("ours_native",{}).get("k"),"| kmeans",o["kmeans_k"],o["kmeans_k_b"],"| fb",o["fb"],f"{time.time()-t:.0f}s",flush=True)
    for c in o["ours"]["cand"]: print("    ",c)
if __name__=="__main__":
    for k in sys.argv[1:]: run(k)
