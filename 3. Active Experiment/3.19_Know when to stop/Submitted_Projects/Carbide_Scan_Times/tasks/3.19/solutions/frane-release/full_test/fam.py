"""Familiarity S7, exactly as swarm319/PLAN.md line 21 and feats()/sig() in swarm319/run.py; the only change is real 150 px thumbnails instead of JPEG panels."""
import os
for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","VECLIB_MAXIMUM_THREADS"): os.environ[k]="2"
import csv, json, numpy as np
from scipy import ndimage as ndi
from scipy.optimize import nnls
H=os.path.dirname(os.path.abspath(__file__)); TH=np.load(f"{H}/inv/thumbs.npz"); M={r["File Name"]:r for r in csv.DictReader(open(f"{H}/inv/Metadata_All_Samples__Sheet1.csv"))}
SELF={(r["roi"],r["view"]):r["file_id"] for r in csv.DictReader(open(f"{H}/repro/selection.csv"))}; ROIS=sorted({k[0] for k in SELF}); SPEC=["AsCast","Q980_0h_WC","Q980_9h_AC"]; sp=lambda r:next(s for s in SPEC if r.startswith(s))
RES=[r for g in (0,1) for r in json.load(open(f"{H}/retrain_out/res_gpu{g}.json"))]
def feats(i,c={}):
    if i not in c:
        a=ndi.gaussian_filter(TH[i].astype(float),.5); m=np.median(a); q=np.percentile(a,[25,75]); a=(a-m)/(q[1]-q[0]); b=[a]+[ndi.gaussian_filter(a,s) for s in (1,2,4,8)]
        c[i]=np.r_[np.percentile(a,[10,25,75,90]),[np.log((b[k]-b[k+1]).var()) for k in range(4)]]
    return c[i]
def S7(i,states,view):
    """Distance of image i to the nearest training image of the same view (the 48 known images, regions of the training states only)."""
    X=np.array([feats(SELF[r,view]) for r in ROIS if sp(r) in states]); sd=X.std(0)+1e-9; return float(np.sqrt((((X-feats(i))/sd)**2).mean(1)).min())
def err(states,roi,view):
    q=[r for r in RES if tuple(r["train"])==tuple(states) and r["roi"]==roi and r["view"]==view]; assert len(q)==4; return abs(100*np.mean([r["hard"] for r in q])-100*q[0]["true"])
others=lambda h:[s for s in SPEC if s!=h]
OLD={(r,v):(S7(SELF[r,v],others(sp(r)),v),err(others(sp(r)),r,v)) for r in ROIS for v in ("bse_low","bse_high")}
def fit(h):
    P=[(S7(SELF[r,v],[a],v),err([a],r,v)) for a,b in (others(h),others(h)[::-1]) for r in ROIS if sp(r)==b for v in ("bse_low","bse_high")]; x,y=np.array(P).T; return nnls(np.c_[np.ones_like(x),x],y)[0]
FIT={h:fit(h) for h in SPEC}
def cut(drop):
    """Fixed alarm level: halfway between the least familiar good (<= 3 pp) and the most familiar bad (> 3 pp) old low-dwell image, the region itself left out; if they overlap, best sensitivity + specificity."""
    x=np.array([OLD[r,"bse_low"] for r in ROIS if r!=drop]); s,b=x[:,0],x[:,1]>3; t=np.sort(s); m=(t[1:]+t[:-1])/2; j=[(s[b]>q).mean()+(s[~b]<=q).mean() for q in m]; k=np.flatnonzero(np.isclose(j,max(j))); return float(m[k].mean())
if __name__=="__main__":
    prev=[1.66,.63,.64,.72,.64,.53,.64,.53,.98,.67,1.71,1.54]
    for r,p in zip(ROIS,prev): print(r.ljust(28),"S7 low",round(OLD[r,"bse_low"][0],2),"(JPEG",p,") err",round(OLD[r,"bse_low"][1],2),"| high",np.round(OLD[r,"bse_high"],2),"cut",round(cut(r),2))
    x=np.array([OLD[r,"bse_low"] for r in ROIS]); b=x[:,1]>3; print("AUC low >3pp",np.mean(x[b,0][:,None]>x[~b,0])); print("fits",{h:FIT[h].round(2).tolist() for h in SPEC},"old: AsCast .92,.24; 0h 2.43,.5; 9h 1.29,.27")
    import collections; g=collections.defaultdict(list)
    for i in TH.files: g["_".join(M[i][k] for k in ("Sample","Kind","Etching"))].append(i)
    def n(i): a=TH[i].astype(float); a=ndi.gaussian_filter(a,1)-ndi.gaussian_filter(a,12); return a-a.mean()
    def sh(i,j): a,b=n(i),n(j); f=np.fft.ifft2(np.fft.fft2(a)*np.conj(np.fft.fft2(b))).real/np.sqrt((a**2).sum()*(b**2).sum()); k=np.unravel_index(np.abs(f).argmax(),f.shape); return abs(f[k]),max(min(k[0],150-k[0]),min(k[1],150-k[1]))
    ref={r:SELF[r,"bse_high"] for r in ROIS}; low=[];shift=[]
    for r in ROIS:
        for i in g[r]:
            q,s=sh(i,ref[r]); best=max(sh(i,ref[o])[0] for o in ROIS if o!=r); low.append((round(q-best,3),round(q,2),s,i,r,M[i]["SEM"],M[i]["Detector"],M[i]["Voltage"])); shift.append(s)
    low.sort(); print("images matching another region better:",sum(x[0]<=0 for x in low)); print(*low[:12],sep="\n"); print("shift in thumbnail px (6.8 px each):",collections.Counter(shift))
