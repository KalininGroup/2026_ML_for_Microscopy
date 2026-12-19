"""Do any two TEM images show the same tissue (leak between folds)? Resample the finer image to the coarser pixel size
and template-match its central parts, all rotations 0 (same session, same holder). Writes bm111/overlap.json."""
import glob, json, logging, re, sys; from pathlib import Path
logging.disable(50)
import numpy as np, tifffile, cv2
R=Path(__file__).resolve().parents[1]; I={}; P={}; S={}
for f in sorted(glob.glob(str(R/"dl_nomad/TEM_TIF_files/*.TIF"))):
    k=re.search(r"_(\d+)\.TIF",f)[1]
    with tifffile.TiffFile(f) as t:
        T=t.pages[0].tags; n,d=T["XResolution"].value; P[k]=d/n*1e7; a=t.pages[0].asarray()
    I[k]=a[:2048].astype(np.float32)
ks=list(I); out=[]
for i,a in enumerate(ks):
    for b in ks[i+1:]:
        hi,lo=(a,b) if P[a]<=P[b] else (b,a)
        w=max(P[lo],20.0)                      # work at >=20 nm/px
        L=cv2.resize(I[lo],None,fx=P[lo]/w,fy=P[lo]/w,interpolation=cv2.INTER_AREA)
        Hh=cv2.resize(I[hi],None,fx=P[hi]/w,fy=P[hi]/w,interpolation=cv2.INTER_AREA)
        hp=lambda x:x-cv2.GaussianBlur(x,(0,0),12)
        L,Hh=hp(L),hp(Hh); n=Hh.shape[0]; best=(-1,)
        s=max(64,n//2)
        if n<64: s=n
        for y in sorted({0,(n-s)//2,n-s}):
            for x in sorted({0,(n-s)//2,n-s}):
                t=Hh[y:y+s,x:x+s]
                if t.std()<6 or s>min(L.shape): continue
                r=cv2.matchTemplate(L,t,cv2.TM_CCOEFF_NORMED); best=max(best,(float(r.max()),))
        out.append((round(best[0],3),a,b))
out.sort(reverse=True); json.dump(out,open(R/"bm111/overlap.json","w"))
ann={"05","11","17","26","28","38","39","44","46"}
print("top all",out[:40]); print("annotated pairs",[o for o in out if o[1] in ann and o[2] in ann][:12])
