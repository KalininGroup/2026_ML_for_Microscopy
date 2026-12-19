"""For each candidate pair (NCC >= 0.4), take the best corner-template alignment and recompute NCC over the WHOLE implied overlap.
A true overlap stays high; a chance match falls to ~0. Writes bm111/overlap_verified.json [[ncc_full, overlap_px, a, b], ...]."""
import json, logging, sys; from pathlib import Path
logging.disable(50)
import cv2, numpy as np, tifffile
B=Path(__file__).resolve().parent; D=B.parent/"dl_nomad/TEM_TIF_files"; C={}
def I(k):
    if k not in C:
        with tifffile.TiffFile(D/f"Os80_IIb_{k}.TIF") as t: n,d=t.pages[0].tags["XResolution"].value; C[k]=(t.pages[0].asarray()[:2048].astype(np.float32),d/n*1e7)
    return C[k]
def rs(k,w): a,p=I(k); a=cv2.resize(a,None,fx=p/w,fy=p/w,interpolation=cv2.INTER_AREA); return a-cv2.GaussianBlur(a,(0,0),12)
out=[]
for r,x,y in json.load(open(B/"overlap.json")):
    if r<0.3: break
    hi,lo=(x,y) if I(x)[1]<=I(y)[1] else (y,x); w=max(I(lo)[1],20.); L,H=rs(lo,w),rs(hi,w); n=H.shape[0]; s=min(max(64,n//2),n); best=(-1,)
    for yy in sorted({0,(n-s)//2,n-s}):
        for xx in sorted({0,(n-s)//2,n-s}):
            t=H[yy:yy+s,xx:xx+s]
            if t.std()<6 or s>min(L.shape): continue
            m=cv2.matchTemplate(L,t,cv2.TM_CCOEFF_NORMED); _,v,_,(px,py)=cv2.minMaxLoc(m); best=max(best,(v,py-yy,px-xx))
    _,dy,dx=best; y0,y1=max(0,dy),min(L.shape[0],dy+n); x0,x1=max(0,dx),min(L.shape[1],dx+n); p,q=L[y0:y1,x0:x1],H[y0-dy:y1-dy,x0-dx:x1-dx]
    out.append((round(float(np.corrcoef(p.ravel(),q.ravel())[0,1]),3),int(p.size),round(p.size/min(L.size,H.size),2),x,y,r))
out.sort(reverse=True); json.dump(out,open(B/"overlap_verified.json","w"))
ann={"05","11","17","26","28","38","39","44","46"}
print("verified>=.5:",[(o[0],o[2],o[3],o[4]) for o in out if o[0]>=.5]); print("between:",[(o[0],o[2],o[3],o[4]) for o in out if .25<=o[0]<.5]); print("annotated:",[o for o in out if o[3] in ann and o[4] in ann])
