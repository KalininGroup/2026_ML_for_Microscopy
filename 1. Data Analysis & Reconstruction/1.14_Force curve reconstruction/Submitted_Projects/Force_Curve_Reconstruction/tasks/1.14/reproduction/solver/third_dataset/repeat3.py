"""Repeat noise: zero scan (one spot) and same-area pairs. Full curves only, no reconstruction. See PLAN2.md."""
import score3 as s; from fvreader import *
from score3 import getmap,measure
p=[p for p in D3.glob("*.spm") if "zeroscan" in p.name][0]; i=info(p); F=force(i).reshape(-1,int(i["n"])); C=np.c_[F[:,:i["na"]][:,::-1],F[:,i["na"]:i["na"]+i["nr"]]]; M=measure(C,i["na"],i); g=np.median(np.ptp(C,axis=1)); b=C[:,-102:].mean(1,keepdims=True); Z=C-b
print("zero scan: range",g.round(2),"nN; consecutive curves differ by RMS",(100*np.median(np.sqrt((np.diff(Z,axis=0)**2).mean(1)))/g).round(2),"% of range; adhesion |diff| consecutive",np.median(np.abs(np.diff(M["adhesion"]))).round(3),"nN =",(100*np.median(np.abs(np.diff(M["adhesion"])))/g).round(2),"%; each curve vs mean",(100*np.median(np.sqrt(((Z-Z.mean(0))**2).mean(1)))/g).round(2),"%")
for x,y in (("00014","00015"),("00096","00097"),("00032","00031")):
    i1,A,ca,_,na,_=getmap(x); i2,B,cb,_,nb,_=getmap(y); n=min(A.shape[1],B.shape[1]); A,B=A[:,-n:],B[:,-n:]; nr=i1["nr"]; na=n-nr; f=lambda C:C-C[:,-(nr//5):].mean(1,keepdims=True); A,B=f(A),f(B)
    ma,mb=[np.nan_to_num(measure(np.nan_to_num(Q),na,i1)["adhesion"]).reshape(128,128) for Q in (A,B)]; z=lambda m:(lambda c:(c-c.mean())/c.std())(np.clip(m,*np.percentile(m,[2,98]))); best=(-2,)
    for dy in range(-24,25):
        for dx in range(-24,25):
            u=z(ma)[max(0,dy):128+min(0,dy),max(0,dx):128+min(0,dx)]; v=z(mb)[max(0,-dy):128+min(0,-dy),max(0,-dx):128+min(0,-dx)]; best=max(best,(np.corrcoef(u.ravel(),v.ravel())[0,1],dy,dx))
    r,dy,dx=best; yy,xx=np.mgrid[max(0,dy):128+min(0,dy),max(0,dx):128+min(0,dx)]; ia=(yy*128+xx).ravel(); ib=((yy-dy)*128+xx-dx).ravel(); ok=ca[ia]&cb[ib]; ia,ib=ia[ok],ib[ok]; D=A[ia]-B[ib]; g=np.median(np.ptp(A[ia],axis=1)); h=np.sqrt((D**2).mean(1)); ad=np.abs(ma.ravel()[ia]-mb.ravel()[ib])
    print(x,y,"adhesion-map correlation after shift",r.round(2),"shift rows/cols",dy,dx,"used" if r>.3 else "NOT used (below 0.3)","| same-place difference: curve",np.median(h).round(4),"nN =",(100*np.median(h)/g).round(2),"% of range; adhesion",np.median(ad).round(4),"nN; medians",np.median(ma).round(3),np.median(mb).round(3))
