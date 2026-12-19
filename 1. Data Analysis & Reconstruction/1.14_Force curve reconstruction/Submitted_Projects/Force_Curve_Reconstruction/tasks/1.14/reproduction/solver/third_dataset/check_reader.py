"""Full curves only: time order of the segments, first-sample glitches, missing samples, speed of the stored height."""
from fvreader import *
for p in sorted(D3.glob("*.spm")):
    i=info(p)
    if not i["force"]: continue
    st=max(1,i["nx"]//128); F=force(i,st).reshape(-1,int(i["n"])); na,nr=i["na"],i["nr"]; A,R,H=F[:,:na],F[:,na:na+nr],F[:,na+nr:]; g=np.ptp(R,axis=1); m=np.median; ms=np.isnan(A).sum(1)
    print("--",p.name[:45],"| curves with missing approach samples",(ms>0).sum(),"of",len(ms),"p99",np.percentile(ms,99),"all-missing",(ms==na).sum(),"| nan only at stored end",bool((np.diff(np.isnan(A).astype(int),axis=1)>=0).all()))
    print("   |A[first]-H[0]|",m(abs(A[:,1]-H[:,0])).round(3),"|A[last]-H[0]|",np.nanmedian(abs(A[:,-60 if ms.max() else -1]-H[:,0])).round(3),"|H[-1]-R[0]|",m(abs(H[:,-1]-R[:,1])).round(3),"range",m(g).round(3))
    for nm,S in (("approach",A),("retract",R),("hold",H)):
        j=[abs(S[:,q]-(2*S[:,q+1]-S[:,q+2])) for q in range(5)]; print("   first-sample jumps",nm,"share >10 % of range, samples 0..4:",[float((x>.1*g).mean().round(4)) for x in j],"median % of range",[float((100*m(x/g)).round(2)) for x in j])
    if i["zoff"]:
        Z=block(i,st*8,True).reshape(-1,int(i["n"])).astype("f8"); Z[Z==BAD]=np.nan; Z*=i["zlsb"]*i["zsens"]
        for nm,S in (("approach",Z[:,:na]),("retract",Z[:,na:na+nr])): q=np.nanmedian(S-S[:,20:21],0); print("   height",nm,"at 20, 1/4, 1/2, 3/4, end (nm):",q[[20,len(q)//4,len(q)//2,3*len(q)//4,-1 if nm=="retract" else -60]].round(1),"ramp",i["ramp_nm"])
