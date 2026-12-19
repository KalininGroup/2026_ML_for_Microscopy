"""Audit of the very small A1/W2 errors (after scoring, no method change): are hidden samples used? is the error really that small?"""
import score3 as s, flib, a; from score3 import *
for q,m in (("00030",13),("00030",51),("00096",6),("00096",13)):
    i,C,comp,row,na,_=getmap(q); N=C.shape[1]; flib.N=a.N=N; flib.X=a.X=np.arange(N); p=grid(50,0); p=p[comp[p]]; K=C[p].copy(); te=comp.copy(); te[p]=False
    pp=flib.positions_wide(m,K); H=np.full(C[te].shape,np.nan); H[:,pp]=C[te][:,pp]; G=flib.fit(K,pp,"wide"); R=G.predict(H[:,pp],pp,G.sig); F=C[te]; e=np.sqrt(((R-F)**2).mean(1)); g=np.ptp(F,axis=1); am=F[:,na:].argmin(1)
    nn=K[((F[:,None,pp]-F[:,pp].mean(1)[:,None,None]-(K[:,pp]-K[:,pp].mean(1,keepdims=True))[None])**2).sum(2).argmin(1)] if N<200 else None
    print(q,m,"positions",pp.tolist(),"approach/retract join at",na,"| hidden samples = NaN at input: rel error median %.3f p75 %.3f p95 %.3f max %.1f"%tuple(np.percentile(100*e/g,[50,75,95,100])),"| nan in output",np.isnan(R).sum(),"| pull-off index 5/25/50/75/95",np.percentile(am,[5,25,50,75,95]).tolist())
    ea=np.abs(R[:,na:].argmin(1)-am); print("    pull-off position error in samples, median/p95",np.median(ea),np.percentile(ea,95),"| correlation true/rebuilt",np.corrcoef(R[:,na:].argmin(1),am)[0,1].round(3),"| curves spread around their mean: rel RMS %.2f"%np.median(100*np.sqrt(((F-F.mean(1,keepdims=True)-(F-F.mean(1,keepdims=True)).mean(0))**2).mean(1))/g))
    if nn is not None: D=nn-nn.mean(1,keepdims=True); X=F-F.mean(1,keepdims=True); print("    nearest of the 50 training curves (simple check): rel RMS %.2f"%np.median(100*np.sqrt(((D-X)**2).mean(1))/g))
