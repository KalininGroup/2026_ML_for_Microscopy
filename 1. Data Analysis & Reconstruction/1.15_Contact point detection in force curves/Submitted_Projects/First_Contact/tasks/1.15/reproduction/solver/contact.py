#!/usr/bin/env python3
"""contact.py - contact point of force curves, with uncertainty and a flag for ambiguous curves (Nanosurf task 1.15).

  python contact.py curves.npy  -o out.csv                       # rows = curves, columns = samples in time order (approach, then retract)
  python contact.py map.nhf     -o out.csv --segment Forward     # WaveMode NMA file
  python contact.py curves.csv  --side retract --ring 6.95 --turn 75

Output per curve: contact (sample, decimal, 0 = first), lo80, hi80 (80 % interval), uncertainty (samples), p_bad (estimated chance of being
more than 2 samples off), flag (1 = ambiguous), reason.
approach: first touch (tip-surface gap closes). retract: last touch (solid contact ends). See DEFINITION.md.

Needs: model.npz beside this file, numpy, h5py for .nhf. Tested with 150 and 255 samples per sweep, at least 24 free samples at the free end,
a force peak, and constant time steps. Force in any unit; the sign must be positive for repulsion.
"""
import os,sys,argparse,pathlib
import numpy as np
NB=24                                                   # samples at the start taken as free
def dering(y,P):
    """3-point filter: zero at ringing period P (samples), slow force unchanged. P: number or one per curve; NaN = leave as is"""
    P=np.broadcast_to(np.asarray(P,float),(len(y),))[:,None];c=np.cos(2*np.pi/np.where(np.isfinite(P),P,4));e=np.c_[y[:,:1]*2-y[:,1:2],y,y[:,-1:]*2-y[:,-2:-1]]
    h=(e[:,:-2]-2*c*e[:,1:-1]+e[:,2:])/(2-2*c);return np.where(np.isfinite(P),h,y)
def peak(h,turn=None,w=12):
    s=(h+np.c_[h[:,1:],h[:,-1:]]+np.c_[h[:,:1],h[:,:-1]])/3;i=np.arange(h.shape[1])[None];m=i>=NB+4
    if turn is not None:m=m&(np.abs(i-np.broadcast_to(np.asarray(turn,float),(len(h),))[:,None])<=w)
    return np.where(m,s,-np.inf).argmax(1)
def base(h):
    b=h[:,:NB].mean(1);t=np.arange(NB)-(NB-1)/2;s=(h[:,:NB]*t).sum(1)/(t**2).sum();r=h[:,:NB]-b[:,None]-s[:,None]*t
    return b,np.maximum(r.std(1)*np.sqrt(NB/(NB-2)),1e-6)
O1=np.r_[-20,-16,-13,np.arange(-10,13),14,16,19,22,26,30];O2=np.r_[-12,-9,np.arange(-7,9),11,14]
def features(y,P,turn=None):
    """-> X (n, N, f), peak index. Nothing depends on the absolute sample index."""
    n,N=y.shape;h=dering(y,P);pk=peak(h,turn);b,s=base(h);by,sy=base(y);r=np.arange(n);i=np.arange(N)
    G=h-b[:,None];amp=np.maximum(G[r,pk]-np.minimum(0,np.where(i[None]<=pk[:,None],G,0).min(1)),3*s);Y=y-by[:,None];sn=np.sqrt(s*s+(.002*amp)**2)
    def at(A,o):return A[:,np.clip(i+o,0,N-1)]
    cs=np.c_[np.zeros(n),np.cumsum(G,1)]
    def mean(a,o):lo=np.clip(i+a,0,N);hi=np.clip(i+o,1,N);return (cs[:,hi]-cs[:,lo])/np.maximum(hi-lo,1)
    loc=mean(-14,-5);F=[]
    for o in O1:F.append(at(G,o)/amp[:,None])
    for o in O2:F.append(np.arcsinh((at(G,o)-loc)/sn[:,None]))
    for o in range(-4,7,2):F.append(np.arcsinh((at(Y,o)-loc)/sy[:,None]))
    pos=np.where((i[None]<=pk[:,None])&(i[None]>=8),G,np.inf);im=pos.argmin(1);F.append(i[None]-im[:,None]+0.);F.append(np.repeat((G[r,im]/amp)[:,None],N,1));F.append(np.repeat(np.arcsinh(G[r,im]/sn)[:,None],N,1))
    below=(G<0)&(i[None]<=pk[:,None]);iz=N-1-below[:,::-1].argmax(1);F.append(i[None]-iz[:,None]+0.)
    half=(G<.5*G[r,pk][:,None])&(i[None]<=pk[:,None]);ih=N-1-half[:,::-1].argmax(1);F.append(i[None]-ih[:,None]+0.);F.append((i[None]-pk[:,None])+0.)
    F.append(np.repeat((pk-ih)[:,None]+0.,N,1));F.append(np.repeat(np.log(amp/sn)[:,None],N,1));F.append(np.repeat(np.log(sy/sn)[:,None],N,1))
    dv=np.maximum.accumulate(np.abs(G)/sn[:,None],1);F.append(np.log1p(at(dv,0)));F.append(np.log1p(at(dv,-3)))
    F.append(np.arcsinh((mean(0,4)-mean(-4,0))/sn[:,None]));F.append(np.arcsinh((mean(0,8)-mean(-8,0))/sn[:,None]));F.append((mean(0,8)-mean(-8,0))/amp[:,None])
    return np.stack(F,2).astype("f4"),pk
def cdf_to_quant(p,pk,qs=(.1,.5,.9)):
    """p (n,N): P(contact already made at sample t) -> quantiles of the contact time; sequence made non-decreasing first"""
    n,N=p.shape;i=np.arange(N)[None];p=np.where(i>pk[:,None],1,p);p=np.where(i<NB-4,0,p)
    m=(np.maximum.accumulate(p,1)+np.minimum.accumulate(p[:,::-1],1)[:,::-1])/2;o=[]
    for q in qs:
        j=np.clip((m>=q).argmax(1),1,N-1);a=m[np.arange(n),j-1];c=m[np.arange(n),j];o.append(j-1+np.clip((q-a)/np.maximum(c-a,1e-9),0,1))
    pm=m[np.arange(n),pk];w=o[2]-o[0] if len(qs)==3 else 0*pm
    return np.stack(o+[w+40*np.clip(.9-pm,0,1)],1)            # last column: uncertainty in samples, large when contact is never clearly made

_M=None
def _model():
    global _M
    if _M is None:_M=dict(np.load(pathlib.Path(__file__).with_name("model.npz"),allow_pickle=False))
    return _M
def _net(X,side):
    m=_model();o=0
    for a in range(3):
        Z=(X-m[f"{side}_{a}_mu"])/m[f"{side}_{a}_sd"]
        for j in range(3):
            Z=Z@m[f"{side}_{a}_W{j}"]+m[f"{side}_{a}_b{j}"]
            if j<2:Z=np.maximum(Z,0)
        o=o+1/(1+np.exp(-np.clip(Z[...,0],-40,40)))/3
    return o
def ring_period(y,n0=34):
    """ringing period (samples) from the free start: best sine per curve, median over curves where it stands out; NaN if rare"""
    W=y[:,:n0];t=np.arange(n0);best=np.full(len(W),np.inf);P=np.zeros(len(W));A=P.copy()
    for p in np.arange(5,10.01,.05):
        X=np.c_[np.ones(n0),t-t.mean(),np.sin(2*np.pi*t/p),np.cos(2*np.pi*t/p)];b=np.linalg.lstsq(X,W.T,rcond=None)[0];e=((W-(X@b).T)**2).sum(1);u=e<best;best[u]=e[u];P[u]=p;A[u]=np.hypot(b[2],b[3])[u]
    ok=(A>3*np.sqrt(best/n0))&(P>5.1)&(P<9.9);return float(np.median(P[ok])) if ok.sum()>=max(3,.02*len(y)) else np.nan
def detect(y,P=None,turn=None,side="approach",cut=None,chunk=1000):
    """y (curves, samples). P: ringing period in samples (None = estimate, NaN = none). turn: sample where the drive turns round (None = force peak)."""
    y=np.atleast_2d(np.asarray(y,float));n,N=y.shape;m=_model()
    if not 100<=N<=400:raise ValueError(f"{N} samples per curve; trained for 150-255. Resample first.")
    bad=~np.isfinite(y).all(1);y=np.where(bad[:,None],0,y);P=ring_period(y if side=="approach" else y[:,::-1]) if P is None else P;P=np.broadcast_to(np.asarray(P,float),(n,))
    if side=="retract":y=y[:,::-1]
    tu=None if turn is None else np.broadcast_to(np.asarray(turn,float),(n,));tu=tu if tu is None or side=="approach" else N-1-tu;O=[]
    for a in range(0,n,chunk):
        s=slice(a,a+chunk);t=None if tu is None else tu[s];X,pk=features(y[s],P[s],t);q=cdf_to_quant(_net(X,side),pk)
        O.append(q)
    O=np.concatenate(O);fl=(O[:,3]>(m[f"{side}_cut"] if cut is None else cut))|bad;why=np.where(bad,"bad values",np.where(O[:,3]>12,"very doubtful or no contact",np.where(fl,"doubtful","")))
    c,lo,hi=O[:,1],O[:,0],O[:,2]
    if side=="retract":c,lo,hi=N-1-c,N-1-hi,N-1-lo
    c=np.where(bad,np.nan,c);return dict(position=c,lo80=lo,hi80=hi,uncertainty=O[:,3],p_bad=1/(1+np.exp(-(m[f"{side}_pb"][0]+m[f"{side}_pb"][1]*np.log(np.maximum(O[:,3],.05))))),flag=fl,reason=why,ring_period=P)
def read(path,segment="Forward"):
    p=pathlib.Path(path)
    if p.suffix==".nhf":
        import h5py
        with h5py.File(p,"r") as f:
            m=f["measurement_0"];seg=m[{"Forward":"segment_0","Backward":"segment_1"}[segment]];N=m["dataset_0"].shape[0]
            c=float(m.attrs["spm_probe_calibration_deflection_sensitivity"])*float(m.attrs["spm_probe_calibration_spring_constant"])*1e9*5/32768
            return seg["dataset_5"][:].reshape(-1,N)*c,float(m["dataset_0"][:].argmin())
    if p.suffix==".npy":return np.load(p,allow_pickle=False),None
    if p.suffix==".npz":
        z=np.load(p,allow_pickle=False);return z["F" if "F" in z.files else z.files[0]],None
    return np.loadtxt(p,delimiter=","),None
def main():
    a=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter);a.add_argument("curves");a.add_argument("-o","--out",default="contact.csv");a.add_argument("--side",choices=("approach","retract"),default="approach")
    a.add_argument("--segment",default="Forward");a.add_argument("--ring",type=float,help="ringing period in samples (sample rate / resonance); default: estimated");a.add_argument("--turn",type=float,help="sample of closest approach; default: force peak");a.add_argument("--cut",type=float,help="flag curves whose uncertainty is above this many samples (default 1.8 approach, 1.7 retract)");g=a.parse_args()
    y,t=read(g.curves,g.segment);r=detect(y,P=g.ring,turn=t if g.turn is None else g.turn,side=g.side,cut=g.cut)
    with open(g.out,"w") as f:
        f.write("curve,contact,lo80,hi80,uncertainty,p_bad,flag,reason\n")
        for i in range(len(r["position"])):f.write(f"{i},{r['position'][i]:.2f},{r['lo80'][i]:.2f},{r['hi80'][i]:.2f},{r['uncertainty'][i]:.2f},{r['p_bad'][i]:.3f},{int(r['flag'][i])},{r['reason'][i]}\n")
    k=~r["flag"];print(f"{len(k)} curves, {g.side}: median contact {np.nanmedian(r['position'][k]) if k.any() else float('nan'):.2f}, flagged {100*(~k).mean():.1f} %, ringing period {r['ring_period'][0]:.2f} samples -> {g.out}")
if __name__=="__main__":main()
