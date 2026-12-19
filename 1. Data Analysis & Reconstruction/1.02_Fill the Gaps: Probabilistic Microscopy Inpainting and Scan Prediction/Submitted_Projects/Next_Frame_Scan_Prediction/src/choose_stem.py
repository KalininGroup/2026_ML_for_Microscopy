"""STEM models compared on one region. usage: choose_stem.py split models(comma) outname
split=stem_val: applies the rule written in PROGRESS.md (17 Dec). split=stem_test: report only, run once after the choice.
PSNR/SSIM: 17 masks, as is (+ simulated clusters on validation). Lattice amplitude: same definition and 4 masks as plausibility.py."""
from model import *; from bench import bench_frames; from plausibility import fft_mag, lattice_peaks
split,names,out=sys.argv[1],sys.argv[2].split(","),sys.argv[3]; nets={n:load(n) for n in names}; R=[]; fr=bench_frames(); fr=fr[fr.split==split]; PK={}
for s in fr.seq.unique(): PK[s]=lattice_peaks(np.mean([fft_mag(images()[k].astype(float)) for k in frames()[frames().seq==s].key],0))[0]
for r in fr.itertuples():
    g0=images()[r.key].astype(float)
    for p,f in BENCH:
        for ver in (["as is","simulated clusters"] if split=="stem_val" else ["as is"]):
            g=g0 if ver=="as is" else contaminate(g0,np.random.default_rng(zlib.crc32((r.key+p+str(f)).encode()))); m=bench_mask(r.key,g.shape,p,f); x=np.where(m,0,g); pr=prepare(x,m); pr=(*pr,lattice_in(x,m,pr[0]*pr[3]+pr[2],pr[3]))
            for n,net in nets.items():
                q,a,e=predict([net],x,m,1,pre=pr); row=dict(split=split,seq=r.seq,key=r.key,version=ver,pattern=p,nominal=f,method=n,**compute_metrics(g,q,m,np.sqrt(a**2+e**2)))
                if ver=="as is" and (p,f) in [("random_rows",.5),("random_rows",.75),("pixel_runs",.75),("lakes",None)]:
                    mu=g[~m].mean(); G,Q=fft_mag(np.where(m,g-mu,0)),fft_mag(np.where(m,q-mu,0)); pk=lambda A,i:A[i[0]-1:i[0]+2,i[1]-1:i[1]+2].max(); row["peak_amp_ratio"]=float(np.mean([pk(Q,i)/pk(G,i) for i in PK[r.seq]]))
                R.append(row)
d=pd.DataFrame(R); d.to_csv(ROOT/f"results/{out}.csv",index=False); C=["PSNR","SSIM","Pearson","spectrum_error","coverage_90","peak_amp_ratio"]
T=d.groupby(["version","method"])[C].mean(); print(T.round(4).to_string()); print(d.groupby(["seq","method"])[C].mean().round(4).to_string())
for n in names[1:]:
    for v,g in d.groupby("version"):
        P=g.pivot_table(index=["key","pattern","nominal"],columns="method",values="PSNR",dropna=False).dropna(how="all"); z=P[n]-P[names[0]]; print(f"{n} - {names[0]} ({v}): {z.mean():+.3f} dB, better in {100*(z>0).mean():.0f} % of {len(z)}")
if split=="stem_val":
    ref=names[0]; A=lambda n:abs(T.loc[("as is",n),"peak_amp_ratio"]-1); ok=[]
    for n in names[1:]:
        dP=[T.loc[(v,n),"PSNR"]-T.loc[(v,ref),"PSNR"] for v in ("as is","simulated clusters")]; dS=[T.loc[(v,n),"SSIM"]-T.loc[(v,ref),"SSIM"] for v in ("as is","simulated clusters")]
        e=min(dP)>=-.05 and min(dS)>=-.001; gain=A(ref)-A(n)>=.05 or min(dP)>=.05; print(n,"dPSNR",np.round(dP,3),"dSSIM",np.round(dS,4),"amplitude gap",round(A(ref),3),"->",round(A(n),3),"| eligible",e,"| improves",gain); ok+=[n] if e and gain else []
    print("CHOICE:",min(ok,key=A) if ok else ref)
