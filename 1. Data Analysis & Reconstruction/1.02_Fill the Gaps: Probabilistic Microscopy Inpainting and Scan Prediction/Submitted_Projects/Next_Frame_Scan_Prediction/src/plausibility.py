"""Phase 6. STEM: are the graphene lattice peaks kept in the FILLED pixels?  SPM: texture statistics.
'sample' = mean + calibrated std x unit noise, whose spatial correlation is measured on VALIDATION residuals."""
from model import *; from style import *; import json
from scipy.ndimage import gaussian_filter
def fft_mag(a):
    w=np.outer(np.hanning(a.shape[0]),np.hanning(a.shape[1])); return np.abs(np.fft.fftshift(np.fft.fft2((a-a.mean())*w)))
def lattice_peaks(ref,n=6):
    """Strongest peaks in the first graphene ring (period 11-16 px), from a temporal average of the true frames."""
    H,W=ref.shape; y,x=np.indices((H,W)); fr=np.hypot((y-H//2)/H,(x-W//2)/W); ring=(fr>1/16)&(fr<1/11); F=np.where(ring,ref,0).copy(); P=[]
    for _ in range(n):
        i=np.unravel_index(F.argmax(),F.shape); P.append(i); F[max(0,i[0]-4):i[0]+5,max(0,i[1]-4):i[1]+5]=0
    return P,ring
def noise_kernel(models,split,mod):
    """Autocorrelation length (gaussian sigma) of normalised residuals on validation scenes."""
    c=[]
    for k in eval_subset(split,4).key:
        g=images()[k].astype(float); m=bench_mask(k,g.shape,"lakes",None); r,a,e=predict(models,np.where(m,0,g),m,mod)
        z=np.where(m,(g-r)/np.maximum(np.sqrt(a**2+e**2),1e-9),0).clip(-4,4); ok=m[:,1:]&m[:,:-1]; c.append((z[:,1:]*z[:,:-1])[ok].mean()/(z[m]**2).mean())
    rho=float(np.clip(np.mean(c),0,.98)); sig=0. if rho<.02 else float(np.sqrt(-1/(4*np.log(rho)))); return rho,sig
def unit_noise(sh,sig,rng):
    n=rng.standard_normal(sh); n=gaussian_filter(n,sig) if sig>0 else n; return n/n.std()
if __name__=="__main__":
    M=json.load(open(ROOT/"models/final.json")); models={k:[load(n) for n in v] for k,v in M.items()}; cal=json.load(open(ROOT/"results/calibration.json")); rng=np.random.default_rng(0); R=[]; show={}
    nk={"SICM":noise_kernel(models["SICM"],"val",0),"STEM":noise_kernel(models["STEM"],"stem_val",1)}; print("residual lag-1 correlation, sigma",nk)
    for split in ("stem_test","test"):
        mod="STEM" if split=="stem_test" else "SICM"
        for seq,gg in eval_subset(split,6).groupby("seq"):
            if mod=="STEM": allf=frames()[(frames().seq==seq)].key; P,ring=lattice_peaks(np.mean([fft_mag(images()[k].astype(float)) for k in allf],0))
            for k in gg.key:
                g=images()[k].astype(float); 
                for p,f in [("random_rows",.5),("random_rows",.75),("pixel_runs",.75),("lakes",None)]:
                    m=bench_mask(k,g.shape,p,f); x=np.where(m,0,g); rec={n:run_fill(BASELINES[n],g,m) for n in ("biharmonic","telea","fourier_pocs")}
                    r,a,e=predict(models[mod],x,m,mod=="STEM"); s=apply_cal(np.sqrt(a**2+e**2),g[~m],m,cal[mod],"nll_scale"); rec["unet mean"]=r
                    lo,hi=x[~m].min(),x[~m].max(); rec["unet sample"]=np.where(m,np.clip(r+s*unit_noise(g.shape,nk[mod][1],rng),lo,hi),g)
                    for n,q in rec.items():
                        row=dict(split=split,seq=seq,key=k,pattern=p,nominal=f,method=n,**compute_metrics(g,q,m))
                        if mod=="STEM":       # only the filled pixels carry information about the method: zero the rest
                            mu=g[~m].mean(); G,Q=fft_mag(np.where(m,g-mu,0)),fft_mag(np.where(m,q-mu,0)); pk=lambda A,i:A[i[0]-1:i[0]+2,i[1]-1:i[1]+2].max()
                            row["peak_amp_ratio"]=float(np.mean([pk(Q,i)/pk(G,i) for i in P])); bg=lambda A:np.median(A[ring]); row["peak_to_bg"]=float(np.mean([pk(Q,i) for i in P])/bg(Q)); row["peak_to_bg_truth"]=float(np.mean([pk(G,i) for i in P])/bg(G))
                        R.append(row)
                    show[(seq,k,p,f)]=(g,m,rec)
    d=pd.DataFrame(R); d.to_csv(ROOT/"results/plausibility.csv",index=False); cols=["PSNR","SSIM","Pearson","gradient_Pearson","distribution_distance","spectrum_error","peak_amp_ratio","peak_to_bg","peak_to_bg_truth"]
    print(d.groupby(["split","method"])[cols].mean().round(4).to_string()); print(d[d.split=="stem_test"].groupby(["pattern","nominal","method"],dropna=False)[["peak_amp_ratio","peak_to_bg","peak_to_bg_truth"]].mean().round(3).to_string())
    np.save(ROOT/"results/tmp_show.npy",np.array([show],dtype=object),allow_pickle=True)
