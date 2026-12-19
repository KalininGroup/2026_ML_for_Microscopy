"""Qualitative figures (needs the models). 03 reconstructions+uncertainty, 07b chosen lines, 08 STEM lattice, 09 SPM texture."""
from model import *; from style import *; import json
from plausibility import fft_mag, lattice_peaks, noise_kernel, unit_noise
M=json.load(open(ROOT/"models/final.json")); models={k:[load(n) for n in v] for k,v in M.items()}; cal=json.load(open(ROOT/"results/calibration.json")); f=frames(); FG=ROOT/"figures"
def key(seq,q): g=f[(f.seq==seq)&f.use]; return g.key.iloc[int(q*(len(g)-1))]
def rec(k,p,fr):
    g=images()[k].astype(float); m=bench_mask(k,g.shape,p,fr); st="STEM" if k.startswith("STEM") else "SICM"; r,a,e=predict(models[st],np.where(m,0,g),m,st=="STEM"); return g,m,r,apply_cal(np.sqrt(a**2+e**2),g[~m],m,cal[st])
def examples():
    K=[("S4_0616",.4,"random_rows",.75),("S5_NNN",.5,"pixel_runs",.75),("S5_NNN",.8,"lakes",None),("E_2022",.1,"regular_rows",.75),("E_2022",.6,"lakes",None),("STEM_RT",.2,"random_rows",.5)]
    fig,ax=plt.subplots(len(K),6,figsize=(17,2.75*len(K)))
    for i,(s,q,p,fr) in enumerate(K):
        k=key(s,q); g,m,r,u=rec(k,p,fr); bn="telea" if s.startswith("STEM") else "biharmonic"; b=run_fill(BASELINES[bn],g,m); lim=np.percentile(g,[.5,99.5]); e=np.where(m,np.abs(g-r),0); top=np.percentile(np.r_[e[m],u[m]],99); c,cb=compute_metrics(g,r,m,u),compute_metrics(g,b,m)
        im(ax[i,0],np.where(m,np.nan,g),f"{s}\n{p.replace('_',' ')}, {m.mean():.0%} missing",lim=lim); im(ax[i,1],b,f"{bn}\n{cb['PSNR']:.1f} dB, SSIM {cb['SSIM']:.3f}",lim=lim); im(ax[i,2],r,f"U-Net (ours)\n{c['PSNR']:.1f} dB, SSIM {c['SSIM']:.3f}",lim=lim); im(ax[i,3],g,"truth\n",lim=lim); im(ax[i,4],e,"true |error|\n",cmap="magma",lim=(0,top)); im(ax[i,5],u,f"predicted std\ncorr. with error {c['uncertainty_vs_error_Pearson']:.2f}",cmap="magma",lim=(0,top))
    plt.tight_layout(); plt.savefig(FG/"03_reconstructions_and_uncertainty.png",dpi=120); plt.close()
def lines():
    z=np.load(ROOT/"results/next_frame_test_rows.npz"); g=f[(f.seq=="S5_NNN")&f.use]; t=40; b="0.2"; fig,ax=plt.subplots(1,4,figsize=(17,3.4)); a0,a1=[images()[g.key.iloc[i]].astype(float) for i in (t-1,t)]
    im(ax[0],a0,f"true frame t (S5, #{t-1})"); 
    for a,s,n in zip(ax[1:3],("uniform","adaptive"),("regular lines","uncertainty-guided lines")): k=z[f"S5_NNN_{b}_{s}_{0}_0"] if f"S5_NNN_{b}_{s}_{0}_0" in z.files else z[[q for q in z.files if q.startswith(f"S5_NNN_{b}_{s}")][0]]; im(a,np.where(k[t][:,None],a1,np.nan),f"frame t+1: {n}\n{k[t].sum()} of {k.shape[1]} lines measured (blue = skipped)",lim=np.percentile(a1,[.5,99.5]))
    k=z[[q for q in z.files if q.startswith(f"S5_NNN_{b}_adaptive")][0]]; h=ax[3].imshow(k.T,aspect="auto",cmap=matplotlib.colors.ListedColormap(["#ffffff",C["blue"]]),interpolation="nearest"); ax[3].set(title="measured rows (blue) over the sequence",xlabel="frame",ylabel="row"); ax[3].grid(False); plt.tight_layout(); plt.savefig(FG/"07b_next_frame_lines.png"); plt.close()
def lattice():
    seq="STEM_RB"; k=key(seq,0); g,m,r,u=rec(k,"random_rows",.75); s0=cal["STEM"]["nll_scale"]/cal["STEM"]["scale"]; rng=np.random.default_rng(0); rho,sig=noise_kernel(models["STEM"],"stem_val",1)
    R=[("truth",g),("Telea",run_fill(BASELINES["telea"],g,m)),("Fourier (periodic)",run_fill(BASELINES["fourier_pocs"],g,m)),("U-Net mean",r),("U-Net sample",np.where(m,np.clip(r+u*s0*unit_noise(g.shape,sig,rng),g[~m].min(),g[~m].max()),g))]
    P,_=lattice_peaks(np.mean([fft_mag(images()[q].astype(float)) for q in f[f.seq==seq].key],0)); fig,ax=plt.subplots(2,5,figsize=(16,6.6)); lim=np.percentile(g,[.5,99.8]); z=np.s_[0:110,0:110]; mu=g[~m].mean(); h=len(g)//2; w=np.s_[h-32:h+33,h-32:h+33]; G=fft_mag(np.where(m,g-mu,0)); lf=(0,np.percentile(G[w],99.5))
    for i,(n,a) in enumerate(R):
        im(ax[0,i],a[z],f"{n}\n(110 px zoom, 75 % of lines missing)" if i==0 else n+"\n",lim=lim); im(ax[1,i],fft_mag(np.where(m,a-mu,0))[w],"FFT of the filled pixels" if i==0 else "",cmap="magma",lim=lf); ax[1,i].scatter([p[1]-h+32 for p in P],[p[0]-h+32 for p in P],s=90,facecolor="none",edgecolor=C["aqua"],lw=1.2)
    plt.tight_layout(); plt.savefig(FG/"08_stem_lattice.png"); plt.close()
def texture():
    from evaluate import _radial_psd
    fig,ax=plt.subplots(1,3,figsize=(16,4.4)); rng=np.random.default_rng(0); rho,sig=noise_kernel(models["SICM"],"val",0); s0=cal["SICM"]["nll_scale"]/cal["SICM"]["scale"]; A={n:[] for n in("truth","biharmonic","U-Net mean","U-Net sample")}; H={n:[] for n in A}
    for k in eval_subset("test",6).key:
        g,m,r,u=rec(k,"random_rows",.75); lo,hi=g[~m].min(),g[~m].max(); d=dict(zip(A,(g,run_fill(BASELINES["biharmonic"],g,m),r,np.where(m,np.clip(r+u*s0*unit_noise(g.shape,sig,rng),lo,hi),g))))
        for n,a in d.items(): A[n].append(np.log10(_radial_psd((a-g.mean())/g.std())+1e-12)); H[n].append((a[m]-g.min())/np.ptp(g))
    cs=dict(zip(A,(C["ink"],C["orange"],C["blue"],C["aqua"])))
    for n in A: q=np.mean(A[n],0); ax[0].plot(np.arange(1,len(q)+1)/200,q,color=cs[n],label=n,lw=1.8); ax[1].hist(np.concatenate(H[n]),bins=80,histtype="step",color=cs[n],label=n,density=True,lw=1.5); ax[2].plot(np.arange(1,len(q)+1)/200,q-np.mean(A["truth"],0),color=cs[n],lw=1.8,label=n)
    ax[0].set(title="Radial power spectrum (SICM test, 75 % of lines missing)",xlabel="spatial frequency (1/px)",ylabel="log10 power"); ax[1].set(title="Height histogram of filled pixels",xlabel="height / range",ylabel="density",yscale="log"); ax[2].set(title="Spectrum relative to truth",xlabel="spatial frequency (1/px)",ylabel="Δ log10 power"); ax[0].legend(); plt.tight_layout(); plt.savefig(FG/"09_spm_texture.png"); plt.close()
def method():
    """05: method diagram built from a real test frame."""
    g,m,r,u=rec(key("S5_NNN",.5),"random_rows",.75); b=run_fill(BASELINES["biharmonic"],g,m); lim=np.percentile(g,[.5,99.5]); fig=plt.figure(figsize=(16,4.3))
    P=[(.01,np.where(m,np.nan,g),"1. Measure some lines\n(blue = skipped)","gray",lim),(.215,b,"2. Biharmonic fill\n(classical start)","gray",lim),(.60,r,"4. Reconstruction\n(measured pixels unchanged)","gray",lim),(.81,u,"5. Uncertainty per pixel\n(calibrated)","magma",(0,np.percentile(u[m],99)))]
    for x,a,t,c,l in P: im(fig.add_axes([x,.22,.175,.6]),a,t,cmap=c,lim=l)
    o=fig.add_axes([0,0,1,1]); o.axis("off"); o.set(xlim=(0,1),ylim=(0,1)); o.patch.set_alpha(0); from matplotlib.patches import FancyBboxPatch
    o.add_patch(FancyBboxPatch((.43,.38),.125,.27,boxstyle="round,pad=.008",fc=C["blue"],ec="none")); o.text(.4925,.515,"3. U-Net\npredicts a correction\nand its uncertainty",color="white",ha="center",va="center",weight="bold",fontsize=10)
    ar=dict(arrowstyle="-|>",color=C["ink2"],lw=1.6)
    for x0,x1 in ((.187,.213),(.392,.42),(.565,.598)): o.annotate("",(x1,.515),(x0,.515),arrowprops=ar)
    o.plot([.8975,.8975,.0975],[.2,.1,.1],color=C["blue"],lw=1.8,solid_capstyle="butt"); o.annotate("",(.0975,.21),(.0975,.095),arrowprops=dict(ar,color=C["blue"],lw=1.8)); o.text(.5,.125,"6. The uncertainty chooses the lines of the next frame",ha="center",weight="bold",color=C["ink"])
    plt.savefig(FG/"05_method.png"); plt.close()
if __name__=="__main__":
    for n in sys.argv[1:] or ["examples","lines","lattice","texture","method"]: globals()[n]()
