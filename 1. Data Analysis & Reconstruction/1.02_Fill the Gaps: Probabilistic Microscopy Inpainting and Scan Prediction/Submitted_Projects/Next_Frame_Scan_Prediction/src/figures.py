"""All result figures from the saved CSVs. usage: figures.py [names...]"""
from core import *; from style import *; import json
F=ROOT/"figures"; NAME=dict(linear="line interpolation",cubic="cubic lines",biharmonic="biharmonic",telea="Telea",navier_stokes="Navier–Stokes",fourier_pocs="Fourier (periodic)",unet_ens="U-Net (ours)",unet="U-Net (ours)")
COL=dict(unet_ens=C["blue"],unet=C["blue"],biharmonic=C["orange"],telea=C["aqua"],linear=C["yellow"],fourier_pocs=C["violet"],navier_stokes=C["magenta"],cubic=C["green"])
SP=dict(test="SICM test (unseen scenes)",heldout="Held-out dataset (2022 neurons)",stem_test="STEM test (unseen field of view)",val="SICM validation",stem_val="STEM validation")
lab=lambda p,f: p.replace("_"," ")+("" if pd.isna(f) else f" {f:.0%}")
def both():
    d=pd.concat([pd.read_csv(ROOT/"results/baselines.csv"),pd.read_csv(ROOT/"results/model_final.csv")]); d["mask"]=[lab(p,f) for p,f in zip(d.pattern,d.nominal)]; return d
def accuracy():
    d=both(); order=[lab(p,np.nan if f is None else f) for p,f in BENCH][::-1]; fig,ax=plt.subplots(1,3,figsize=(15,6.2),sharey=True)
    for a,s in zip(ax,("test","heldout","stem_test")):
        g=d[d.split==s].pivot_table(index="mask",columns="method",values="PSNR").loc[order]; y=np.arange(len(g)); ms=["linear","telea","fourier_pocs","biharmonic","unet_ens"] if s=="stem_test" else ["linear","telea","biharmonic","unet_ens"]
        a.hlines(y,g[ms].min(axis=1),g[ms].max(axis=1),color=C["grid"],lw=1.5,zorder=1)
        for m in ms: a.scatter(g[m],y,s=58 if m=="unet_ens" else 38,color=COL[m],edgecolor="white",lw=1.2,label=NAME[m],zorder=3 if m=="unet_ens" else 2)
        a.set_yticks(y,order); a.set_title(SP[s]); a.set_xlabel("PSNR on missing pixels (dB), higher is better")
    h,l=ax[2].get_legend_handles_labels(); fig.legend(h,l,loc="upper center",ncol=5,bbox_to_anchor=(.5,1.03)); plt.tight_layout(rect=(0,0,1,.98)); plt.savefig(F/"02_accuracy_by_mask.png"); plt.close()
def calibration():
    d=pd.read_csv(ROOT/"results/model_final.csv"); cal=json.load(open(ROOT/"results/calibration.json")); L=np.array(cal["SICM"]["levels"]); S=[("test",C["blue"]),("heldout",C["orange"]),("stem_test",C["aqua"])]; fig,ax=plt.subplots(1,3,figsize=(15,4.6))
    for a,k,t in ((ax[0],"gcov_","Gaussian intervals, one scale factor"),(ax[1],"cov_","Intervals with validation quantiles")):
        a.plot([0,1],[0,1],color=C["ink2"],lw=1,ls=(0,(4,3)))
        for s,c in S: a.plot(L,[d[d.split==s][f"{k}{l:g}"].mean() for l in L],"-o",color=c,ms=5,label=SP[s])
        a.set(xlabel="expected coverage",ylabel="observed coverage",title=t,xlim=(0,1),ylim=(0,1)); a.legend(loc="upper left",fontsize=8.5)
    q=np.linspace(0,.95,20)
    for s,c in S:
        g=d[d.split==s]; m=np.array([json.loads(v) for v in g.sp_model]); o=np.array([json.loads(v) for v in g.sp_oracle]); n=m[:,:1]
        ax[2].plot(q,(m/n).mean(0),color=c,label=SP[s]); ax[2].plot(q,(o/n).mean(0),color=c,lw=1,ls=(0,(2,2)))
    ax[2].axhline(1,color=C["ink2"],lw=1,ls=(0,(4,3))); ax[2].text(.02,1.02,"random removal",fontsize=8,color=C["ink2"]); ax[2].set(xlabel="fraction of most uncertain pixels removed",ylabel="remaining RMSE (relative)",title="Sparsification (dotted = perfect ranking)",ylim=(0,1.12))
    plt.tight_layout(); plt.savefig(F/"04_calibration_sparsification.png"); plt.close()
def budget():
    d=pd.read_csv(ROOT/"results/budget.csv"); P=[("regular_rows","regular lines",C["blue"]),("random_rows","random lines",C["orange"]),("pixel_runs","pixel runs",C["aqua"]),("random_cols","random columns",C["yellow"])]; fig,ax=plt.subplots(2,3,figsize=(15,8),sharex=True)
    for j,s in enumerate(("test","heldout","stem_test")):
        g=d[d.split==s]; bb="telea" if s=="stem_test" else "biharmonic"
        for i,m in enumerate(("SSIM","PSNR")):
            a=ax[i,j]
            for p,l,c in P:
                for me,ls,lw in (("unet","-",2),(bb,(0,(2,2)),1.2)): q=g[(g.pattern==p)&(g.method==me)].groupby("measured")[m].mean(); a.plot(q.index,q.values,color=c,ls=ls,lw=lw,marker="o" if me=="unet" else None,ms=4.5,label=l if me=="unet" else None)
            a.set_ylabel(f"{m} on missing pixels"); a.set_title(f"{SP[s]}\nsolid = U-Net, dotted = {NAME[bb]}" if i==0 else ""); 
            if i==0 and s!="stem_test": a.axhline(.9,color=C["ink2"],lw=.8); a.text(.5,.9015,"target SSIM 0.90",fontsize=8,color=C["ink2"],va="bottom")
            if i==1: a.set_xlabel("fraction of the scan measured"); a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=0))
    ax[0,0].legend(loc="center right"); plt.tight_layout(); plt.savefig(F/"06_budget_curves.png"); plt.close()
    R=[]
    for (s,p,me),g in d.groupby(["split","pattern","method"]):
        for tgt in (.9,.95):
            q=g.groupby("measured").SSIM.mean().sort_index(); x,y=q.index.values,q.values; ok=np.flatnonzero(y>=tgt); R.append(dict(split=s,pattern=p,method=me,target_SSIM=tgt,min_measured=x[ok[0]] if len(ok) else np.nan))
    r=pd.DataFrame(R); r.to_csv(ROOT/"results/min_budget.csv",index=False); print(r.pivot_table(index=["split","target_SSIM","pattern"],columns="method",values="min_measured",dropna=False).dropna(how="all").to_string())
def next_frame():
    d=pd.concat([pd.read_csv(p) for p in [ROOT/"results/next_frame_test.csv"]]); d=d[d.t>0]; S=[("adaptive","uncertainty-guided (ours)",C["blue"]),("uniform","regular lines",C["orange"]),("random","random lines",C["aqua"]),("adaptive+prev","guided + previous frame as input",C["violet"]),("oracle","same rule, true next frame",C["ink2"])]
    fig,ax=plt.subplots(1,3,figsize=(15,4.4))
    for a,q in zip(ax[:2],sorted(d.seq.unique())):
        for s,l,c in S:
            g=d[(d.seq==q)&(d.strategy==s)].groupby("budget").interior_PSNR.mean(); a.plot(g.index,g.values,marker="o",color=c,label=l,lw=2 if s!="oracle" else 1.2,ls="-" if s!="oracle" else (0,(3,2)),ms=6 if s!="oracle" else 4)
        a.set(title=f"Sequence {q}",xlabel="lines measured per frame",ylabel="PSNR of the frame without 4 border rows (dB)"); a.set_xticks([.1,.2,.3]); a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=0)); 
    ax[0].legend(fontsize=8.5); b=sorted(d.budget.unique())[1]
    g=d[(d.budget==b)].groupby(["seq","strategy","t"]).interior_PSNR.mean().unstack("strategy"); 
    for q,c in zip(sorted(d.seq.unique()),(C["yellow"],C["green"])): v=(g.loc[q].adaptive-g.loc[q].uniform); ax[2].plot(v.index,v.values,color=c,lw=1.5,label=f"{q}: mean {v.mean():+.2f} dB, better in {np.mean(v>0):.0%} of frames")
    ax[2].axhline(0,color=C["ink2"],lw=1); ax[2].set(title=f"Gain over regular lines, {b:.0%} budget",xlabel="frame index",ylabel="ΔPSNR (dB)"); ax[2].legend(fontsize=8.5); plt.tight_layout(); plt.savefig(F/"07_next_frame_gain.png"); plt.close()
if __name__=="__main__":
    for n in sys.argv[1:] or ["accuracy","calibration","budget","next_frame"]: globals()[n]()
