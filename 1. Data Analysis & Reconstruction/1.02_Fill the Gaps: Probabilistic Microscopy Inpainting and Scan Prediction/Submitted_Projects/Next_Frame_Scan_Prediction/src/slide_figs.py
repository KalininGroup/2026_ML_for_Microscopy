"""Slide versions of the report figures: bare image panels and charts with text sized for a 1920x1080 slide. Same data and seeds as figures.py / fig_examples.py."""
from fig_examples import *; from figures import both, lab, NAME, COL
from PIL import Image
O=ROOT/"figures/slides"; O.mkdir(exist_ok=True); BG="#F7F8FA"; px=72/100
plt.rcParams.update({"font.size":24*px,"axes.titlesize":26*px,"axes.labelsize":24*px,"xtick.labelsize":24*px,"ytick.labelsize":24*px,"legend.fontsize":24*px,"figure.facecolor":BG,"axes.facecolor":BG,"savefig.facecolor":BG,"savefig.bbox":None,"lines.linewidth":3,"lines.markersize":9,"axes.labelcolor":"#4A5160","xtick.color":"#4A5160","ytick.color":"#4A5160"})
def panel(name,a,cmap="gray",lim=None,s=4):
    lo,hi=lim if lim is not None else np.nanpercentile(a,[.5,99.5]); cm=plt.get_cmap(cmap).copy(); cm.set_bad(C["blue"]); x=(cm(np.ma.masked_invalid((np.asarray(a,float)-lo)/(hi-lo)))[...,:3]*255).round().astype("uint8")
    Image.fromarray(x).resize((x.shape[1]*s,x.shape[0]*s),0).save(O/f"{name}.png",optimize=True)
def fig(w,h,*a,**k): return plt.subplots(*a,figsize=(w/100,h/100),**k)
def save(n): plt.savefig(O/f"{n}.png",dpi=200); plt.close()
def images_():
    for tag,s,q in (("cover","S4_0616",.4),("method","S5_NNN",.5)):   # the same two cases as figures 03 (row 1) and 05
        g,m,r,u=rec(key(s,q),"random_rows",.75); lim=np.percentile(g,[.5,99.5]); e=np.where(m,np.abs(g-r),0); top=np.percentile(np.r_[e[m],u[m]],99); c=compute_metrics(g,r,m,u); b=run_fill(BASELINES["biharmonic"],g,m); print(tag,s,f"missing {m.mean():.3f}",{k:round(float(c[k]),4) for k in("PSNR","SSIM")},"biharmonic",round(compute_metrics(g,b,m)["PSNR"],2))
        panel(tag+"_measured",np.where(m,np.nan,g),lim=lim); panel(tag+"_recon",r,lim=lim); panel(tag+"_std",u,"magma",(0,top)); panel(tag+"_truth",g,lim=lim); panel(tag+"_fill",b,lim=lim); panel(tag+"_error",e,"magma",(0,top))
    for n,s,q in (("data_sicm","S3_0609",.3),("data_neuron","E_2022",.1),("data_stem","STEM_RT",.2)): x=images()[key(s,q)].astype(float); panel(n,x[:116] if n=="data_stem" else x,lim=np.percentile(x,[.5,99.5]))   # STEM: top of the frame, where the Si cluster is
    k=key("S5_NNN",.2); g=images()[k].astype(float)
    for p,fr in (("random_rows",.5),("regular_rows",.75),("pixel_runs",.5),("lakes",None),("cut",.25)): m=bench_mask(k,g.shape,p,fr); print("mask",p,f"{m.mean():.2f}"); panel("mask_"+p,np.where(m,np.nan,g),lim=np.percentile(g,[.5,99.5]),s=2)
def accuracy_():
    d=both(); d=d[d.split=="test"]; order=[lab(p,np.nan if f is None else f) for p,f in BENCH][::-1]; ms=["linear","telea","biharmonic","unet_ens"]; g=d.pivot_table(index="mask",columns="method",values="PSNR").loc[order]; y=np.arange(len(g)); f_,a=fig(860,690,layout="constrained")
    a.hlines(y,g[ms].min(axis=1),g[ms].max(axis=1),color="#D9DDE4",lw=2.5,zorder=1)
    for m in ms: a.scatter(g[m],y,s=190 if m=="unet_ens" else 95,color=COL[m],edgecolor=BG,lw=1.5,label=NAME[m].replace("line interpolation","line interp."),zorder=3 if m=="unet_ens" else 2)
    a.set_yticks(y,order); a.tick_params(axis="y",length=0); a.grid(axis="y",visible=False); a.set_xlabel("PSNR on missing pixels (dB)"); a.set_ylim(-.7,len(y)-.3); f_.legend(*a.get_legend_handles_labels(),loc="outside upper center",ncol=4,handletextpad=.1,columnspacing=.9); save("accuracy")
def sparsification_():
    d=pd.read_csv(ROOT/"results/model_final.csv"); q=np.linspace(0,.95,20); f_,a=fig(800,500,layout="constrained")
    for s,c,l in (("stem_test",C["aqua"],"STEM"),("heldout",C["orange"],"new dataset"),("test",C["blue"],"SICM test")):
        m=np.array([json.loads(v) for v in d[d.split==s].sp_model]); v=(m/m[:,:1]).mean(0); a.plot(q,v,color=c,label=l); print("sparsification",s,"20% removed ->",round(v[4],3))
    f_.legend(*a.get_legend_handles_labels(),loc="outside upper center",ncol=3); v=(lambda m:(m/m[:,:1]).mean(0))(np.array([json.loads(v) for v in d[d.split=="test"].sp_model]))
    a.plot([.2],[v[4]],"o",color=C["blue"],ms=13,mec=BG,mew=2); a.axhline(1,color="#8A93A3",lw=1.5,ls=(0,(4,3))); a.text(.95,1.02,"random removal",color="#4A5160",ha="right")
    a.set(xlabel="share of least certain pixels removed",ylabel="remaining error",ylim=(0,1.13),xlim=(-.01,.96)); P=matplotlib.ticker.PercentFormatter(1,decimals=0); a.xaxis.set_major_formatter(P); a.yaxis.set_major_formatter(P); save("sparsification")
def budget_():
    d=pd.read_csv(ROOT/"results/budget.csv"); d=d[d.method=="unet"]; P=[("pixel_runs","pixel runs",C["aqua"]),("regular_rows","regular lines",C["blue"]),("random_cols","random columns",C["yellow"]),("random_rows","random lines",C["orange"])]; f_,ax=fig(1664,560,1,2,sharey=True,layout="constrained")
    for a,s,t in zip(ax,("test","heldout"),("SICM test scenes","New dataset (2022 neurons)")):
        for p,l,c in P: q=d[(d.split==s)&(d.pattern==p)].groupby("measured").SSIM.mean(); q=q[q.index<=.5]; a.plot(q.index,q.values,"-o",color=c,label=l,mec=BG,mew=1.5,ms=11)
        for v in (.9,.95): a.axhline(v,color="#8A93A3",lw=1.5,ls=(0,(4,3)),zorder=1)
        a.set_title(t,pad=14); a.set_xlabel("share of the scan measured"); a.set_xticks([.1,.2,.25,1/3,.5]); a.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1,decimals=0)); a.grid(axis="x",visible=False)
    ax[0].set_ylabel("SSIM on missing pixels"); f_.legend(*ax[0].get_legend_handles_labels(),loc="outside upper center",ncol=4); ax[0].set_ylim(.85,1.0); ax[0].set_yticks([.85,.9,.95,1.0],["0.85","0.90","0.95","1.00"]); save("budget")
def rows_():
    z=np.load(ROOT/"results/next_frame_test_rows.npz"); g=f[(f.seq=="S5_NNN")&f.use]; t=40; a1=images()[g.key.iloc[t]].astype(float); K={n:z[[q for q in z.files if q.startswith(f"S5_NNN_0.2_{n}_")][0]] for n in("uniform","adaptive")}
    for n,k in K.items(): print(n,"lines",int(k[t].sum()),"of",k.shape[1]); panel("next_"+n,np.where(k[t][:,None],a1,np.nan),lim=np.percentile(a1,[.5,99.5]))
    f_,a=fig(584,400,layout="constrained"); a.imshow(K["adaptive"].T,aspect="auto",cmap=matplotlib.colors.ListedColormap(["#14171F","#7DB8F7"]),interpolation="nearest"); a.grid(False); a.set(xlabel="frame",ylabel="scan line"); a.set_yticks([0,100,199],["1","100","200"]); f_.patch.set_facecolor("#14171F"); a.set_facecolor("#14171F")
    a.tick_params(colors="#C3CAD6"); a.xaxis.label.set_color("#C3CAD6"); a.yaxis.label.set_color("#C3CAD6"); [s.set_color("#4A5160") for s in a.spines.values()]; plt.savefig(O/"next_map.png",dpi=200,facecolor="#14171F"); plt.close()
def lattice_():
    seq="STEM_RB"; g,m,r,u=rec(key(seq,0),"random_rows",.75); P,_=lattice_peaks(np.mean([fft_mag(images()[q].astype(float)) for q in f[f.seq==seq].key],0)); mu=g[~m].mean(); h=len(g)//2; w=np.s_[h-32:h+33,h-32:h+33]; G=fft_mag(np.where(m,g-mu,0)); lf=(0,np.percentile(G[w],99.5))
    for n,a in (("truth",g),("unet",r),("constrained",np.where(m,r+.25*lattice_of(r),r))):   # constrained: the periodic constraint now applied by reconstruct() (beta 0.25, src/stem_periodic.py)
        f_=plt.figure(figsize=(4,4)); ax=f_.add_axes([0,0,1,1]); ax.imshow(fft_mag(np.where(m,a-mu,0))[w],cmap="magma",vmin=lf[0],vmax=lf[1],interpolation="nearest"); ax.axis("off"); ax.scatter([p[1]-h+32 for p in P],[p[0]-h+32 for p in P],s=330,facecolor="none",edgecolor="#4FE0BE",lw=2.2); plt.savefig(O/f"lattice_{n}.png",dpi=200); plt.close()
def samples_():   # learned SICM sampler: the example of figure 10 (first S5 test image, random lines, 50 % missing), cropped on the cell
    z=np.load(ROOT/"results/plausibility_es_figdata.npz"); c=np.s_[55:127,60:156]; lim=np.percentile(z["g"][c],[.5,99.5])
    for n,a in (("truth",z["g"]),("mean",z["r"]),("sample1",z["S"][0]),("sample2",z["S"][1])): panel("samples_"+n,a[c],lim=lim,s=4)
if __name__=="__main__":
    for n in sys.argv[1:] or ["images_","accuracy_","sparsification_","budget_","rows_","lattice_","samples_"]: globals()[n]()
