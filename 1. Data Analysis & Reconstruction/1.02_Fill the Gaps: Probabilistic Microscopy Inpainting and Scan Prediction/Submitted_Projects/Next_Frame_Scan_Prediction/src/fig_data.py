from core import *; from style import *
K=[("SICM train","S3_0609",.5),("SICM train (dense)","S6_dense",.6),("SICM test","S4_0616",.4),("SICM test","S5_NNN",.5),("Held-out dataset","E_2022",.1),("STEM graphene","STEM_RT",.2)]
P=[("random_rows",.5),("regular_rows",.75),("pixel_runs",.5),("lakes",None),("cut",.25)]
f=frames(); fig,ax=plt.subplots(len(K),len(P)+1,figsize=(15,14))
for r,(t,s,q) in enumerate(K):
    g=f[(f.seq==s)&f.use]; k=g.key.iloc[int(q*(len(g)-1))]; a=images()[k].astype(float); lim=np.percentile(a,[.5,99.5])
    im(ax[r,0],a,f"{t}\n{s}, {a.shape[0]}×{a.shape[1]} px",lim=lim)
    for c,(p,v) in enumerate(P):
        m=bench_mask(k,a.shape,p,v); im(ax[r,c+1],np.where(m,np.nan,a),f"{p}\n{m.mean():.0%} missing",lim=lim)
plt.subplots_adjust(hspace=.32,wspace=.12); fig.suptitle("Datasets and official masks (blue = missing)",x=.13,ha="left",y=.915,weight="bold"); plt.savefig(ROOT/"figures/01_datasets_and_masks.png",dpi=110)
