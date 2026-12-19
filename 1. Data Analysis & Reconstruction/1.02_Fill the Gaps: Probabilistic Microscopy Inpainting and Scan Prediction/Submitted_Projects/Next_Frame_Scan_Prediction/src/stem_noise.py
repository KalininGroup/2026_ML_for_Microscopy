"""How much of the STEM signal is predictable? Reference 'oracle': average of the registered neighbouring TRUE frames
(t-2,t-1,t+1,t+2), which sees the hidden region in other frames. Not a usable method, only a noise reference."""
from core import *; from skimage.registration import phase_cross_correlation as pcc; from scipy.ndimage import shift, gaussian_filter
f=frames(); R=[]
for seq,g in eval_subset("stem_test",6).groupby("seq"):
    allk=f[f.seq==seq].set_index("order").key
    for r in g.itertuples():
        x=images()[r.key].astype(float); N=[]
        for d in (-2,-1,1,2):
            if r.order+d in allk.index:
                y=images()[allk[r.order+d]].astype(float); s=pcc(gaussian_filter(x,2),gaussian_filter(y,2),upsample_factor=10)[0]; N.append(shift(y,s,order=1,mode="nearest"))
        a=np.mean(N,0)
        for p,fr in BENCH:
            m=bench_mask(r.key,x.shape,p,fr)
            for nm,q in (("neighbour_mean",a),("neighbour_mean_smooth",gaussian_filter(a,1.))):
                c=np.polyfit(q[~m],x[~m],1); R.append(dict(method=nm,key=r.key,pattern=p,**compute_metrics(x,np.where(m,np.polyval(c,q),x),m)))
d=pd.DataFrame(R); d.to_csv(ROOT/"results/stem_noise_reference.csv",index=False); print(d.groupby("method")[["PSNR","SSIM","Pearson"]].mean().round(3))
