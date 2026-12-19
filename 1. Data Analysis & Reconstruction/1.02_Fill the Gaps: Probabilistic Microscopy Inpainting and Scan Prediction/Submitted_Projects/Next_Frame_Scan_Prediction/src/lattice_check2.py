"""VALIDATION only: who knows the lattice better, stem_v3 or the Fourier lattice estimate? Reference = lattice band of the mean of the
neighbouring TRUE frames (registered, t+-1, t+-2), so the shot noise of the target frame is not in the reference."""
from model import *; from skimage.registration import phase_cross_correlation as pcc; from scipy.ndimage import shift, gaussian_filter
def band(a):
    H,W=a.shape; fr=np.hypot(np.fft.fftfreq(H)[:,None],np.fft.fftfreq(W)[None]); return np.real(np.fft.ifft2(np.fft.fft2(a-a.mean())*((fr>1/16)&(fr<1/11))))
net=load("stem_v3"); f=frames(); R=[]
for r in eval_subset("stem_val",5).itertuples():
    ks=f[f.seq==r.seq].set_index("order").key; g=images()[r.key].astype(float); N=[]
    for d in (-2,-1,1,2):
        if r.order+d in ks.index: y=images()[ks[r.order+d]].astype(float); N.append(shift(y,pcc(gaussian_filter(g,2),gaussian_filter(y,2),upsample_factor=10)[0],order=1,mode="nearest"))
    ref=band(np.mean(N,0))
    for p,fr in BENCH:
        m=bench_mask(r.key,g.shape,p,fr,seed=77); x=np.where(m,0,g); pr=prepare(x,m); b=pr[0]*pr[3]+pr[2]; q=band(lattice_part(x,m,b)); v=band(predict([net],x,m,1,pre=pr)[0]); bb=band(b); c=lambda a,z:np.corrcoef(a[m],z[m])[0,1]
        s=np.c_[v[m],q[m]]; w=np.linalg.lstsq(s,ref[m],rcond=None)[0]
        R.append(dict(mask=f"{p} {fr or ''}",biharmonic=c(bb,ref),fourier_lattice=c(q,ref),stem_v3=c(v,ref),best_mix=np.corrcoef(s@w,ref[m])[0,1],w_v3=w[0],w_lattice=w[1],amp_v3=v[m].std()/ref[m].std(),amp_lattice=q[m].std()/ref[m].std()))
d=pd.DataFrame(R); print(d.groupby("mask").mean().round(3).to_string()); print(d.drop(columns="mask").mean().round(3))
