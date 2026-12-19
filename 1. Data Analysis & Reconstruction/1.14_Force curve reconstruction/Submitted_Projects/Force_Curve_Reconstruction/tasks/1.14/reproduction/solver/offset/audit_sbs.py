"""Does the SBS file store forces with the baseline already removed? Rows 0-69 only (slices [:7000])."""
import h5py, numpy as np, nanosurf, pathlib
P=pathlib.Path(nanosurf.__file__).parent/"apps/wavemode_nma_analysis/example_data/SBS-PS_example_data.nhf"
f=h5py.File(P,"r")["measurement_0"]; n=7000; BW=np.r_[142:150,0:31]; V=10/65536
fw=f["dataset_0"][:]*V; K=2.1529964550029692e-08*2.3128524906772827*1e9; r=np.arange(n)//100
for s in (0,1):
    g=f[f"segment_{s}"]; D=g["dataset_3"][:n*150].reshape(n,150)*V; B=g["dataset_4"][:n]*V; I=g["dataset_5"][:n*150].reshape(n,150)*V
    R=np.median(np.ptp(I,axis=1)); p=lambda x:np.round(100*np.percentile(x/R,[5,50,95]),2)
    print("segment",("Forward","Backward")[s],"median force range",round(R*K,1),"nN; all levels in % of that range, 5/50/95 percentiles over curves")
    print(" deflection, window mean            ",p(D[:,BW].mean(1)))
    print(" stored baseline channel            ",p(B), "corr with deflection window mean",np.corrcoef(B,D[:,BW].mean(1))[0,1].round(4))
    X=D-fw; print(" deflection - free wave, window     ",p(X[:,BW].mean(1)))
    print(" stored interaction, window mean    ",p(I[:,BW].mean(1)))
    for nm,Z in (("D-fw",X),("D-B-fw",D-B[:,None]-fw),("D-mean(D)-(fw-mean fw)",D-D.mean(1,keepdims=True)-(fw-fw.mean()))):
        e=I-Z; c=e.mean(1); print(f"  I-({nm}): per-curve constant",p(c),"residual after constant, RMS",round(100*np.sqrt(((e-c[:,None])**2).mean())/R,3),"| best sample-shift check",[round(100*np.sqrt((lambda q:((q-q.mean(1,keepdims=True))**2).mean())(I-np.roll(Z,k,1)))/R,2) for k in (-2,-1,1,2)])
    for nm,q in (("raw deflection - free wave",X[:,BW].mean(1)),("stored force",I[:,BW].mean(1))):
        m=np.array([np.median(q[r==k]) for k in range(70)])/R*100; print(f"  row medians of {nm}: min {m.min():.2f} max {m.max():.2f} first10 {m[:10].mean():.2f} last10 {m[-10:].mean():.2f}; within-row SD {np.median([q[r==k].std() for k in range(70)])/R*100:.2f}")
        bl=np.array([np.median(q[r//10==b])-np.median(q[np.abs(r-10*b-4.5)>9.5]) for b in range(7)])/R*100; print("     test block minus training rows, by fold:",bl.round(2))
