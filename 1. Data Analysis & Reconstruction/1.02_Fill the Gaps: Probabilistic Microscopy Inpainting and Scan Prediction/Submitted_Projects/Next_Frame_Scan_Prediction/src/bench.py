"""Phase 1: classical baselines x masks x images, official metrics on masked pixels -> results/baselines.csv"""
from core import *
from multiprocessing import Pool
def job(a):
    split,seq,k,p,f=a; g=images()[k].astype(float); m=bench_mask(k,g.shape,p,f); out=[]
    for n,fn in BASELINES.items():
        out.append(dict(method=n,split=split,seq=seq,key=k,pattern=p,nominal=f,**compute_metrics(g,run_fill(fn,g,m),m)))
    return out
def bench_frames():
    return pd.concat([eval_subset("val",10),eval_subset("test",12),eval_subset("heldout"),eval_subset("stem_val",8),eval_subset("stem_test",6)])
if __name__=="__main__":
    J=[(r.split,r.seq,r.key,p,f) for r in bench_frames().itertuples() for p,f in BENCH]
    with Pool(8) as po: R=[x for o in po.imap(job,J,chunksize=4) for x in o]
    d=pd.DataFrame(R); d.to_csv(ROOT/"results/baselines.csv",index=False); print(len(J),"cases")
    print(d.groupby(["split","method"])[["MSE","PSNR","SSIM","Pearson","gradient_Pearson","distribution_distance","spectrum_error"]].mean().round(4).to_string())
    d["mask"]=d.pattern+d.nominal.map(lambda v:"" if pd.isna(v) else f" {v:g}")
    for s,g in d.groupby("split"): print("\nPSNR",s); print(g.pivot_table(index="mask",columns="method",values="PSNR").round(2).assign(cov=g.groupby("mask").missing_fraction.mean().round(2)).to_string())
