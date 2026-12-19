from core import *; import time
for k in [eval_subset("test",3).key.iloc[1], eval_subset("stem_test",3).key.iloc[1]]:
    g=images()[k].astype(float)
    for p,f in [("random_rows",.5),("pixel_runs",.75),("lakes",None),("cut",.25)]:
        m=bench_mask(k,g.shape,p,f)
        for n,fn in BASELINES.items():
            t=time.time(); r=run_fill(fn,g,m); t=time.time()-t; s=compute_metrics(g,r,m); print(k[:20],p,f"{m.mean():.2f}",n,f"{t:.2f}s PSNR {s['PSNR']:.2f} SSIM {s['SSIM']:.3f} r {s['Pearson']:.3f}",flush=True)
