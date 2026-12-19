"""Choose the final threshold of the Fourier baseline on validation data only."""
from core import *
for split in ("stem_val","val"):
    for floor in (1,2,3,4,6,8):
        S=[]
        for k in eval_subset(split,5).key:
            g=images()[k].astype(float)
            for p,f in [("random_rows",.5),("pixel_runs",.5),("lakes",None)]:
                m=bench_mask(k,g.shape,p,f); S.append(compute_metrics(g,run_fill(lambda x,m:fourier_pocs(x,m,floor=floor),g,m),m))
        s=pd.DataFrame(S); print(split,floor,s[["PSNR","SSIM","Pearson","spectrum_error"]].mean().round(3).to_dict(),flush=True)
