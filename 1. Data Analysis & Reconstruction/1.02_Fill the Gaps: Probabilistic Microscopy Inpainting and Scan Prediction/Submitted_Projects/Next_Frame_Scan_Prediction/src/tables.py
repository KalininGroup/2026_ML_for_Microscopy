"""Report tables from the saved CSVs (mean ± std over images, after averaging each image over its masks; paired differences)."""
from core import *
pd.set_option("display.width",200)
d=pd.concat([pd.read_csv(ROOT/"results/baselines.csv"),pd.read_csv(ROOT/"results/model_final.csv"),pd.read_csv(ROOT/"results/model_final_run1.csv").query("split=='stem_test'").assign(method="unet_run1")]); M=["NRMSE","PSNR","SSIM","Pearson"]
g=d.groupby(["split","method","key"])[M].mean().groupby(["split","method"]); a,s=g.mean(),g.std(); print("mean ± std over images")
print(pd.DataFrame({m:[f"{x:.4f} ± {y:.4f}" if m!="PSNR" else f"{x:.2f} ± {y:.2f}" for x,y in zip(a[m],s[m])] for m in M},index=a.index).loc[["test","heldout","stem_test"]].to_string())
rng=np.random.default_rng(0); print("\npaired PSNR difference, U-Net minus baseline (image-level bootstrap 95 % CI; frames of one scene are correlated, so CIs are optimistic)")
for sp,bs in (("test",["biharmonic","linear"]),("heldout",["biharmonic","linear"]),("stem_test",["telea","fourier_pocs"])):
    p=d[d.split==sp].pivot_table(index=["key","pattern","nominal"],columns="method",values="PSNR",dropna=False).dropna(how="all")
    for b in bs: x=p.unet_ens-p[b]; i=x.groupby("key").mean().values; bo=[rng.choice(i,len(i)).mean() for _ in range(4000)]; print(f"{sp:10s} vs {b:13s} {x.mean():+.2f} dB  CI [{np.quantile(bo,.025):+.2f}, {np.quantile(bo,.975):+.2f}]  better in {np.mean(x>0):.0%} of {len(x)} cases, {np.mean(i>0):.0%} of {len(i)} images")
print("\nby scene"); print(d[d.method.isin(["biharmonic","telea","unet_ens","unet_run1"])&d.split.isin(["test","stem_test"])].groupby(["seq","method"])[["PSNR","SSIM"]].mean().round(3).to_string())
n=pd.read_csv(ROOT/"results/next_frame_test.csv"); n=n[n.t>0]; q=n.groupby(["seq","budget","strategy","t"])[["interior_PSNR","interior_SSIM"]].mean().unstack("strategy"); print("\nnext frame: interior gain over regular lines")
for s in ("random","adaptive","uniform+prev","adaptive+prev","oracle"):
    x=q["interior_PSNR"][s]-q["interior_PSNR"]["uniform"]; y=q["interior_SSIM"][s]-q["interior_SSIM"]["uniform"]
    for k,v in x.groupby(["seq","budget"]): print(f"{s:14s}{k[0]} {k[1]:.0%}: {v.mean():+.2f} ± {v.std():.2f} dB, better in {np.mean(v>0):.0%} of {len(v)} frames, SSIM {y.loc[k].mean():+.4f}")
