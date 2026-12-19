"""MSE for the report, from the official metrics already saved (no new evaluation). Each image is averaged over its 17 masks, then over images.
MSE = official value, in squared image units. MSE/range^2 = official NRMSE squared, comparable between datasets.  (model_final.csv = the models of models/final.json)"""
from core import *
R=ROOT/"results"; a=pd.concat([pd.read_csv(R/"baselines.csv"),pd.read_csv(R/"model_final.csv"),pd.read_csv(R/"model_final_run1.csv").query("split=='stem_test'").assign(method="unet_run1")])
a["nMSE"]=a.NRMSE**2
for s,ms in (("test",["linear","telea","biharmonic","unet_ens"]),("heldout",["linear","biharmonic","unet_ens"]),("stem_test",["biharmonic","fourier_pocs","telea","unet_run1","unet_ens"])):
    g=a[a.split==s].groupby(["method","key"])[["MSE","nMSE"]].mean().groupby("method").agg(["mean","std"]).loc[ms]
    print("\n"+s); print(g.map(lambda v:f"{v:.4g}").to_string()); c=g.nMSE["mean"]; ref=c.drop([m for m in c.index if m.startswith("unet")]).min(); print(f"U-Net vs best classical of this table: {100*(c['unet_ens']/ref-1):+.1f} % MSE/range^2")
