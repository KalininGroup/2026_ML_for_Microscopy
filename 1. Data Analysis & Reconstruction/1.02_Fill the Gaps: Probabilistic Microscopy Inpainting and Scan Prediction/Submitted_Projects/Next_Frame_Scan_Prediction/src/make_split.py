"""Phase 0: build data/images.npz + data/split.csv. Split is BY SCENE (time-lapse sequence), never by frame."""
import sys, re, glob
from pathlib import Path
import numpy as np, pandas as pd
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/"starter_kit")); import scar
inv=pd.read_csv(R/"results/inventory.csv"); rows=[]; im={}
SPLIT={"S1_0604":"train","S2_0605":"val","S3_0609":"train","S4_0616":"test","S5_NNN":"test","S6_dense":"train","S7_NN":"train","E_2022":"heldout"}
for _,r in inv.iterrows():
    f=r.file; a=np.asarray(scar.read_image(R/"data/raw/Images"/f)); a=a if a.ndim==2 else a[...,0]
    a=a.astype(np.float32)
    n=int(re.match(r"(\d+)",f)[1]) if not f.startswith("202") else int(r["index"])
    s=("S1_0604" if f.startswith("2020-06-04") else "S2_0605" if f.startswith("2020-06-05") else "S3_0609" if re.match("2020-06-(09|10|11)",f)
       else "S4_0616" if f.startswith("2020-06-1") else "E_2022" if f.startswith("2022") else "S6_dense" if "(" in f else "S5_NNN" if a.shape==(200,300) else "S7_NN")
    rep=float((np.abs(np.diff(a,axis=0)).max(1)==0).mean())
    use=rep<=0.05 and "newedit" not in f and f!="2022-04-22_15-40-56__0003r.tiff"      # aborted scans / edited copy / exact duplicate
    k=f"{s}|{f}"; im[k]=a; rows.append(dict(key=k,file=f,seq=s,modality="SICM",split=SPLIT[s],order=n,time=r.time,repeated_rows=round(rep,4),use=use))
st=np.load(glob.glob(str(R/"external/starter/2. Physics Discovery/2.2*/data/3DStack13-1-exp.npy"))[0])[...,0]
for i in range(len(st)):      # one sample only -> disjoint fields of view
    for name,split,sl in [("STEM_L","stem_train",np.s_[:320,:256]),("STEM_LB","stem_val",np.s_[320:,:256]),("STEM_RT","stem_test",np.s_[:256,256:]),("STEM_RB","stem_test",np.s_[256:,256:])]:
        k=f"{name}|{i:02d}"; im[k]=st[i][sl].astype(np.float32); rows.append(dict(key=k,file="3DStack13-1-exp.npy",seq=name,modality="STEM",split=split,order=i,time=None,repeated_rows=0,use=True))
d=pd.DataFrame(rows); d["_t"]=d.time.fillna(""); d=d.sort_values(["seq","_t","order"]).drop(columns="_t")
d.to_csv(R/"data/split.csv",index=False); np.savez(R/"data/images.npz",**im)
print(d.groupby(["split","seq"]).agg(n=("key","size"),used=("use","sum"))); print(d[~d.use][["key","repeated_rows"]].to_string())
