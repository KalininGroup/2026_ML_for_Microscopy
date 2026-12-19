"""Phase 0: list every image with shape, dtype, range, timestamp -> results/inventory.csv"""
import re, sys, datetime as dt, hashlib
from pathlib import Path
import numpy as np, pandas as pd
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/"starter_kit"))
import scar
rows=[]
for p in sorted((R/"data/raw/Images").iterdir()):
    if p.suffix.lower() not in scar.IMG_EXTS: continue
    a=scar.read_image(p); f=np.asarray(a,float)
    m=re.match(r"(\d{4}-\d\d-\d\d)_(\d\d)-(\d\d)-(\d\d)__(\d+)",p.name)
    t=dt.datetime.fromisoformat(f"{m[1]}T{m[2]}:{m[3]}:{m[4]}") if m else None
    rows.append(dict(file=p.name,shape="x".join(map(str,a.shape)),dtype=str(a.dtype),min=f.min(),max=f.max(),mean=f.mean(),std=f.std(),
      time=t,index=int(m[5]) if m else None,md5=hashlib.md5(a.tobytes()).hexdigest()))
d=pd.DataFrame(rows); d.to_csv(R/"results/inventory.csv",index=False)
d["pat"]=d.file.str.replace(r"\d+","N",regex=True)
print(d.groupby(["pat","shape","dtype"]).agg(n=("file","size"),mn=("min","min"),mx=("max","max"),sd=("std","median")))
print("dups",d.duplicated("md5").sum())
t=d[d.time.notna()].sort_values("time"); t["gap"]=t.time.diff().dt.total_seconds()/60
print(t.gap.describe()); 
s=(t.gap.isna()|(t.gap>30)).cumsum(); g=t.groupby(s).agg(n=("file","size"),a=("file","first"),b=("file","last"),shape=("shape","first"),gap=("gap","median")); print(g.to_string())
