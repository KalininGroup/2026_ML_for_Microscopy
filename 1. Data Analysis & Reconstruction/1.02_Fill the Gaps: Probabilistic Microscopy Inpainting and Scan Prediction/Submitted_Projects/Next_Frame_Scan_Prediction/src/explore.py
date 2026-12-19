import sys
from pathlib import Path
import numpy as np, pandas as pd, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
R=Path(__file__).resolve().parents[1]; sys.path.insert(0,str(R/"starter_kit")); import scar
d=pd.read_csv(R/"results/inventory.csv"); 
def im(f):
    a=np.asarray(scar.read_image(R/"data/raw/Images"/f),float); return a if a.ndim==2 else a.mean(-1)
g={"2020 png":d[d.file.str.contains("2020")], "NNN.gwy.tiff 200x300":d[d.file.str.match(r"^\d+\.gwy\.tiff")&(d["shape"]=="200x300")],
 "NNN.gwy (2)":d[d.file.str.contains(r"\(")],"NN.gwy 256":d[d.file.str.match(r"^\d+\.gwy\.tiff")&(d["shape"]=="256x256")],"2022 rgb":d[d.file.str.match("2022")]}
fig,ax=plt.subplots(5,10,figsize=(26,12))
for r,(k,v) in enumerate(g.items()):
    v=v.sort_values("file"); sel=v.iloc[np.linspace(0,len(v)-1,10).astype(int)]
    for c,f in enumerate(sel.file): ax[r,c].imshow(im(f),cmap="gray"); ax[r,c].set_title(f"{f[:22]}",fontsize=8); ax[r,c].axis("off")
plt.tight_layout(); plt.savefig(R/"figures/00_overview_raw.png",dpi=60)
