"""Contact sheet of annotated images with mask outlines, and the info bars of all plain TIFs."""
import json, logging; from pathlib import Path
logging.disable(50)
import numpy as np, tifffile, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from scipy import ndimage as ndi
R=Path(__file__).resolve().parents[1]; ps=json.load(open(R/"bm111/pairs.json")); F=R/"bm111/fig"; F.mkdir(exist_ok=True)
fig,ax=plt.subplots(3,3,figsize=(21,21))
for a,p in zip(ax.flat,ps):
    z=np.load(R/f"bm111/cache/{p['id']}.npz"); m=z["mask"]; o=ndi.binary_dilation(m,iterations=3)&~m
    rgb=np.repeat(z["img"][...,None],3,2); rgb[o]=[255,40,0]
    a.imshow(rgb[::2,::2]); a.set_title(f"{p['id']} {p['px_nm']} nm/px"); a.axis("off")
plt.tight_layout(); plt.savefig(F/"masks.jpg",dpi=75); plt.close()
ims=sorted((R/"dl_nomad/TEM_TIF_files").glob("*.TIF"))
bars=[]
for f in ims:
    im=tifffile.imread(f); im=im[...,0] if im.ndim==3 else im; bars.append(im[2048:2099])
np.save(R/"bm111/cache/bars.npy",np.stack(bars))
plt.imsave(F/"bars.png",np.vstack(bars),cmap="gray")
with tifffile.TiffFile(ims[0]) as t: print({k.name:str(k.value)[:300] for k in t.pages[0].tags})
