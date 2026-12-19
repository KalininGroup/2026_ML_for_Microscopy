import numpy as np, tifffile as tf, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
exec(open("c1p22/brass_geom.py").read().split("# ---- slopes")[0])
fig,ax=plt.subplots(2,4,figsize=(20,10))
items=[("SE",se),("BSD sum (composition)",comp),("saved SfS height",hsfs),("AFM aligned",afm),("NE-SW diag",(NE-SW)),("NW-SE diag",(NW-SE)),("EDS Cu",cu),("EDS Zn",zn)]
for a,(t,im) in zip(ax.ravel(),items):
    lo,hi=np.nanpercentile(im,[1,99]); a.imshow(im,cmap="gray",vmin=lo,vmax=hi); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig("c1p22/brass_overview.png",dpi=50)
