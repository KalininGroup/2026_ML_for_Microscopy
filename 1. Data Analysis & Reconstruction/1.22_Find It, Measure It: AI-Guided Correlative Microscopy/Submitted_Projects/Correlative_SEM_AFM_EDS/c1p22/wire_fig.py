import sys; sys.path.insert(0,"c1p22")
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
D="Superconducting_Wire/**/AFM_SEM_EDS/"
se=load(D+"se_60um_4000px.tif")[0][::4,::4]
ims=[("SE",se)]+[(e,load(D+f"eds_{e}_60um_1000px.tif")[0]) for e in ("Cu","Nb","Sn","Ta")]+[("AFM60",load(D+"afm_topography_retrace_60um_500px.tif")[0]),("AFM20",load(D+"afm_topography_retrace_20um_500px.tif")[0]),("clusters",np.load("c1p22/wire_clusters.npy"))]
fig,ax=plt.subplots(2,4,figsize=(20,10))
for a,(t,im) in zip(ax.ravel(),ims):
    lo,hi=np.nanpercentile(im,[1,99]); a.imshow(im,cmap="gray" if t!="clusters" else "tab10",vmin=lo,vmax=hi); a.set_title(t); a.axis("off")
plt.tight_layout(); plt.savefig("c1p22/wire_overview.png",dpi=45)
