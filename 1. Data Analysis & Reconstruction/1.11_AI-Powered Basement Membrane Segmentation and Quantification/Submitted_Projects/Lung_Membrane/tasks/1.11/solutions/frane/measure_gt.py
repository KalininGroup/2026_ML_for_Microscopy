"""Morphometry on the 9 expert masks, plus an overlay to check the edges by eye."""
from common import *; from morph import measure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
out={}; fig,ax=plt.subplots(3,3,figsize=(21,21))
for a,i in zip(ax.flat,IDS):
    im,m=load(i); s,br,G=measure(im,m,PX[i]); out[i]=s; print(i,s,flush=True)
    b=max(br,key=lambda b:len(b["c"])); k=len(b["c"])//2; y,x=b["c"][k]; h=500/PX[i]
    a.imshow(im,cmap="gray"); a.set_xlim(x-h,x+h); a.set_ylim(y+h,y-h); a.axis("off"); a.set_title(f"{i}  thickness median {s['thick_median_nm']} nm, mask {s['mask_width_median_nm']} nm")
    a.contour(m,[0.5],colors="r",linewidths=.8)
    for b in br:
        for o,sg in zip(b["off"],(1,-1)):
            p=b["c"]+sg*b["n"]*(o[:,None]/PX[i]); p=np.where(np.isnan(b["t"])[:,None],np.nan,p); a.plot(p[:,1],p[:,0],color="cyan",lw=1.2)
plt.tight_layout(); plt.savefig(B/"fig/edges_gt.jpg",dpi=60); json.dump(out,open(B/"out/morph_expert_masks.json","w"),indent=1)
