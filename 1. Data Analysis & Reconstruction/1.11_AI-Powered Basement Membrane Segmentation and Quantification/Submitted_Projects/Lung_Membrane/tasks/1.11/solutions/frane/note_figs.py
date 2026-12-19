"""Figures for the explainer notes. Usage: .venv/bin/python bm111/note_figs.py <output dir>"""
import sys; from common import *; from morph import measure
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
O=Path(sys.argv[1]); O.mkdir(exist_ok=True)
fig,ax=plt.subplots(1,2,figsize=(13,6.6)); im,m=load("26")
for a in ax: a.imshow(im,cmap="gray"); a.axis("off")
ax[1].contourf(m,[.5,1.5],colors=["#ff3b30"],alpha=.75); ax[0].set_title("What the microscope gives us"); ax[1].set_title("What the expert marked: the basement membrane")
plt.tight_layout(pad=1.2); plt.savefig(O/"bm111-task.jpg",dpi=80,bbox_inches="tight",pad_inches=.15); plt.close()
fig,ax=plt.subplots(1,4,figsize=(16,4.4))
for a,i in zip(ax,("05","11","26","46")):
    im,m=load(i); sk=np.argwhere(skeletonize(m)); y,x=sk[len(sk)//2]; h=int(600/PX[i]); y=np.clip(y,h,2048-h); x=np.clip(x,h,2048-h)
    a.imshow(im[y-h:y+h,x-h:x+h],cmap="gray"); a.contour(m[y-h:y+h,x-h:x+h],[.5],colors="#ff3b30",linewidths=1.3); a.axis("off"); a.set_title(f"image {i}: 1 pixel = {PX[i]:.1f} nm")
plt.suptitle("The same real size (1.2 µm wide) in four images: very different detail",y=1.03); plt.tight_layout(pad=1.2); plt.savefig(O/"bm111-scale.jpg",dpi=80,bbox_inches="tight",pad_inches=.15); plt.close()
fig,ax=plt.subplots(1,2,figsize=(13,6.8))
for a,i in zip(ax,("11","17")):
    im,m=load(i); s,br,_=measure(im,m,PX[i]); b=max(br,key=lambda b:len(b["c"])); y,x=b["c"][len(b["c"])//2]; h=500/PX[i]; a.imshow(im,cmap="gray"); a.contour(m,[.5],colors="#ff3b30",linewidths=1.3)
    for b in br:
        for o,sg in zip(b["off"],(1,-1)): p=b["c"]+sg*b["n"]*(o[:,None]/PX[i]); p=np.where(np.isnan(b["t"])[:,None],np.nan,p); a.plot(p[:,1],p[:,0],color="cyan",lw=2)
    a.set_xlim(x-h,x+h); a.set_ylim(y+h,y-h); a.axis("off"); a.set_title(f"image {i}: drawn {s['mask_width_median_nm']:.0f} nm wide, measured {s['thick_median_nm']:.0f} nm")
plt.suptitle("Red = hand-drawn mask, cyan = edges our code found",y=1.02); plt.tight_layout(pad=1.2); plt.savefig(O/"bm111-thickness.jpg",dpi=80,bbox_inches="tight",pad_inches=.15)
