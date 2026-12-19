"""Native-resolution crops along annotated membranes, with the mask outline beside each, to see what the annotator marked."""
from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
fig,ax=plt.subplots(3,6,figsize=(24,12)); ax=ax.reshape(-1,2)
for (a,b),i in zip(ax,IDS):
    im,m=load(i); sk=np.argwhere(skeletonize(m)); y,x=sk[len(sk)//2]; h=int(700/PX[i]); y=np.clip(y,h,2048-h); x=np.clip(x,h,2048-h)
    c,mm=im[y-h:y+h,x-h:x+h],m[y-h:y+h,x-h:x+h]
    for q in (a,b): q.imshow(c,cmap="gray"); q.axis("off")
    b.contour(mm,[0.5],colors="r",linewidths=1); a.set_title(f"{i}: 1.4 um wide, {PX[i]:.2f} nm/px")
plt.tight_layout(); plt.savefig(B/"fig/crops.jpg",dpi=60)
