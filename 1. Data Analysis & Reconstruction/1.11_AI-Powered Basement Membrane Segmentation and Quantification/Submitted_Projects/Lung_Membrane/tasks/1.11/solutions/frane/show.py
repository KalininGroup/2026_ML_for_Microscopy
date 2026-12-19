"""Overlay: green = model and expert agree, red = only the model, blue = only the expert. Usage: show.py <name> <out.jpg> [ids]"""
import sys; from common import *
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
n,o=sys.argv[1:3]; ids=sys.argv[3].split(",") if len(sys.argv)>3 else IDS; P=np.load(B/f"cache/prob_{n}.npz"); per=json.load(open(B/f"out/{n}.json"))["per"]
k=3 if len(ids)>3 else len(ids); r=-(-len(ids)//k); fig,ax=plt.subplots(r,k,figsize=(6.5*k,6.8*r),squeeze=False)
for a in ax.flat: a.axis("off")
for a,i in zip(ax.flat,ids):
    im,g=load(i); p=cv2.resize(P[i].astype(np.float32),g.shape[::-1])>per[i]["t"]; c=np.repeat(im[...,None],3,2).astype(float)
    for m,col in ((p&g,(40,220,80)),(p&~g,(255,50,40)),(g&~p,(50,120,255))): c[m]=.35*c[m]+.65*np.array(col)
    a.imshow(c[::2,::2].astype(np.uint8)); a.set_title(f"image {i}: Dice {per[i]['dice']:.2f}")
plt.tight_layout(pad=1.2); plt.savefig(o,dpi=62,bbox_inches="tight",pad_inches=.1)
