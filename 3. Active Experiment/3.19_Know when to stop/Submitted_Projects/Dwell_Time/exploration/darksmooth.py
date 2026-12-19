"""Dark-and-smooth rule: carbide = dark (Otsu on physically blurred image) AND low etch texture.
Texture energy = local mean of squared high-pass residual. Within the dark class, a second
Otsu split on log texture separates smooth carbide from textured dark matrix grains.
Reports, per ROI and view, the plain dark fraction, the dark&smooth fraction, and the
separability of the texture split (how bimodal texture is inside the dark class)."""
import json, numpy as np, cv2
from skimage.filters import threshold_otsu
from physscale import load_f, pixel_sizes, DATA
px = pixel_sizes(); idx = json.load(open(f"{DATA}/index.json"))
S_DARK=0.45; HP=[0.05,0.1]; WIN=[0.3,0.6]
out={}
def sep(x,t):
    a,b=x[x<t],x[x>=t]; w=a.size/x.size
    return float(w*(1-w)*(a.mean()-b.mean())**2/(x.var()+1e-12))
for reg in idx['regions']:
    roi=reg['roi']; out[roi]={}
    for v in ['bse_low','bse_high']:
        im=load_f(roi,v); p=px[(roi,v)]
        sm=cv2.GaussianBlur(im,(0,0),S_DARK/p); dark=sm<threshold_otsu(sm)
        rec={'dark':float(dark.mean())}
        for h in HP:
            for w in WIN:
                d=im-cv2.GaussianBlur(im,(0,0),max(h/p,0.7))
                e=np.log(cv2.GaussianBlur(d*d,(0,0),w/p)+1e-7)
                ed=e[dark]; t=threshold_otsu(ed)
                rec[f'ds_{h}_{w}']=float((dark&(e<t)).mean()); rec[f'sep_{h}_{w}']=sep(ed,t)
        out[roi][v]=rec
json.dump(out,open('darksmooth_cache.json','w'),indent=1)
F=json.load(open('features.json')); REF=F['ref']
for roi in out:
    r=out[roi]['bse_high']; print(f"{roi:30s} ref {100*REF[roi]:5.1f} dark {100*r['dark']:5.1f} | "+"  ".join(f"ds{k[3:]}={100*r[k]:5.1f}/sep{r['sep'+k[2:]]:.2f}" for k in r if k.startswith('ds_')))
