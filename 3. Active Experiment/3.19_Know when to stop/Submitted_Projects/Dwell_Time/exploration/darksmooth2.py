"""Dark AND NOT(large textured patch). Thin textured bands at carbide edges are ignored by
opening the textured-dark mask with a disk of radius R (micrometres) before subtracting it."""
import json, numpy as np, cv2
from skimage.filters import threshold_otsu
from physscale import load_f, pixel_sizes, DATA
px = pixel_sizes(); idx = json.load(open(f"{DATA}/index.json"))
S_DARK=0.45
out={}
for reg in idx['regions']:
    roi=reg['roi']; out[roi]={}
    for v in ['bse_low','bse_high']:
        im=load_f(roi,v); p=px[(roi,v)]
        sm=cv2.GaussianBlur(im,(0,0),S_DARK/p); dark=sm<threshold_otsu(sm)
        rec={'dark':float(dark.mean())}
        d=im-cv2.GaussianBlur(im,(0,0),max(0.1/p,0.7))
        for w in (0.3,0.6):
            e=np.log(cv2.GaussianBlur(d*d,(0,0),w/p)+1e-7)
            t=threshold_otsu(e[dark]); tex=(dark&(e>=t)).astype(np.uint8)
            for R in (0.3,0.6,1.0):
                k=max(int(round(R/p)),1); ker=cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*k+1,2*k+1))
                patch=cv2.morphologyEx(tex,cv2.MORPH_OPEN,ker).astype(bool)
                rec[f'dsp_{w}_{R}']=float((dark&~patch).mean()); rec[f'patch_{w}_{R}']=float(patch.mean())
        out[roi][v]=rec
json.dump(out,open('darksmooth2_cache.json','w'),indent=1)
F=json.load(open('features.json')); REF=F['ref']
for v in ['bse_low','bse_high']:
    print('==',v)
    for roi in out:
        r=out[roi][v]; print(f"{roi:30s} ref {100*REF[roi]:5.1f} dark {100*r['dark']:5.1f} | "+"  ".join(f"{k[4:]}:{100*r[k]:5.1f}" for k in r if k.startswith('dsp_')))
