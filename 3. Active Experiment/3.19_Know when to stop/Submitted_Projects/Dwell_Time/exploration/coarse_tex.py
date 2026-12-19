import json,numpy as np,cv2
from skimage.filters import threshold_otsu
from scipy.stats import spearmanr
from physscale import load_f,pixel_sizes,DATA
from policy import PH,DS,REF,SPEC,ROIS,choose,SPECS
px=pixel_sizes()
# realized gain of upgrading, using fold-selected estimators (labels of the ROI's own fold used ONLY for this diagnostic)
gain={}
for s in SPECS:
    kl,kh=choose([r for r in ROIS if SPEC[r]!=s])
    for r in ROIS:
        if SPEC[r]==s: gain[r]=(abs(PH[r]['bse_low'][kl]-REF[r])-abs(DS[r]['bse_high'][kh]-REF[r]))*100
res={}
for hp in (0.1,0.2,0.4):
    for w in (0.6,1.2):
        sig={}
        for r in ROIS:
            im=load_f(r,'bse_low'); p=px[(r,'bse_low')]
            sm=cv2.GaussianBlur(im,(0,0),0.45/p); dark=sm<threshold_otsu(sm)
            base=cv2.GaussianBlur(im,(0,0),hp/p*0.5)          # suppress shot noise first
            d=base-cv2.GaussianBlur(base,(0,0),hp/p)
            e=cv2.GaussianBlur(d*d,(0,0),w/p)
            # texture inside dark class relative to texture in the bright class
            sig[r]=float(np.median(e[dark])/np.median(e[~dark]))
        rho,pv=spearmanr([sig[r] for r in ROIS],[gain[r] for r in ROIS])
        res[(hp,w)]=sig; print(f"hp {hp} w {w}: spearman(signal, realized gain) = {rho:+.2f} (p={pv:.3f})")
best=max(res,key=lambda k:spearmanr([res[k][r] for r in ROIS],[gain[r] for r in ROIS])[0])
print('per-ROI at',best); [print(f"  {r:30s} gain {gain[r]:+6.1f}  signal {res[best][r]:.3f}") for r in sorted(ROIS,key=lambda r:-gain[r])]
json.dump({f"{k[0]}_{k[1]}":v for k,v in res.items()},open('coarse_tex.json','w'),indent=1)
