"""Step 4 measurement code. Four techniques: pore (area fraction and size of dark holes), particle (size of bright grains), fiber (fiber width), crack (length of thin dark lines).
Each function returns (value dict, overlay image). Lengths are in px; the caller converts to µm."""
import numpy as np, cv2
from skimage import measure as skm, morphology as morph, segmentation as seg, filters
from scipy import ndimage as ndi
def clean_region(im):
    """Mask that keeps only the image area, removing the bottom instrument info bar and text boxes (large pure white/black blobs)."""
    g=cv2.cvtColor(im,cv2.COLOR_BGR2GRAY); H,W=g.shape; ok=np.ones((H,W),bool)
    # info bar: run of rows from the bottom with low std or nearly all black/white
    rowdark=(g<30).mean(1); roww=(g>235).mean(1); cut=H
    for y in range(H-1,int(H*0.7),-1):
        if rowdark[y]>0.6 or roww[y]>0.6: cut=y
    if cut<H: ok[max(0,cut-2):]=False
    for m in ((g>245),(g<8)):
        n,lab,st,_=cv2.connectedComponentsWithStats(m.astype(np.uint8),8)
        for i in range(1,n):
            x,y,w,h,a=st[i]
            if a>0.004*H*W and a/(w*h)>0.7: ok[max(0,y-2):y+h+2,max(0,x-2):x+w+2]=False
    sat=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)[...,1]; col=cv2.dilate((sat>90).astype(np.uint8),np.ones((5,5),np.uint8))>0
    ok&=~col   # colored text and arrows
    return g,ok
def overlay(im,mask,color=(0,0,255),alpha=0.45,contour=True):
    o=im.copy(); o[mask]=(o[mask]*(1-alpha)+np.array(color)*alpha).astype(np.uint8)
    if contour:
        cs,_=cv2.findContours(mask.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(o,cs,-1,color,1)
    return o
def eqd(areas): return 2*np.sqrt(np.asarray(areas)/np.pi)
def pore(im,method='otsu'):
    g,ok=clean_region(im); b=cv2.GaussianBlur(g,(0,0),1.5)
    if method=='otsu': t=filters.threshold_otsu(b[ok]); m=(b<t*0.75)&ok
    elif method=='local': m=(b<filters.threshold_local(b,max(31,(min(g.shape)//6)|1),offset=12))&ok
    else: t=np.percentile(b[ok],15); m=(b<t)&ok
    m=morph.remove_small_objects(morph.binary_opening(m,morph.disk(1)),max(12,int(2e-5*g.size)))
    lab=skm.label(m); areas=[r.area for r in skm.regionprops(lab)]; d=eqd(areas) if areas else np.array([])
    return dict(area_fraction=float(m.sum()/max(1,ok.sum())),n=len(areas),d_mean_px=float(d.mean()) if len(d) else None,d_median_px=float(np.median(d)) if len(d) else None,valid_frac=float(ok.mean())),overlay(im,m)
def particle(im,method='otsu'):
    g,ok=clean_region(im); b=cv2.GaussianBlur(g,(0,0),1.2)
    t=filters.threshold_otsu(b[ok]) if method=='otsu' else filters.threshold_local(b,max(31,(min(g.shape)//5)|1),offset=-5)
    m=(b>t)&ok; m=morph.remove_small_objects(morph.binary_opening(m,morph.disk(2)),30)
    dist=ndi.distance_transform_edt(m); pk=skm.label(morph.h_maxima(dist,max(1.0,0.15*dist.max())))
    lab=seg.watershed(-dist,pk,mask=m); rp=[r for r in skm.regionprops(lab) if r.area>=30]
    d=eqd([r.area for r in rp]) if rp else np.array([])
    edge=seg.find_boundaries(lab)&m; o=overlay(im,m,(0,160,0),0.25,False); o[edge]=(0,0,255)
    return dict(n=len(rp),d_mean_px=float(d.mean()) if len(d) else None,d_median_px=float(np.median(d)) if len(d) else None,area_fraction=float(m.sum()/max(1,ok.sum())),valid_frac=float(ok.mean())),o
def fiber(im,method='otsu'):
    g,ok=clean_region(im); b=cv2.GaussianBlur(g,(0,0),1.0)
    t=filters.threshold_otsu(b[ok]) if method=='otsu' else filters.threshold_local(b,max(31,(min(g.shape)//6)|1),offset=-3)
    m=(b>t)&ok; m=morph.remove_small_objects(morph.binary_opening(m,morph.disk(1)),40)
    sk=morph.skeletonize(m); dist=ndi.distance_transform_edt(m); w=2*dist[sk]
    w=w[w>=2]
    # widths near junctions come out too thick, so use only the lower 70%
    if len(w): w=np.sort(w)[:max(1,int(0.7*len(w)))]
    o=overlay(im,m,(0,160,0),0.25,False); o[cv2.dilate(sk.astype(np.uint8),np.ones((2,2),np.uint8))>0]=(0,0,255)
    return dict(n_skeleton_px=int(sk.sum()),d_mean_px=float(w.mean()) if len(w) else None,d_median_px=float(np.median(w)) if len(w) else None,area_fraction=float(m.sum()/max(1,ok.sum())),valid_frac=float(ok.mean())),o
def crack(im,method='blackhat'):
    g,ok=clean_region(im); b=cv2.GaussianBlur(g,(0,0),1.0); k=max(7,(min(g.shape)//40)|1)
    bh=cv2.morphologyEx(b,cv2.MORPH_BLACKHAT,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(k,k)))
    m=(bh>max(18,filters.threshold_otsu(bh[ok])))&ok; m=morph.remove_small_objects(m,max(25,int(4e-5*g.size)))
    lab=skm.label(m); keep=np.zeros_like(m)
    for r in skm.regionprops(lab):
        if r.major_axis_length>4*max(1.0,r.minor_axis_length) or r.area>4e-4*g.size and r.solidity<0.5: keep[lab==r.label]=True
    sk=morph.skeletonize(keep); L=float(sk.sum())
    return dict(length_px=L,density_per_px=L/max(1,ok.sum()),area_fraction=float(keep.sum()/max(1,ok.sum())),n=int(skm.label(keep).max()),valid_frac=float(ok.mean())),overlay(im,keep)
TECH=dict(pore=pore,particle=particle,fiber=fiber,crack=crack)
