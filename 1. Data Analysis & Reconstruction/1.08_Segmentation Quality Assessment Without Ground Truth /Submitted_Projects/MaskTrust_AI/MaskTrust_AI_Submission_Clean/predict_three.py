"""MaskTrust AI: score three AI-generated segmentation masks, no expert mask required.

Usage: python predict_three.py --image image.tif --masks a.tif b.tif c.tif
Inputs: grayscale SEM image, 3 integer class maps (0..4), all at native resolution.
Rank scores are relative, NOT calibrated probabilities or estimated Dice.
"""
import argparse
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import ndimage as ndi
from catboost import CatBoostRanker

FEATURE_VERSION='v1.0-native-20261218'
EPS=1e-8

def safe_mean(a): return float(np.mean(a)) if a.size else 0.0

def normalize_image(image):
    a=np.asarray(image,dtype=np.float32)
    lo,hi=np.percentile(a,[1,99])
    return np.clip((a-lo)/max(float(hi-lo),EPS),0,1)

def boundary(m):
    b=np.zeros(m.shape,dtype=bool)
    h=m[:,1:]!=m[:,:-1]; v=m[1:,:]!=m[:-1,:]
    b[:,1:]|=h; b[:,:-1]|=h; b[1:,:]|=v; b[:-1,:]|=v
    return b

def pair_stats(a,b):
    cm=np.bincount((5*a.astype(np.int16)+b).ravel(),minlength=25).reshape(5,5)
    den=cm.sum(axis=0)+cm.sum(axis=1)
    use=den[1:]>0
    macro=float(np.mean(2*np.diag(cm)[1:][use]/den[1:][use])) if use.any() else 1.0
    return macro, float(np.trace(cm)/cm.sum())

def extract_features(image,masks):
    # No labels or identifiers accepted. All operations are symmetric across slots.
    k_masks=len(masks)
    if k_masks not in (3,4): raise ValueError('Three or four candidate masks are required')
    image=np.asarray(image); masks=[np.asarray(m) for m in masks]
    if image.ndim!=2 or not np.isfinite(image).all(): raise ValueError('Expected a finite grayscale image')
    for m in masks:
        if m.shape!=image.shape or not np.issubdtype(m.dtype,np.integer) or m.min()<0 or m.max()>4:
            raise ValueError('All masks must match the image shape and contain integer labels 0-4')
    masks=[m.astype(np.uint8,copy=False) for m in masks]
    a=normalize_image(image)
    smooth=ndi.gaussian_filter(a,1.0)
    grad=np.hypot(ndi.sobel(smooth,axis=0),ndi.sobel(smooth,axis=1))
    gscale=max(float(np.percentile(grad,90)),EPS)
    grad=grad/gscale
    gthreshold=float(np.percentile(grad,90))
    n=a.size
    pair=np.eye(k_masks); acc=np.eye(k_masks)
    for i in range(k_masks):
        for j in range(i+1,k_masks):
            pair[i,j],acc[i,j]=pair_stats(masks[i],masks[j]);pair[j,i]=pair[i,j];acc[j,i]=acc[i,j]
    out=[]
    for i,m in enumerate(masks):
        b=boundary(m)
        ring=ndi.binary_dilation(b,iterations=4)&~b
        local_grad=safe_mean(grad[ring])
        d={'boundary_fraction':float(b.mean()),'boundary_gradient_mean':safe_mean(grad[b]),
           'boundary_gradient_median':float(np.median(grad[b])) if b.any() else 0.,
           'boundary_top_gradient_fraction':safe_mean(grad[b]>=gthreshold),
           'boundary_to_ring_gradient':safe_mean(grad[b])/(local_grad+0.1),
           'consensus_dice_mean':float(np.delete(pair[i],i).mean()),
           'consensus_dice_min':float(np.delete(pair[i],i).min()),
           'consensus_dice_max':float(np.delete(pair[i],i).max()),
           'consensus_pixel_mean':float(np.delete(acc[i],i).mean())}
        # Adjacent-class contacts and across-boundary intensity jumps.
        h0,h1=m[:,:-1],m[:,1:];v0,v1=m[:-1,:],m[1:,:]
        hc=5*np.minimum(h0,h1)+np.maximum(h0,h1)
        vc=5*np.minimum(v0,v1)+np.maximum(v0,v1)
        hcount=np.bincount(hc.ravel(),minlength=25);vcount=np.bincount(vc.ravel(),minlength=25)
        hj=np.bincount(hc.ravel(),weights=np.abs(smooth[:,1:]-smooth[:,:-1]).ravel(),minlength=25)
        vj=np.bincount(vc.ravel(),weights=np.abs(smooth[1:,:]-smooth[:-1,:]).ravel(),minlength=25)
        contacts=hcount+vcount;jumps=hj+vj
        for x in range(5):
            for y in range(x+1,5):
                k=5*x+y
                d[f'contact_{x}_{y}']=float(contacts[k]/n)
                d[f'contrast_{x}_{y}']=float(jumps[k]/max(contacts[k],1))
        # Connected components and class-specific image support.
        for c in range(5):
            region=m==c; area=int(region.sum()); pix=a[region]
            pre=f'c{c}_'
            d[pre+'area']=area/n
            d[pre+'intensity_mean']=safe_mean(pix)
            d[pre+'intensity_std']=float(pix.std()) if area else 0.
            if area:
                comp,nc=ndi.label(region)
                sizes=np.bincount(comp.ravel())[1:]
                d[pre+'components_log']=float(np.log1p(nc))
                d[pre+'largest_fraction']=float(sizes.max()/area)
                d[pre+'tiny_component_fraction']=float(sizes[sizes<20].sum()/area)
                rb=b&region
                d[pre+'boundary_per_area']=float(rb.sum()/area)
                d[pre+'boundary_gradient']=safe_mean(grad[rb])
            else:
                for key in ['components_log','largest_fraction','tiny_component_fraction','boundary_per_area','boundary_gradient']:d[pre+key]=0.
        # Similarity to the pixel-wise agreement of the other candidate masks only.
        others=[masks[j] for j in range(k_masks) if j!=i]
        agree=sum((m==o).astype(np.uint8) for o in others)
        d['consensus_zero_votes']=float((agree==0).mean())
        d['consensus_all_votes']=float((agree==k_masks-1).mean())
        out.append(d)
    return out,pair,acc



def rank_three(image, masks, variant="image_geometry", model_dir=None):
    """Rank candidate masks using the refit model. No reference is accepted."""
    if len(masks) != 3:
        raise ValueError("Exactly three AI candidate masks required")
    model_dir = Path(model_dir) if model_dir else Path(__file__).resolve().parent / "models"
    schema = json.loads((model_dir / "three_mask_schema.json").read_text())
    config = schema["model_variants"][variant]
    rows, _, _ = extract_features(image, masks)
    x = pd.DataFrame(rows)[config["features"]]
    model = CatBoostRanker()
    model.load_model(str(model_dir / config["model"]))
    scores = model.predict(x)
    return pd.DataFrame({"candidate":np.arange(1,4), "rank_score":scores}).sort_values(
        "rank_score", ascending=False, kind="stable").reset_index(drop=True)

def main():
    import tifffile
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",required=True,type=Path)
    parser.add_argument("--masks",required=True,nargs=3,type=Path)
    parser.add_argument("--variant",choices=["image_geometry","combined"],default="image_geometry")
    parser.add_argument("--output",type=Path)
    args=parser.parse_args()
    image=tifffile.imread(args.image)
    masks=[tifffile.imread(p) for p in args.masks]
    result=rank_three(image,masks,args.variant)
    result["mask_file"]=[str(args.masks[i-1]) for i in result.candidate]
    print(result.to_string(index=False))
    if args.output:
        result.to_csv(args.output,index=False)

if __name__=="__main__":
    main()
