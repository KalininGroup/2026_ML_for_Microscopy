"""Step 01: inspect serial ED TIFFs, detect candidate spots, export pixel and reciprocal coordinates.
Usage: python 01_detect_spots.py raw.zip "CSD_ACSALA33_Acetylsalicylic acid .cif" --out results
Only cell metric is read from CIF; no atom sites or space-group data are used.
"""
import argparse, csv, io, json, re, zipfile
from pathlib import Path
import numpy as np
import tifffile
from scipy.ndimage import gaussian_filter, maximum_filter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

def cell_metric(path):
    tags = ["length_a","length_b","length_c","angle_alpha","angle_beta","angle_gamma"]
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return {tag:float(re.search(r"(?m)^\s*_cell_"+tag+r"\s+([0-9.]+)",text).group(1)) for tag in tags}

def centroid(a,y,x,r):
    cut=a[y-r:y+r+1,x-r:x+r+1]
    yy,xx=np.mgrid[y-r:y+r+1,x-r:x+r+1]
    edge=(abs(xx-x)==r)|(abs(yy-y)==r)
    bg=np.median(cut[edge])
    w=np.maximum(cut-bg,0)
    total=w.sum()
    # Signed aperture integral; positive-only weights are used for centering.
    intensity=float((cut-bg).sum())
    if total<=0: return float(x),float(y),intensity
    return float((xx*w).sum()/total),float((yy*w).sum()/total),intensity

def detect(a, min_response=6., contrast=.35, noise_factor=3.):
    a=a.astype(np.float32)
    smooth=gaussian_filter(a,1.2)
    bg=gaussian_filter(a,5.)
    dog=smooth-bg
    iy,ix=np.unravel_index(smooth.argmax(),a.shape)
    edge_center=not (5<=iy<a.shape[0]-5 and 5<=ix<a.shape[1]-5)
    cx,cy,_=centroid(a,iy,ix,5) if not edge_center else (float(ix),float(iy),0.)
    yy,xx=np.ogrid[:a.shape[0],:a.shape[1]]
    mask=(dog==maximum_filter(dog,size=7)) & (dog>np.maximum(min_response,noise_factor*np.sqrt(np.maximum(bg,1)))) & (dog>contrast*bg) & ((xx-cx)**2+(yy-cy)**2>18**2)
    mask[:6,:]=mask[-6:,:]=False
    mask[:,:6]=mask[:,-6:]=False
    ys,xs=np.nonzero(mask)
    pts=[]
    for y,x in zip(ys,xs):
        px,py,I=centroid(a,y,x,4)
        if I>0: pts.append((px,py,I,float(dog[y,x])))
    return cx,cy,np.array(pts,dtype=float).reshape(-1,4),edge_center

def main():
    p=argparse.ArgumentParser()
    p.add_argument("zip"); p.add_argument("cif");p.add_argument("--out",default="results")
    p.add_argument("--calibration",type=float,default=.00583)
    p.add_argument("--min-response",type=float,default=6.)
    p.add_argument("--contrast",type=float,default=.35)
    p.add_argument("--noise-factor",type=float,default=3.)
    p.add_argument("--limit",type=int,default=0)
    args=p.parse_args(); out=Path(args.out);out.mkdir(parents=True,exist_ok=True)
    metric=cell_metric(args.cif)
    (out/"cell_metric.json").write_text(json.dumps(metric,indent=2))
    counts=[]; previews=[]
    with zipfile.ZipFile(args.zip) as z, open(out/"frames.csv","w",newline="") as fs, open(out/"spots.csv","w",newline="") as ps:
        frames=csv.writer(fs);spots=csv.writer(ps)
        frames.writerow(["frame","width","height","dtype","center_x_px","center_y_px","candidate_count","center_at_edge","quality_heuristic"])
        spots.writerow(["frame","spot_id","x_px","y_px","qx_A^-1","qy_A^-1","q_abs_A^-1","intensity_aperture_counts","dog_response"])
        names=sorted(n for n in z.namelist() if n.lower().endswith((".tif",".tiff")) and not n.startswith("__MACOSX"))
        if args.limit: names=names[:args.limit]
        for j,n in enumerate(names):
            a=tifffile.imread(io.BytesIO(z.read(n)))
            if a.ndim!=2: raise ValueError(f"Expected 2D TIFF: {n}")
            cx,cy,pts,edge=detect(a,args.min_response,args.contrast,args.noise_factor)
            count=len(pts);counts.append(count)
            quality="review_candidate" if count>=8 and not edge else "low_spot_count_or_edge"
            frames.writerow([n,a.shape[1],a.shape[0],str(a.dtype),cx,cy,count,int(edge),quality])
            for k,(x,y,I,s) in enumerate(pts):
                qx=(x-cx)*args.calibration;qy=(cy-y)*args.calibration
                spots.writerow([n,k,x,y,qx,qy,np.hypot(qx,qy),I,s])
            if j<6: previews.append((a,cx,cy,pts,Path(n).name))
            if (j+1)%100==0: print(f"{j+1}/{len(names)}",flush=True)
    if previews:
        fig,axes=plt.subplots(2,3,figsize=(13,9),layout="constrained")
        for ax in axes.flat: ax.axis("off")
        for ax,(a,cx,cy,pts,n) in zip(axes.flat,previews):
            ax.imshow(np.log1p(a),cmap="gray",vmin=0,vmax=8)
            ax.scatter(pts[:,0],pts[:,1],s=30,facecolors="none",edgecolors="#49e7ff",linewidths=.7)
            ax.scatter(cx,cy,c="#ffbd55",marker="+",s=120,linewidths=1.6)
            ax.set_title(f"{n.split('_')[0]} | {len(pts)} candidates",fontsize=10)
            ax.set_xlim(0,a.shape[1]-1);ax.set_ylim(a.shape[0]-1,0)
        fig.suptitle("Serial ED: initial candidate detection | cyan = spots; orange = direct beam")
        fig.savefig(out/"preview.png",dpi=150);plt.close(fig)
    stats={"frames":len(counts),"candidate_spots_total":int(sum(counts)),"frames_at_least_8_candidates":int(sum(c>=8 for c in counts)),"median_candidates":float(np.median(counts)) if counts else None,"calibration_A^-1_per_px":args.calibration,"thresholds":{"min_response":args.min_response,"contrast":args.contrast,"noise_factor":args.noise_factor},"warning":"Heuristic detection only; not validated indexing or quantitative integration. Spot count alone does not establish usability."}
    (out/"summary.json").write_text(json.dumps(stats,indent=2))
    print(json.dumps(stats,indent=2))
if __name__=="__main__": main()
