"""Faith: reference-free audit of one grayscale image or volume and supplied masks."""
from pathlib import Path
import argparse,csv,json,zipfile,io,shutil,tempfile
import numpy as np
from PIL import Image
from faith_core import make_evidence,measure,review,METRICS

def inspect(p):
    if p.suffix.lower()==".npy":
        return tuple(np.load(p,mmap_mode="r",allow_pickle=False).shape)
    with Image.open(p) as t:
        w,h=t.size
        return (t.n_frames,h,w) if t.n_frames>1 else (h,w)

def load(p,window):
    if p.suffix.lower()==".npy":
        return np.asarray(np.load(p,mmap_mode="r",allow_pickle=False)[window])
    with Image.open(p) as t:
        xy=(window[-1].start,window[-2].start,window[-1].stop,window[-2].stop)
        if len(window)==2:
            return np.asarray(t.crop(xy)).copy()
        frames=[]
        for z in range(window[0].start,window[0].stop):
            t.seek(z)
            frames.append(np.asarray(t.crop(xy)).copy())
        return np.stack(frames)

def parse_mask(item):
    if "=" not in item:
        return Path(item).name,Path(item)
    label,path=item.split("=",1)
    return label,Path(path)

def csv_out(path,fields,rows):
    with path.open("w",newline="",encoding="utf-8") as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("image",type=Path,help="Grayscale TIFF, multipage TIFF, or NumPy array.")
    p.add_argument("--mask",action="append",required=True,help="TIFF or NPY mask. Use ID=PATH when names repeat.")
    p.add_argument("--out",type=Path,required=True)
    p.add_argument("--window",type=int,nargs="+",help="Start and stop for each axis, in reader order Y X or Z Y X; stops excluded.")
    p.add_argument("--full",action="store_true",help="Use full field, including full 3D volume. Higher memory use.")
    a=p.parse_args()
    shape=inspect(a.image)
    if len(shape) not in (2,3):
        p.error("expected a single grayscale 2D image or a Z,Y,X volume")
    if a.window and a.full:p.error("choose --window or --full")
    if a.window and len(a.window)!=2*len(shape):p.error("--window needs two indices per axis")
    out=a.out
    if a.window:
        pairs=list(zip(a.window[::2],a.window[1::2]))
    elif a.full or len(shape)==2:
        pairs=[(0,n) for n in shape]
    else:
        sz=[min(s,n) for s,n in zip((40,256,256),shape)]
        pairs=[((n-k)//2,(n-k)//2+k) for k,n in zip(sz,shape)]
    if not all(0<=lo<hi<=n and hi-lo>=8 for (lo,hi),n in zip(pairs,shape)):
        p.error("window must be in bounds and at least eight samples wide in every dimension")
    window=tuple(slice(lo,hi) for lo,hi in pairs)
    specs=[parse_mask(s) for s in a.mask]
    if any(not label for label,_ in specs) or len({label for label,_ in specs})!=len(specs):
        p.error("mask IDs must be nonempty and distinct; use --mask ID=PATH")
    for label,path in specs:
        if inspect(path)!=shape:p.error(f"size mismatch for {label}")
    raw=load(a.image,window)
    if raw.ndim!=len(shape) or not np.isfinite(raw).all():
        p.error("image must be scalar grayscale, with no NaN or infinite pixels")
    ev=make_evidence(raw)
    scores=[];revs=[]
    for label,path in specs:
        mask=load(path,window)
        if mask.shape!=raw.shape or mask.dtype.kind not in "iub" or (mask<0).any():
            p.error(f"{label}: expected aligned nonnegative integer label IDs; background is 0")
        scores.append(dict(file=label,**dict(zip(METRICS,measure(ev,mask)))))
        for priority,row in enumerate(review(ev,mask),1):
            absolute=[int(u+v[0]) for u,v in zip(row["origin"],pairs)]
            revs.append(dict(file=label,priority=priority,x=absolute[-1],y=absolute[-2],
                             z=absolute[-3] if len(absolute)==3 else "",tile=row["tile"],
                             score=row["score"],check=row["check"]))
    scores.sort(key=lambda r:(r["baseline"] is None,-(r["baseline"] or 0),r["file"]))
    detail=[]
    for key in METRICS:
        good=sorted((r[key] for r in scores if r[key] is not None),reverse=True)
        rank={}
        for i,v in enumerate(good,1):rank.setdefault(v,i)
        detail.extend(dict(file=r["file"],metric=key,score=r[key],rank=rank.get(r[key])) for r in scores)
    out.mkdir(parents=True,exist_ok=True)
    csv_out(out/"ranking.csv",["file"],[{"file":r["file"]} for r in scores if r["baseline"] is not None])
    csv_out(out/"metric-ranks.csv",["file","metric","score","rank"],detail)
    csv_out(out/"review-locations.csv",["file","priority","x","y","z","tile","score","check"],revs)
    meta=dict(image=a.image.name,shape=shape,window=pairs,candidate_masks=len(scores),
              scored_masks=sum(r["baseline"] is not None for r in scores),
              unscorable=[r["file"] for r in scores if r["baseline"] is None],
              note="No mask was edited. Heuristic image-evidence ranks, not accuracy probabilities.")
    (out/"audit.json").write_text(json.dumps(meta,indent=2)+"\n")
    print(json.dumps(meta))

if __name__=="__main__":main()


