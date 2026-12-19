"""Estimate planar similarity links on real organizer maps. All matrices here act on XY centers."""
import json
from pathlib import Path
import cv2
import numpy as np
import tifffile
import mrcfile

cv2.setNumThreads(1)
SLABS=(10,11,15)
# Broad tissue windows read off the whole-map overview (fractions of the original mosaic).
MOSAIC_ROI={10:(.53,.44,.845,.74),11:(.52,.40,.845,.735),15:(.53,.34,.86,.69)}


def unit(a):
    a=np.asarray(a,np.float32)
    lo,hi=np.percentile(a,[1,99])
    return np.clip((a-lo)/max(float(hi-lo),1e-10),0,1)


def feature(a):
    a=unit(a)
    a=cv2.GaussianBlur(a,(0,0),.7)-cv2.GaussianBlur(a,(0,0),5)
    return np.ascontiguousarray(a,np.float32)


def localize(source, field, scales, angles, radius, flips=(1,-1), sign='abs', keep=3):
    """Match an inscribed patch at each rotation. Include the patch center in the output affine."""
    src=unit(source); dst=feature(field); rows=[]
    ctr=(np.array(src.shape[::-1])-1)/2
    for sc in scales:
        h=max(3,round(radius*sc))
        if 2*h+1>=min(field.shape):continue
        for deg in angles:
            theta=np.deg2rad(deg)
            rot=np.array([[np.cos(theta),-np.sin(theta)],[np.sin(theta),np.cos(theta)]])
            for flip in flips:
                lin=sc*rot@np.diag([flip,1])
                a=np.c_[lin,np.array([h,h])-lin@ctr]
                templ=feature(cv2.warpAffine(src,a,(2*h+1,2*h+1),flags=cv2.INTER_LINEAR))
                match=cv2.matchTemplate(dst,templ,cv2.TM_CCOEFF_NORMED)
                mi,ma,mip,map_=cv2.minMaxLoc(match)
                val,pt=(mi,mip) if sign=='abs' and abs(mi)>ma else (ma,map_)
                center=(np.array(pt)+h).tolist()
                mat=np.eye(3);mat[:2]=np.c_[lin,np.asarray(center)-lin@ctr]
                rows.append(dict(ncc=float(val),center_xy=center,matrix_xy=mat.tolist(),deg=int(deg),scale=float(sc),flip=flip))
    rows.sort(key=lambda r:abs(r['ncc']),reverse=True)
    picked=[]
    for r in rows:
        if all(np.linalg.norm(np.subtract(r['center_xy'],p['center_xy']))>radius*r['scale']*.65 for p in picked):
            picked.append(r)
            if len(picked)==keep:break
    return picked


def scale_center(s):
    return np.array([[s,0,(s-1)/2],[0,s,(s-1)/2],[0,0,1.]])


def build(s):
    with mrcfile.open(f'cache/xray/{s}.mrc') as m: projection=m.data.mean(0)
    mosaic=tifffile.imread(f'cache/maps/SXT{s}.tif')[...,0]
    h,w=mosaic.shape; x,y,x1,y1=np.rint(np.array(MOSAIC_ROI[s])*[w,h,w,h]).astype(int)
    # Downsample mosaic and ET without distorting their pixel aspect.
    step=4
    mosaic=mosaic[y:y1,x:x1]
    mosaic=cv2.resize(mosaic[:mosaic.shape[0]//step*step,:mosaic.shape[1]//step*step],None,fx=1/step,fy=1/step,interpolation=cv2.INTER_AREA)
    e=tifffile.imread(f'cache/maps/ET{s}.tif')
    e=cv2.resize(e[:e.shape[0]//8*8,:e.shape[1]//8*8],None,fx=.125,fy=.125,interpolation=cv2.INTER_AREA)
    # Projection against the marked mosaic field. Search both in-plane handedness conventions.
    xm=localize(projection,mosaic,[.9,1,1.1],[0,90,180,270],78)
    best=xm[0]; xmap=np.asarray(best['matrix_xy'])
    # Use the mosaic at the located tomogram center to find the homologous tissue on the ET map.
    cx,cy=best['center_xy']; r=min(106,cx,cy,mosaic.shape[1]-1-cx,mosaic.shape[0]-1-cy)
    patch=mosaic[cy-r:cy+r+1,cx-r:cx+r+1]
    me=localize(patch,e,[.64,.8,1,1.2,1.45,1.7],range(0,360,15),r*.68)
    patch_from_m=np.eye(3);patch_from_m[:2,2]=[-cx+r,-cy+r]
    for v in me:v['xray_to_et8_xy']=(np.asarray(v['matrix_xy'])@patch_from_m@xmap).tolist()
    np.save(f'cache/maps/ET{s}-8.npy',e)
    full=scale_center(4);full[:2,2]+=[x,y]
    Path(f'cache/maps/links{s}.json').write_text(json.dumps(dict(slab=s,roi_xyxy=[int(t) for t in (x,y,x1,y1)],xray_to_mosaic_full=(full@xmap).tolist(),projection_to_cropped_mosaic=xm,mosaic_to_electron_map=me),indent=2))
    print(s,best['ncc'],[(round(v['ncc'],3),v['center_xy'],v['scale'],v['deg'],v['flip']) for v in me],flush=True)

if __name__=='__main__':
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(3) as pool:list(pool.map(build,SLABS))
