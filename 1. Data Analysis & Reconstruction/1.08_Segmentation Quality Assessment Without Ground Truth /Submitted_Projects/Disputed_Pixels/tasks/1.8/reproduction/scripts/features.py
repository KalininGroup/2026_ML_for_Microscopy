"""Image-only inference inputs. Each feature row describes one anonymous candidate."""
import argparse
import csv
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2 as cv
import numpy as np
import tifffile as tif

from extract import ROOT, SEM, SETS, ARCHIVES
from zipfile import ZipFile

cv.setNumThreads(1)
DEV = {'cryo': ['CryoET008','CryoET020','CryoET024'], 'placenta': ['WL011']}
RESERVED = {'cryo': ['CryoET030','CryoET042'], 'placenta': ['WL019']}
BLOCK = 16
EPS = 1e-8

from functools import lru_cache

@lru_cache(None)
def inventory():
    records = {}
    for ds, archive in SETS.items():
        with ZipFile(ARCHIVES/archive) as z:
            paths = [ROOT/'cache'/ds/Path(n).parent.name/Path(n).name for n in z.namelist()
                     if n.lower().endswith(('.tif','.tiff')) and not Path(n).name.startswith('.')]
        images = sorted(p for p in paths if p.parent.name=='image')
        for image in images:
            case = image.stem
            masks = sorted(p for p in paths if p.parent.name=='segmentations' and p.name.startswith(case+'_pred_'))
            assert len(masks)=={'cryo':8,'placenta':10}[ds]
            records[case] = (ds,case,image,{p.name:p for p in masks},case)
    with (SEM/'data.csv').open() as f:
        for r in csv.DictReader(f):
            case = r['image_id']
            records[case] = ('sem',case,SEM/r['image'],{k:SEM/r['label_'+k] for k in 'ABCD'},Path(r['image']).parts[2])
    return records

def split(ds,case,group):
    if ds=='sem':
        return 'reserved' if group in ('batch_06','batch_07') else 'development'
    if case in DEV[ds]: return 'development'
    return 'reserved' if case in RESERVED[ds] else 'unlabeled'

def read_stack(p, zs):
    with tif.TiffFile(p) as f:
        return np.stack([f.pages[int(z)].asarray() for z in zs])

def image_fields(raw):
    a=raw.astype('f')
    lo,hi=np.percentile(a.ravel()[::8],[1,99])
    a=np.clip((a-np.float32(lo))/np.float32(max(hi-lo,EPS)),0,1)
    smooth=cv.GaussianBlur(a,(0,0),1.3)
    broad=cv.GaussianBlur(a,(0,0),4)
    def gradient(im):
        return cv.magnitude(cv.Sobel(im,cv.CV_32F,1,0),cv.Sobel(im,cv.CV_32F,0,1))
    g=gradient(smooth); g/=max(g.mean(),EPS)
    h=gradient(broad); h/=max(h.mean(),EPS)
    return smooth,broad,g,h

def boundary(mask):
    return cv.dilate(mask,None)!=cv.erode(mask,None)

def mean_at(image, index):
    return float(image[index].mean()) if index.any() else 0.

def map_blocks(x):
    h,w=x.shape
    return cv.resize(x,((w+BLOCK-1)//BLOCK,(h+BLOCK-1)//BLOCK),interpolation=cv.INTER_AREA)

def components(mask):
    n,_,s,_=cv.connectedComponentsWithStats(mask,connectivity=8)
    sizes=s[1:,cv.CC_STAT_AREA]
    return [n-1,float(sizes.max(initial=0)),np.sum(sizes<12),np.sum(np.sqrt(sizes))]

def volume_features(mask, fields):
    totals=np.zeros(16,dtype=float); maps=[]; occupancy=[]
    for m,(a,b,g,h) in zip(mask,fields):
        m=(m!=0).astype('B')
        fg=m!=0; edge=boundary(m); n=int(edge.sum()); area=int(fg.sum())
        outside=(cv.dilate(m,None,iterations=3)!=0)&~fg
        inner=fg&(cv.erode(m,None,iterations=2)==0)
        nc,mx,tiny,sqrt_area=components(m)
        totals += [n,g[edge].sum(),h[edge].sum(),np.minimum(g[edge],3).sum(),
                   (a-b)[edge].sum(),a[inner].sum(),inner.sum(),a[outside].sum(),
                   outside.sum(),a[fg].sum(),area,nc,mx,tiny,sqrt_area,(g[edge]<.5).sum()]
        occupancy.append(area)
        maps.append(map_blocks((edge/(1+g)).astype('f')))
    n,sg,sh,clip,band,si,ni,so,no,sf,area,nc,mx,tiny,roots,weak=totals
    inner=si/max(1,ni); outer=so/max(1,no); inside=sf/max(1,area)
    f=dict(support=sg/max(1,n),broad_support=sh/max(1,n),clipped=clip/max(1,n),
           band=band/max(1,n),inner_outer=inner-outer,fg_outer=inside-outer,
           intensity=inside,area_fraction=area/mask.size,perimeter_area=n/max(1,area),
           count=nc/len(mask),area_per_component=area/max(1,nc),largest_share=mx/max(1,area),
           tiny_share=tiny/max(1,nc),roundness=roots/max(1,n),weak_share=weak/max(1,n),
           coverage=np.mean(np.array(occupancy)>0),area_variation=np.std(occupancy)/max(1,np.mean(occupancy)))
    return f,np.stack(maps)

def sem_features(mask,others,fields,disagree):
    a,b,g,h=fields
    edge=boundary(mask)
    unique=np.logical_and.reduce([mask!=o for o in others])
    near=cv.dilate(disagree.astype('B'),None,iterations=2)>0
    local=edge&near
    f=dict(support=mean_at(g,edge),broad_support=mean_at(h,edge),
           edit_support=mean_at(g,local),edit_broad=mean_at(h,local),
           unique_pixels=unique.sum(),unique_fraction=unique.sum()/max(1,disagree.sum()),
           edit_perimeter=local.sum(),disagreement=disagree.sum(),band=mean_at(np.abs(a-b),local))
    for label in range(5):
        fg=(mask==label)
        edited=(unique&fg).astype('B')
        nc,mx,tiny,root=components(edited)
        f.update({f'{label}_{k}':v for k,v in dict(area=fg.sum(),edits=edited.sum(),components=nc,
                  largest=mx,tiny=tiny,roots=root,edge=mean_at(g,local&fg),
                  brightness=mean_at(a,fg&disagree)).items()})
    n,mx,tiny,root=components(unique.astype('B'))
    f.update(components=n,largest=mx,tiny=tiny,roots=root)
    # Multiclass junctions capture changes in which materials meet.
    classes=sum((cv.dilate((mask==v).astype('B'),None,iterations=2)>0).astype('B') for v in np.unique(mask))
    f.update(junctions=np.sum((classes>=3)&near),unique_junctions=np.sum((classes>=3)&unique))
    risk=(local+.25*edge+.75*unique)/(1+g)
    return f,map_blocks(risk.astype('f'))[None]

def pair_context(masks, fields):
    """Describe the nearest editing alternative and its direction using only pixels."""
    a,b,g,h=fields
    edges={k:boundary(m) for k,m in masks.items()}
    material={}
    for k,m in masks.items():
        total=0;holes=0;rough=0
        for label in np.unique(m):
            region=(m==label).astype('B')
            contours,hierarchy=cv.findContours(region,cv.RETR_CCOMP,cv.CHAIN_APPROX_SIMPLE)
            total+=len(contours)
            if hierarchy is not None: holes+=int((hierarchy[0,:,3]>=0).sum())
            rough+=sum(len(c) for c in contours)
        material[k]=(total,holes,rough)
    incident={k:[] for k in masks}
    from itertools import combinations
    for i,j in combinations(masks,2):
        change=masks[i]!=masks[j]
        nc,mx,tiny,root=components(change.astype('B'))
        size=int(change.sum())
        around=cv.dilate(change.astype('B'),None,iterations=2)!=0
        junctions=sum((cv.dilate((masks[i]==c).astype('B'),None)>0)|
                      (cv.dilate((masks[j]==c).astype('B'),None)>0)
                      for c in np.union1d(masks[i],masks[j]))
        cost=2*nc+int(np.sum((junctions>=3)&change))
        for k,o in ((i,j),(j,i)):
            local=edges[k]&around
            other=edges[o]&around
            v=dict(cost=cost,count=nc,size=size,largest=mx,tiny=tiny,roots=root,
                   contour_delta=material[k][0]-material[o][0],
                   hole_delta=material[k][1]-material[o][1],
                   vertex_delta=material[k][2]-material[o][2],
                   support_delta=mean_at(g,local)-mean_at(g,other),
                   length_delta=int(local.sum())-int(other.sum()))
            incident[k].append(v)
    out={}
    for k,options in incident.items():
        # Resolve descriptor ties with descriptor content, never enumeration order.
        ordered=sorted(options,key=lambda d:(d['cost'],d['size'],tuple(d.values())))
        out[k]={f'pair{n}_{key}':v for n,opt in enumerate(ordered) for key,v in opt.items()}
        out[k].update(contours=material[k][0],holes=material[k][1],vertices=material[k][2])
    return out

def process(record,reverse=False,force=False):
    ds,case,image,maskpaths,group=record
    folder=ROOT/'cache/features'/ds
    folder.mkdir(exist_ok=True,parents=True)
    file=folder/(case+'.json')
    if file.exists() and not (force or reverse):
        if ds!='sem' or 'pair0_cost' in json.loads(file.read_text())['rows'][0]['f']: return
    with tif.TiffFile(image) as tf:
        shape=tf.series[0].shape
    nz=shape[0] if ds!='sem' else 1
    zs=np.unique(np.linspace(0,nz-1,min(nz,32 if ds=='cryo' else 48),dtype=int))
    fields=[image_fields(a) for a in read_stack(image,zs)]
    items=list(maskpaths.items())
    if reverse: items.reverse()
    if ds=='sem':
        masks={k:tif.imread(p) for k,p in items}
        pair=pair_context(masks,fields[0])
        disagree=np.maximum.reduce(list(masks.values()))!=np.minimum.reduce(list(masks.values()))
    rows=[]; maps={}
    for k,p in items:
        if ds=='sem':
            m=masks[k]; f,risk=sem_features(m,[v for j,v in masks.items() if j!=k],fields[0],disagree);f.update(pair[k])
        else:
            m=read_stack(p,zs)
            assert m.shape==(len(zs),*shape[-2:]), (p,m.shape,shape)
            f,risk=volume_features(m,fields)
        rows.append(dict(id=k,f={a:float(v) for a,v in f.items()},digest=hashlib.sha256(m.tobytes()).hexdigest()))
        maps[k]=risk.astype('float16')
    result=dict(dataset=ds,case=case,group=group,split=split(ds,case,group),shape=shape,z=zs.tolist(),rows=rows)
    if reverse:
        saved=json.loads(file.read_text())
        assert sorted(rows,key=lambda x:x['id'])==sorted(saved['rows'],key=lambda x:x['id'])
        receipt=ROOT/'logs/raw-reversal'/ds/(case+'.ok');receipt.parent.mkdir(parents=True,exist_ok=True)
        receipt.write_text(case+'\n')
        return
    np.savez_compressed(folder/(case+'.npz'),**maps)
    tmp=file.with_suffix('.tmp');tmp.write_text(json.dumps(result));tmp.replace(file)

if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['3d','sem','first3d','firstsem','all'])
    p.add_argument('--jobs',type=int,default=5)
    p.add_argument('--reverse',action='store_true');p.add_argument('--force',action='store_true')
    a=p.parse_args()
    records=inventory().values()
    if a.stage in ('3d','first3d'): records=[r for r in records if r[0]!='sem']
    if a.stage in ('sem','firstsem'): records=[r for r in records if r[0]=='sem']
    if a.stage=='first3d': records=[r for r in records if r[1] in DEV[r[0]]+(['WL001'] if r[0]=='placenta' else [])]
    if a.stage=='firstsem': records=[r for r in records if split(r[0],r[1],r[-1])=='development']
    from functools import partial
    with ProcessPoolExecutor(a.jobs) as pool:
        for _ in pool.map(partial(process,reverse=a.reverse,force=a.force),records): pass
    print('Feature pass completed:',a.stage,'reverse' if a.reverse else 'forward')
