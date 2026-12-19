"""Fit real ET-to-SXT rigid placements in physical space. Use ZYX for array coordinates."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
from pathlib import Path
import sys

import cv2
import mrcfile
import numpy as np
from scipy import ndimage as ndi
from scipy.spatial.transform import Rotation
from mapfit import localize

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'rfi/src'))
from hackathon_alignment.compare import check_correlations_3d
from hackathon_alignment.utils import get_mrc_stack

cv2.setNumThreads(1)
G=json.loads((ROOT/'data/geometry.json').read_text())
ENTRIES={e['case']:e for e in reversed(G['entries'])}
FIRST=['Position_016_2','Position_018','Position_032']
SLABS=(10,11,15)
BIN=np.array([2,16,16])
J=np.eye(3)[::-1]
FINE_XY=np.arange(-8,9,1.5)
# ET index -> binned index for exact block center, on voxel-center coordinates.
def pool_to_native():
    m=np.eye(4);m[:3,:3]=np.diag(BIN);m[:3,3]=(BIN-1)/2
    return m

@lru_cache(3)
def xray(s):
    return np.asarray(get_mrc_stack(ROOT/f'cache/xray/{s}.mrc'),np.float32)

@lru_cache(3)
def smooth(s):
    return ndi.gaussian_filter(xray(s),(.65,.8,.8))

@lru_cache(3)
def texture_target(s):
    a=smooth(s)
    return a-ndi.gaussian_filter(a,(0,3.0,3.0))

def et(case):
    return np.load(ROOT/f'cache/et/{case}.npy')

def rotation(yaw,pitch,roll,flip):
    r=Rotation.from_euler('ZYX',[yaw,pitch,roll],degrees=True).as_matrix()
    if flip<0:r=r@np.diag([-1,1,-1])
    return J@r@J

def make_pose(case,s,center,ang,flip,origin):
    e=ENTRIES[case];target=G['xray'][str(s)]
    r=rotation(*ang,flip)
    hi=np.array(e['spacing_A_zyx']);lo=np.array(target['spacing_A_zyx'])
    a=np.eye(4);a[:3,:3]=np.diag(1/lo)@r@np.diag(hi)
    a[:3,3]=np.asarray(center)-a[:3,:3]@((np.array(e['shape'])-1)/2)
    return dict(slab=int(s),target=target['member'],center_zyx=np.asarray(center).tolist(),
                angles_xyz_intrinsic_ZYX_deg=np.asarray(ang).tolist(),flip=int(flip),seed=origin,
                matrix_native_zyx=a.tolist(),matrix_binned_zyx=(a@pool_to_native()).tolist())

def centered_sample(array,coords,spacing):
    loc=coords/np.asarray(spacing)[:,None]+(np.array(array.shape)[:,None]-1)/2
    return ndi.map_coordinates(array,loc,order=1,prefilter=False)

def descriptor(a):
    a=a-a.mean(axis=(-2,-1),keepdims=True)
    return a/(np.linalg.norm(a,axis=(-2,-1),keepdims=True)+1e-10)

def coarse(case,h,s,texture=False):
    # Pitch is isotropic to 5 significant figures for these MRCs.
    spacing=BIN*np.array(ENTRIES[case]['spacing_A_zyx'])/np.array(G['xray'][str(s)]['spacing_A_zyx'])
    dz=max(1,round(h.shape[0]*spacing[0]*.30))
    axis=np.arange(-8,9,2);grid=np.stack(np.meshgrid([-dz,0,dz],axis,axis,indexing='ij')).reshape(3,-1)
    target=texture_target(s) if texture else smooth(s);depths=range(7,target.shape[0]-7,4)
    tops=[]
    for yaw in range(0,360,45):
        for flip in (1,-1):
            rot=rotation(yaw,0,0,flip)
            t=centered_sample(h,rot.T@grid,spacing).reshape(3,len(axis),len(axis)).astype(np.float32)
            t=descriptor(t)
            bank=[]
            for z in depths:
                sheets=[]
                for l,d in enumerate((-dz,0,dz)):
                    layer=np.ascontiguousarray(target[z+d,::2,::2])
                    sheets.append(cv2.matchTemplate(layer,t[l],cv2.TM_CCOEFF_NORMED))
                sim=np.mean(sheets,axis=0)
                # Full tilted field must stay inside the X-ray boundaries.
                sim[:3]=0;sim[-3:]=0;sim[:,:3]=0;sim[:,-3:]=0
                ix=np.unravel_index(np.abs(sim).argmax(),sim.shape)
                bank.append((abs(float(sim[ix])),z,2*ix[0]+8,2*ix[1]+8,yaw,flip))
            tops.extend(sorted(bank,reverse=True)[:3])
    return separated(sorted(tops,reverse=True),3)

def separated(rows,n):
    out=[]
    for item in rows:
        if all(np.linalg.norm(np.subtract(item[1:4],r[1:4]))>12 for r in out):
            out.append(item)
            if len(out)==n:break
    return out

@lru_cache(3)
def registered_map(s):
    links=json.loads((ROOT/f'cache/maps/links{s}.json').read_text())
    e=np.load(ROOT/f'cache/maps/ET{s}-8.npy')
    matrix=np.asarray(links['mosaic_to_electron_map'][0]['xray_to_et8_xy'])
    return cv2.warpAffine(e,matrix[:2],(238,238),flags=cv2.WARP_INVERSE_MAP|cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REPLICATE)

def map_seed(case,h,s):
    spacing=BIN[-1]*ENTRIES[case]['spacing_A_zyx'][-1]/G['xray'][str(s)]['spacing_A_zyx'][-1]
    field=registered_map(s)[14:-14,14:-14]
    rows=localize(h.mean(0),field,[spacing],range(0,360,30),h.shape[-1]*.32)
    return [dict(xy=(np.array(r['center_xy'])+14).tolist(),yaw=r['deg'],flip=r['flip'],ncc=r['ncc']) for r in rows]

def refine(case,h,s,starts,anchors,texture=False):
    spacing=BIN*np.array(ENTRIES[case]['spacing_A_zyx'])/np.array(G['xray'][str(s)]['spacing_A_zyx'])
    depth=(h.shape[0]-1)*spacing[0]
    axis=FINE_XY
    coords=np.stack(np.meshgrid(np.linspace(-.31,.31,5)*depth,axis,axis,indexing='ij')).reshape(3,-1)
    target=texture_target(s) if texture else smooth(s)
    tpl=descriptor(centered_sample(h,coords,spacing).reshape(5,len(axis),len(axis)))
    def score(p,flip):
        loc=rotation(*p[3:],flip)@coords+p[:3,None]
        if np.any(loc.min(1)<1) or np.any(loc.max(1)>np.array(target.shape)-2):return 0.
        v=ndi.map_coordinates(target,loc,order=1,prefilter=False).reshape(tpl.shape)
        return float((tpl*descriptor(v)).sum()/len(tpl))
    seeds=[(np.array([z,y,x,yaw,0,0],float),int(flip),'3D search') for _,z,y,x,yaw,flip in starts]
    for a in anchors:
        x,y=a['xy']; flip=a['flip']
        candidates=[np.array([z,y,x,a['yaw'],0,0],float) for z in range(6,target.shape[0]-6,3)]
        seeds.append((max(candidates,key=lambda p:abs(score(p,flip))),flip,'map chain'))
    fits=[]
    for p,flip,source in seeds:
        value=score(p,flip)
        for step,angle in ((2,16),(1,8),(.5,4)):
            for ax in (0,1,2,3,4,5):
                best=p; vbest=value
                for direction in (-1,1):
                    q=p.copy();q[ax]+=direction*(step if ax<3 else angle)
                    v=score(q,flip)
                    if abs(v)>abs(vbest):best,vbest=q,v
                p,value=best,vbest
        pose=make_pose(case,s,p[:3],p[3:],flip,source)
        pose['fit_signed_ncc']=value
        if anchors:pose['map_distance_xy_vox']=float(min(np.linalg.norm(p[[2,1]]-a['xy']) for a in anchors))
        fits.append(pose)
    return sorted(fits,key=lambda v:abs(v['fit_signed_ncc']),reverse=True)

def evaluate(h,pose):
    ss,diff=check_correlations_3d(xray(pose['slab']),(h.copy(),np.array(pose['matrix_binned_zyx'])))
    if not np.isfinite([ss,diff]).all():raise ValueError('Nonfinite organizer score')
    return dict(ssim=float(ss),difference=float(diff))

def run(case):
    high=et(case)
    # Low-pass to the SXT resolution before matching. Keep the unfiltered data for RFI.
    h=ndi.gaussian_filter(high,(10,1.8,1.8))
    allowed={v['slab'] for v in G['entries'] if v['case']==case}
    pools=[];maps={}
    for s in SLABS:
        anchors=map_seed(case,h,s) if s in allowed else []
        maps[s]=anchors
        pools.extend(refine(case,h,s,coarse(case,h,s),anchors))
    order=sorted(pools,key=lambda v:abs(v['fit_signed_ncc']),reverse=True)
    eligible=[r for r in order if r['slab'] in allowed]
    best=eligible[0];s=best['slab'];p=best['center_zyx'];nz=xray(s).shape[0]
    alt=next(r for r in eligible if r['slab']!=s or np.linalg.norm(np.subtract(p,r['center_zyx']))>=12)
    foreign=next(r for r in order if r['slab'] not in allowed)
    baseline_s=min(allowed)
    base=make_pose(case,baseline_s,(np.array(xray(baseline_s).shape)-1)/2,[0,0,0],1,'fixed center')
    off=p.copy();off[0]+=20 if p[0]<(nz-1)/2 else -20
    wrong=make_pose(case,s,off,best['angles_xyz_intrinsic_ZYX_deg'],best['flip'],'same XY and orientation; 20 SXT voxels in Z')
    poses=dict(candidate=best,baseline=base,wrong_depth=wrong,alternative=alt,other_slab=foreign)
    if len(allowed)>1:poses['other_alias_slab']=next(r for r in eligible if r['slab']!=s)
    for r in poses.values():r['rfi_pooled']=evaluate(high,r)
    d=dict(case=case,source_members=[e['member'] for e in G['entries'] if e['case']==case],
           original_geometry=ENTRIES[case],split='development' if case in FIRST else 'untouched before freeze',
           map_proposals_xy=maps,poses=poses,search_peaks=order)
    path=ROOT/f'results/poses/{case}.json'
    path.write_text(json.dumps(d,indent=2,allow_nan=False))
    print(case, s, best['fit_signed_ncc'], best['rfi_pooled'], flush=True)
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('split',choices=['first','remaining','all'])
    parser.add_argument('--jobs',type=int,default=5)
    parser.add_argument('--redo',action='store_true')
    a=parser.parse_args()
    cases=FIRST if a.split=='first' else sorted(set(ENTRIES)-(set(FIRST) if a.split=='remaining' else set()))
    with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(run,[k for k in cases if a.redo or not (ROOT/f'results/poses/{k}.json').exists()]))
