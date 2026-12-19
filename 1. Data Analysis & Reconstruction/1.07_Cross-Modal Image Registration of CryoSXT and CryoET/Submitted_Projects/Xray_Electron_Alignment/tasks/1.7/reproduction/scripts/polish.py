"""Refit localized texture after removing broad gradients, preserve competing tissue peaks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
from scipy import ndimage as ndi
import json
from register import ROOT,SLABS,FIRST,G,ENTRIES,BIN,et,coarse,refine,evaluate,make_pose,xray,map_seed

def run(case):
    out=ROOT/'results/texture';out.mkdir(exist_ok=True)
    raw=et(case)
    smooth=ndi.gaussian_filter(raw,(10,1.8,1.8))
    # Three SXT voxels in the ET lateral sampling. This removes broad gradients
    # shared by an entire lamella and retains structure on the scale of a few SXT pixels.
    spacing=BIN[-1]*ENTRIES[case]['spacing_A_zyx'][-1]/G['xray']['10']['spacing_A_zyx'][-1]
    h=smooth-ndi.gaussian_filter(smooth,(0,3/spacing,3/spacing))
    allowed={v['slab'] for v in G['entries'] if v['case']==case}
    allowed_maps={str(s):map_seed(case,smooth,s) if s in allowed else [] for s in SLABS}
    bs=min(allowed)
    base=make_pose(case,bs,(np.array(xray(bs).shape)-1)/2,[0,0,0],1,'fixed center')
    initial=dict(case=case,source_members=[e['member'] for e in G['entries'] if e['case']==case],
                 original_geometry=ENTRIES[case],split='development' if case in FIRST else 'untouched before freeze',
                 map_proposals_xy=allowed_maps)
    pool=[]
    for s in SLABS:
        anchors=initial['map_proposals_xy'][str(s)]
        pool.extend(refine(case,h,s,coarse(case,h,s,texture=True),anchors,texture=True))
    pool.sort(key=lambda p:abs(p['fit_signed_ncc']),reverse=True)
    # The selection shortlist contains one map fit and three free fits where available.
    # Preserve the remaining competitive locations for ambiguity checks.
    eligible=[p for p in pool if p['slab'] in allowed]
    shortlist=eligible[:3]
    mp=next((p for p in eligible if p['seed']=='map chain'),None)
    if mp is not None and mp not in shortlist:shortlist.append(mp)
    for p in shortlist:p['rfi_pooled']=evaluate(raw,p)
    best=max(shortlist,key=lambda p:p['rfi_pooled']['ssim'])
    s=best['slab'];center=best['center_zyx']
    alt=next(p for p in eligible if p['slab']!=s or np.linalg.norm(np.subtract(center,p['center_zyx']))>=12)
    foreign=next(p for p in pool if p['slab'] not in allowed)
    off=center.copy();off[0]+=20 if center[0]<(xray(s).shape[0]-1)/2 else -20
    wrong=make_pose(case,s,off,best['angles_xyz_intrinsic_ZYX_deg'],best['flip'],'same XY and orientation; 20 SXT voxels in Z')
    poses=dict(candidate=best,baseline=base,wrong_depth=wrong,alternative=alt,other_slab=foreign)
    if len(allowed)>1:poses['other_alias_slab']=next(r for r in eligible if r['slab']!=s)
    for p in poses.values():
        if 'rfi_pooled' not in p:p['rfi_pooled']=evaluate(raw,p)
    initial.update(poses=poses,search_peaks=pool,selection='largest pooled RFI SSIM among leading three localized texture fits and leading map route',shortlist=shortlist)
    (out/f'{case}.json').write_text(json.dumps(initial,indent=2,allow_nan=False))
    print(case,best['rfi_pooled'],flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('split',choices=['first','remaining','all']);p.add_argument('--jobs',type=int,default=5)
    a=p.parse_args();cases=FIRST if a.split=='first' else sorted(set(ENTRIES)-(set(FIRST) if a.split=='remaining' else set()))
    with ProcessPoolExecutor(a.jobs) as pool:list(pool.map(run,cases))
