"""Post hoc diagnostics of selective risk. No training or tuning.
Francisco Angulo de Lafuente, MIT. Run as python -m supplement.diagnostics.
"""
import bootstrap_paths
from pathlib import Path
import numpy as np
from scipy.ndimage import maximum_filter, minimum_filter
from scipy.spatial.distance import cdist
from collections import Counter, defaultdict
import argparse, csv, hashlib, json
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.run import write_csv
from atoms_challenge.metrics import pooled
from study.model import ARMS
from study.analysis import dump

def read(path):
    with Path(path).open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def scores(folder):
    rows=read(folder/'images.csv')
    for r in rows:
        for k in ('tp','fp','fn'):r[k]=int(r[k])
        for k in ('f1','precision','recall','matched_distance_sum_px',*['s_'+a for a in ARMS]):
            r[k]=float(r[k])
    assert [r['image_id'] for r in rows]==sorted(r['image_id'] for r in rows)
    return rows

def analyze_transfer(source,folder,extra):
    """Import each row by image key and check original arrays and pixel sizes."""
    import h5py
    from atoms_challenge.prepare import load_names,WEI_AUDITED_SHA256
    base=source/'wei'
    original=source/'raw'/'wei_atom.h5'
    with original.open('rb') as f:assert hashlib.file_digest(f,'sha256').hexdigest()==WEI_AUDITED_SHA256
    rows=scores(folder)
    look={v['image_id']:i for i,v in enumerate(rows)}
    allmeta=[]
    with h5py.File(original,'r') as f:
        t=f['metadata/table']
        s=load_names(t.attrs['values_block_1_kind']);n=load_names(t.attrs['values_block_0_kind'])
        info={}
        for record in t:
            vals=dict(zip(s,[v.decode().rstrip('\0') for v in record['values_block_1']]))
            vals.update(dict(zip(n,map(float,record['values_block_0']))))
            info[vals['key']]=vals
        for r in read_manifest(base):
            k=r['image_id'][4:];m=info[k]
            img,ref=read_sample(base,r)
            assert m['Type'].lower().startswith('exp')
            assert np.array_equal(img,f['raw'][k][()].astype('float32'))
            assert np.array_equal(ref,f['coords'][k][()])
            if r['pixel_size_nm']:assert abs(float(r['pixel_size_nm'])*1000-m['pixelsize_pm'])<1.e-10
            i=look[r['image_id']]
            v=rows[i]
            if v['mean_error_nm']:
                assert np.isclose(float(v['mean_error_px'])*float(r['pixel_size_nm']),float(v['mean_error_nm']))
            v['stratum']=m['Material_orientation']
            allmeta.append(dict(image_id=r['image_id'],material_orientation=m['Material_orientation'],height=img.shape[0],
                                width=img.shape[1],n_ref=len(ref),pm_per_px=m['pixelsize_pm'],
                                group_id=r['group_id'],mean_error_px=v['mean_error_px'],mean_error_nm=v['mean_error_nm']))
        for i in range(145,155):
            k=f'{i:04d}'
            assert np.array_equal(f['raw'][k][()],f['raw']['0144'][()]) and ('wei-'+k) not in look
    assert len(rows)==len(allmeta)==94
    write_csv(extra/'calibration.csv',allmeta)
    return rows

def analyse(folder,extra,source):
    stage=folder.name
    extra.mkdir(exist_ok=True,parents=True)
    if stage=='wei':
        rows=analyze_transfer(source,folder,extra)
    else:
        rows=scores(folder)
        for r in rows:r['stratum']=r['noise_level']
    n=len(rows)
    groups=defaultdict(list)
    for i,r in enumerate(rows):groups[r['stratum']].append(i)
    kept={}
    mask={}
    with np.load(folder/'columns.npz',allow_pickle=False) as nd:
        ii=nd['image_index'];bad=1-nd['matched'];number=nd['column']
        xy=nd['xy'];refid=nd['ref_index'];scores_pt={a:nd[a] for a in ARMS}
    cuts=np.r_[0,np.bincount(ii,minlength=n).cumsum()]
    strat=[]
    errors={}
    for arm in ARMS:
        rank=sorted(range(n),key=lambda i:(-rows[i]['s_'+arm],rows[i]['image_id']))
        keep=set(rank[:(n+1)//2]);kept[arm]=keep
        miss={i for i in keep if rows[i]['f1']<.8}
        errors[arm]=sorted(rows[i]['image_id'] for i in miss)
        mask[arm]=np.zeros(len(bad),bool)
        j=np.lexsort((number,ii,-scores_pt[arm]))
        mask[arm][j[len(j)-len(j)//10:]]=True
        for name,ids in sorted(groups.items()):
            data=[rows[i] for i in ids]
            gids={r['group_id'] for r in data}
            ranked=sorted(ids,key=lambda i:(-rows[i]['s_'+arm],rows[i]['image_id']))
            local=ranked[:(len(ids)+1)//2]
            m=np.isin(ii,ids)&mask[arm]
            strat.append(dict(stratum=name,arm=arm,groups=len(gids),**pooled(data),
                          failures=sum(v['f1']<.8 for v in data),
                          retained_global=sum(i in keep for i in ids),
                          failures_retained_global=sum(i in miss for i in ids),
                          accepted_local=len(local),failures_retained_local=sum(rows[i]['f1']<.8 for i in local),
                          flagged_points_global=int(m.sum()),flagged_unmatched_global=int(bad[m].sum()),
                          flagged_matched_global=int((1-bad[m]).sum())))
    failures=[];keeps=[]
    for i,r in enumerate(rows):
        sl=slice(cuts[i],cuts[i+1])
        mismatch=(mask['pixelflow'][sl]!=mask['patch'][sl])
        b=bad[sl]
        pf=mismatch&mask['pixelflow'][sl];ab=mismatch&mask['patch'][sl]
        entry=dict(image_id=r['image_id'],stratum=r['stratum'],group_id=r['group_id'],
                 tp=r['tp'],fp=r['fp'],fn=r['fn'],f1=r['f1'],failure=int(r['f1']<.8),
                 **{'kept_'+k:int(i in kept[k]) for k in ARMS},
                 unmatched_pf_only=int(b[pf].sum()),matched_pf_only=int((1-b[pf]).sum()),
                 unmatched_patch_only=int(b[ab].sum()),matched_patch_only=int((1-b[ab]).sum()))
        keeps.append(entry)
        if r['f1']<.8 and i in kept['pixelflow']:
            failures.append(entry)
    write_csv(extra/'strata.csv',strat)
    write_csv(extra/'review_cases.csv',keeps)
    details=dict(views=n,groups=len({v['group_id'] for v in rows}),strata=len(groups),
                 point_flags=len(bad)//10,failures_total=sum(r['f1']<.8 for r in rows),
                 views_in_both_halves=len(kept['pixelflow']&kept['patch']),
                 same_failures_patch_pixelflow=errors['patch']==errors['pixelflow'],
                 retained_failures={a:len(v) for a,v in errors.items()},
                 retained_failures_pf=errors['pixelflow'],
                 retained_failures_no_false_positive=sum(r['fp']==0 for r in failures),
                 affected_groups=len(set(r['group_id'] for r in failures)),
                 total_missed_in_retained_failures=sum(r['fn'] for r in failures),
                 stratified_n=sum(r['accepted_local'] for r in strat if r['arm']=='confidence'),
                 stratified_failures={a:sum(r['failures_retained_local'] for r in strat if r['arm']==a) for a in ARMS})
    if stage=='test':
        records={r['image_id']:r for r in read_manifest(source/'ladder')}
        fallback=[]
        # This is a geometric audit of the detector, not a causal model of the specimen.
        for item in failures:
            rid=item['image_id'];i=next(ix for ix,r in enumerate(rows) if r['image_id']==rid)
            sl=slice(cuts[i],cuts[i+1])
            arr,lab=read_sample(source/'ladder',records[rid])
            scaled=(arr-np.percentile(arr,1))/max(np.ptp(np.percentile(arr,[1,99])),1e-12)
            candidates=(scaled>.25)&(scaled==maximum_filter(scaled,size=9))&(scaled-minimum_filter(scaled,size=9)>1.e-8)
            grid=np.argwhere(candidates)[:,::-1]
            clos=cdist(lab,lab,metric='chebyshev')
            np.fill_diagonal(clos,np.inf)
            to_raw=cdist(lab,xy[sl]).min(1)
            to_grid=cdist(lab,grid).min(1)
            matched=set(refid[sl])
            for k,(x,y) in enumerate(lab):
                fallback.append(dict(image_id=rid,reference=k,x=x,y=y,matched=int(k in matched),
                      nearest_reference_chebyshev_px=clos[k].min(),nearest_grid_candidate_px=to_grid[k],
                      nearest_detection_px=to_raw[k]))
        write_csv(extra/'missed_references.csv',fallback)
        missed=[f for f in fallback if not f['matched']]
        assert len(missed)==details['total_missed_in_retained_failures']
        details['misses_without_grid_peak_2px']=sum(int(f['nearest_grid_candidate_px']>2.) for f in missed)
        details['misses_near_another_ref_4px_square']=sum(int(f['nearest_reference_chebyshev_px']<=4.) for f in missed)
        details['misses_without_detection_2px']=sum(int(f['nearest_detection_px']>2.) for f in missed)
    dump(extra/'diagnostics.json',details)
    print(stage,json.dumps({k:v for k,v in details.items() if k!='retained_failures_pf'},ensure_ascii=False))

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('stage',choices=['pilot','test','experimental','wei'])
    ap.add_argument('--data',default='data',type=Path)
    ap.add_argument('--results',default='out',type=Path)
    ap.add_argument('--extra',default='extra',type=Path)
    a=ap.parse_args()
    analyse(a.results/a.stage,a.extra/a.stage,a.data)

