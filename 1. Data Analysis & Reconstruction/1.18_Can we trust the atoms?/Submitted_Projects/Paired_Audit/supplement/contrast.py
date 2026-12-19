"""Paired enhancement stress test. See contrast.md. No fitting.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
from __future__ import annotations
import bootstrap_paths
from pathlib import Path
import argparse, csv, time, collections, math
import numpy as np
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.run import write_csv, evaluate
from atoms_challenge.metrics import match_coordinates, pooled, selective_curve
from atoms_challenge.baseline import predict
from study.pipeline import sha, load_json, audit_source, export_csv
from study.analysis import dump

def table(p):
    with p.open(encoding='utf-8-sig',newline='') as f:
        return list(csv.DictReader(f))

def sign(v):
    return 'down' if v<0 else 'up' if v>0 else 'same'

def transition(raw,sm):
    # F1 denominators are compared as integers to avoid roundoff in ties.
    def ratio(m):
        a,b = 2*m['tp'],m['fp']+m['fn']
        return (a,a+b) if a+b else (1,1)
    x,y=ratio(raw)
    a,b=ratio(sm)
    return sign(a*y-b*x)

def collate(n, idx, err):
    use=idx>=0
    d=np.full(n,np.nan)
    assert np.isfinite(err[use]).all() and np.isnan(err[~use]).all()
    assert len(set(idx[use]))==use.sum() and (idx[use]<n).all()
    d[idx[use]]=err[use]
    return d

def statistics(r, sm):
    def one(name, rows):
        m=[dict(tp=x[name+'_tp'], fp=x[name+'_fp'], fn=x[name+'_fn'],
                matched_distance_sum_px=x[name+'_sum_px']) for x in rows]
        return dict(**pooled(m),failures=sum(x[name+'_f1']<.8 for x in rows))
    result=dict(images=len(r),groups=len({v['group_id'] for v in r}))
    for name in ('raw','gaussian'):
        result[name]=one(name,r)
    for k in ('both','raw_only','gaussian_only','neither','closer','unchanged','further'):
        result[k]=sum(q[k] for q in r)
    result['references']=sum(result[k] for k in ('both','raw_only','gaussian_only','neither'))
    for name in ('raw','gaussian'):
        assert result[name]['tp']==result['both']+result[name+'_only']
        assert result[name]['tp']+result[name]['fn']==result['references']
        result[name]['common_mean_px']=(math.fsum(q[name+'_common_sum_px'] for q in r)/result['both']
                                         if result['both'] else None)
    if sm is not None:
        for i,name in enumerate(('raw','gaussian')):
            a=sm[:,i]
            valid=np.isfinite(a)
            both=np.isfinite(sm).all(axis=1)
            result[name]['common_median_px']=float(np.median(a[both])) if both.any() else None
            result[name]['median_error_px']=float(np.median(a[valid])) if valid.any() else None
        changes=sm[both,1]-sm[both,0]
        result['median_paired_error_change_px']=float(np.median(changes)) if len(changes) else None
    result['common_change_px']=(result['gaussian']['common_mean_px']-result['raw']['common_mean_px']
                                if result['both'] else None)
    result['f1_change']=result['gaussian']['f1']-result['raw']['f1']
    result['image_counts']={e:{f:sum(v['error_change']==e and v['detection_change']==f for v in r)
                       for f in ('down','same','up')} for e in ('down','same','up','undefined')}
    result['lower_common_error']=sum(result['image_counts']['down'].values())
    result['lower_F1_among_lower_error']=result['image_counts']['down']['down']
    result['new_failures']=sum(v['gaussian_f1']<.8<=v['raw_f1'] for v in r)
    result['recovered']=sum(v['raw_f1']<.8<=v['gaussian_f1'] for v in r)
    assert result['gaussian']['failures']==result['raw']['failures']+result['new_failures']-result['recovered']
    return result

def interval(rows, n=4000, seed=1182026):
    groups,group_id=np.unique([r['group_id'] for r in rows],return_inverse=True)
    m=len(groups)
    draws=np.random.Generator(np.random.PCG64(seed)).multinomial(m,np.full(m,1/m),n)
    def total(fn):
        return draws@np.bincount(group_id,weights=[fn(r) for r in rows],minlength=m)
    def f1(a):
        u=total(lambda v:2*v[a+'_tp'])
        t=u+total(lambda v:v[a+'_fn']+v[a+'_fp'])
        return np.divide(u,t,out=np.ones(n),where=t>0)
    def ci(a):
        finite=a[np.isfinite(a)]
        return dict(defined=len(finite),undefined=n-len(finite),
                    limits=np.quantile(finite,[.025,.975]).tolist() if len(finite) else None)
    b=total(lambda r:r['both'])
    d=total(lambda r:r['gaussian_common_sum_px']-r['raw_common_sum_px'])
    dm=np.divide(d,b,out=np.full(n,np.nan),where=b>0)
    failures=total(lambda r:int(r['gaussian_f1']<.8)-int(r['raw_f1']<.8))
    return dict(groups=m,replicates=n,seed=seed,pooled_f1=ci(f1('gaussian')-f1('raw')),
                common_mean_px=ci(dm),failure_fraction=ci(failures/total(lambda r:1)))

def smooth_summary(xy,truth):
    pairs,dist=match_coordinates(xy,truth,2.)
    n=len(pairs)
    label=np.full(len(xy),-1,dtype=np.int32)
    error=np.full(len(xy),np.nan)
    label[pairs[:,0]]=pairs[:,1]
    error[pairs[:,0]]=dist
    fp,fn=len(xy)-n,len(truth)-n
    f1=2*n/(2*n+fp+fn) if 2*n+fp+fn else 1.
    return label,error,dict(tp=n,fp=fp,fn=fn,f1=f1,matched_distance_sum_px=float(dist.sum()))

def process(stage,data,results,extra):
    t0=time.perf_counter()
    folder=results/stage
    run=load_json(folder/'run.json')
    assert run['source']==audit_source()
    assert all(sha(folder/file)==run[key+'_sha256'] for key,file in (
        ('images','images.csv'),('columns','columns.npz'),('analysis','analysis.json')))
    dest=extra/stage/'enhancement'
    if (dest/'summary.json').exists():
        raise FileExistsError('Choose an unused --extra output.')
    dest.mkdir(parents=True,exist_ok=True)
    dataset=data/('ladder' if stage=='test' else stage)
    raw=table(folder/'images.csv')
    metadata={v['image_id']:v for v in read_manifest(dataset,'test')}
    assert sorted(metadata)==[r['image_id'] for r in raw]
    if stage=='wei':
        labels={r['image_id']:r['material_orientation'] for r in table(extra/stage/'calibration.csv')}
    else:
        labels={r['image_id']:r['noise_level'] for r in raw}
    with np.load(folder/'columns.npz',allow_pickle=False) as nd:
        index,ref,err=nd['image_index'],nd['ref_index'],nd['error_px']
    edges=np.r_[0,np.bincount(index,minlength=len(raw)).cumsum()]
    g={k:[] for k in ('image_index','xy','confidence','ref_index','error_px')}
    by_image,gm,paired,gs=[],[],[],[]
    for i,r in enumerate(raw):
        name=r['image_id']
        ix=slice(edges[i],edges[i+1])
        im,truth=read_sample(dataset,metadata[name])
        n=len(truth)
        assert metadata[name]['group_id']==r['group_id'] and n==int(r['tp'])+int(r['fn'])
        a=collate(n,ref[ix],err[ix])
        assert int(np.isfinite(a).sum())==int(r['tp'])
        u=predict(im,sigma=1.,min_distance=4,threshold=.25)
        xy=u['xy']
        lab,e,met=smooth_summary(xy,truth)
        b=collate(n,lab,e)
        both=np.isfinite(a)&np.isfinite(b)
        common=int(both.sum())
        delta=b[both]-a[both]
        A,B=float(a[both].sum()),float(b[both].sum())
        count={k:int(r[k]) for k in ('tp','fp','fn')}
        scale=float(r['pixel_size_nm']) if r['pixel_size_nm'] else None
        row=dict(image_id=name,group_id=r['group_id'],stratum=labels[name],pixel_size_nm=scale,references=n,
                 both=common,raw_only=int(r['tp'])-common,gaussian_only=met['tp']-common,
                 neither=n-int(r['tp'])-met['tp']+common,closer=int((delta<0).sum()),
                 further=int((delta>0).sum()),unchanged=int((delta==0).sum()),
                 raw_common_sum_px=A,gaussian_common_sum_px=B,
                 raw_common_mean_px=A/common if common else None,gaussian_common_mean_px=B/common if common else None,
                 error_change=sign(B-A) if common else 'undefined',detection_change=transition(count,met))
        for arm,m in [('raw',r),('gaussian',met)]:
            for k in ('tp','fp','fn'):
                row[arm+'_'+k]=int(m[k])
            row[arm+'_f1']=float(m['f1'])
            value=float(m['matched_distance_sum_px'])
            row[arm+'_sum_px']=value
            row[arm+'_mean_error_px']=value/int(m['tp']) if int(m['tp']) else None
            row[arm+'_mean_error_nm']=scale*value/int(m['tp']) if scale and int(m['tp']) else None
        row['gaussian_image_confidence']=float(u['image_confidence'])
        by_image.append(row)
        paired.append(np.column_stack((a,b)))
        gm.append(dict(image_id=name,image_confidence=u['image_confidence'],**met))
        gs.append(dict(image_id=name,s_confidence=u['image_confidence']))
        for k,arr in dict(image_index=np.full(len(xy),i,dtype=np.int32),xy=xy,
                          confidence=u['confidence'],ref_index=lab,error_px=e).items():
            g[k].append(arr)
        if (i+1)%max(1,len(raw)//8)==0:print('paired',stage,i+1,round(time.perf_counter()-t0,1),flush=True)
    arrays={k:np.concatenate(v) for k,v in g.items()}
    paired=np.concatenate(paired)
    report=statistics(by_image,paired)
    assert report['references']==len(paired)
    original=load_json(folder/'analysis.json')
    for k in ('n_images','tp','fp','fn','precision','recall','f1','mean_error_px','median_error_px'):
        assert report['raw'][k]==original['all'][k],k
    assert report['raw']['failures']==original['failed_images']
    csvpath=dest/'gaussian.csv'
    export_csv(gs,arrays,'confidence',csvpath)
    official=evaluate(dataset,csvpath,dest/'official',split='test',tolerance=2.)['methods']['participant']
    assert official==dict(all_images=pooled(gm),selective=selective_curve(gm))
    report.update(stage=stage,csv_sha256=sha(csvpath),parity=True,
                  gaussian_selective=official['selective'],
                  raw_selective=load_json(folder/'official/confidence/summary.json')['methods']['participant']['selective'])
    if stage!='experimental':
        report['paired_bootstrap_gaussian_minus_raw']=interval(by_image)
    else:
        chk=load_json(results/'pairs'/'summary.json')
        assert all(report[k]==chk[k] for k in ('references','both','raw_only','gaussian_only','neither'))
        for method in ('raw','gaussian'):
            assert report[method]['f1']==chk[method]['f1']
            assert math.isclose(report[method]['common_mean_px'],chk['common_'+method+'_px']['mean'],abs_tol=1.e-13)
    strata=collections.defaultdict(list)
    for row in by_image:strata[row['stratum']].append(row)
    summary_by_stratum={k:statistics(v,None) for k,v in sorted(strata.items())}
    write_csv(dest/'by_image.csv',by_image)
    np.savez_compressed(dest/'columns.npz',**arrays)
    report['archive_sha256']=sha(dest/'columns.npz')
    dump(dest/'by_stratum.json',summary_by_stratum)
    dump(dest/'summary.json',report)
    print(stage,'paired',report['references'],'references,',report['both'],'shared,',
          report['raw']['f1'],report['gaussian']['f1'],'elapsed',round(time.perf_counter()-t0,1))

def export(folder,target):
    if target.exists():
        raise FileExistsError('Refusing to overwrite an existing export')
    record=load_json(folder/'summary.json')
    assert sha(folder/'columns.npz')==record['archive_sha256']
    rows=[dict(image_id=r['image_id'],s_confidence=r['gaussian_image_confidence']) for r in table(folder/'by_image.csv')]
    with np.load(folder/'columns.npz',allow_pickle=False) as nd:
        points={k:nd[k] for k in ('xy','image_index','confidence')}
        export_csv(rows,points,'confidence',target)
    assert sha(target)==record['csv_sha256']
    print('Gaussian CSV verified',record['csv_sha256'])

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('experimental','test','wei'))
    p.add_argument('--data',default=Path('data'),type=Path)
    p.add_argument('--results',default=Path('out'),type=Path)
    p.add_argument('--extra',default=Path('extra'),type=Path)
    p.add_argument('--export',type=Path,help='Only re-export the smoothed prediction CSV from the archived arrays.')
    opt=p.parse_args()
    if not __debug__:p.error('Please turn off -O for verification.')
    if opt.export:
        export(opt.extra/opt.stage/'enhancement',opt.export)
    else:
        process(opt.stage,opt.data,opt.results,opt.extra)
