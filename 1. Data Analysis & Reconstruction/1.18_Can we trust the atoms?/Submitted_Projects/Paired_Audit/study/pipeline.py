"""Training, review predictions, official CSV round trips, and final decision.
Francisco Angulo de Lafuente, MIT.
"""
from __future__ import annotations
import csv, gc, hashlib, json, os, platform, shutil, tempfile, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_info
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.metrics import localization_metrics, pooled, selective_curve
from atoms_challenge.run import evaluate, write_csv
from .model import ARMS, fit, inference, target
from .partitions import check_data, partition_rows, split_ids
from .analysis import analyze, dump, decision

ROOT=Path(__file__).resolve().parents[1]
def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(2**20),b''):
            h.update(chunk)
    return h.hexdigest()

def load_json(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def audit_source():
    v=ROOT/'vendor'
    versions=load_json(v/'sources.json')
    count=0
    for name,p in versions.items():
        for fn,expected in p['files'].items():
            if sha(v/name/fn)!=expected:
                raise ValueError(f'Source hash differs: {name}/{fn}')
            count+=1
    assert split_ids()==load_json(ROOT/'docs/groups.json')
    return {'verified_files':count,'versions':{k:v['commit'] for k,v in versions.items()},
            'protocol_sha256':sha(ROOT/'docs/protocol.md'),'groups_sha256':sha(ROOT/'docs/groups.json')}

def runtime():
    import sklearn, scipy, threadpoolctl, joblib
    pools=[{k:p[k] for k in ('internal_api','num_threads','version')} for p in threadpool_info()]
    if any(p['num_threads']!=1 for p in pools):
        raise ValueError('This protocol requires one CPU thread per pool')
    return dict(python=platform.python_version(),system=platform.system(),machine=platform.machine(),
                numpy=np.__version__,scipy=scipy.__version__,scikit_learn=sklearn.__version__,
                joblib=joblib.__version__,threadpoolctl=threadpoolctl.__version__,pools=pools)

def manifest_subset(data,subset,rows):
    """Expose exactly the pilot rows to the official evaluator. Never edit input files."""
    subset=Path(subset)
    (subset/'images').mkdir(parents=True,exist_ok=True)
    for r in rows:
        src=data/r['file']
        dst=subset/r['file']
        try:
            os.link(src,dst)
        except OSError:
            shutil.copyfile(src,dst)
    write_csv(subset/'manifest.csv',rows)
    dump(subset/'metadata.json',dict(load_json(data/'metadata.json'),n_images=len(rows),
                                    evaluation_cohort='Pilot, 42 validation groups'))

def export_csv(rows,cols,arm,path):
    if arm not in ARMS:
        raise ValueError(arm)
    index=cols['image_index']
    edges=np.r_[0,np.bincount(index,minlength=len(rows)).cumsum()]
    assert len(edges)==len(rows)+1 and np.all(index[1:]>=index[:-1])
    with Path(path).open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f)
        w.writerow(('image_id','x','y','confidence','image_confidence'))
        for i,r in enumerate(rows):
            u,v=edges[i:i+2]
            s=r['s_'+arm]
            if u==v:
                w.writerow((r['image_id'],'','','',s))
            for j in range(u,v):
                x,y=cols['xy'][j]
                w.writerow((r['image_id'],float(x),float(y),float(cols[arm][j]),s))

def arrays(rows,models,data,check):
    """Sort once by image ID. Prediction never sees annotations or sibling views."""
    result=[]
    values={k:[] for k in ['image_index','column','xy','matched','ref_index','error_px',*ARMS]}
    for i,r in enumerate(rows):
        image,truth=read_sample(data,r)
        xy,pts,scores,t=inference(image,r['image_id'],models)
        y,pairs,dist=target(xy,truth)
        met=localization_metrics(xy,truth,2.0,float(r['pixel_size_nm']) if r['pixel_size_nm'] else None)
        assert y.sum()==met['tp'] and dist.sum()==met['matched_distance_sum_px']
        assert np.isfinite(xy).all() and all(0<=v<=1 for v in scores.values())
        n=len(xy)
        label=np.full(n,-1,dtype=np.int32)
        d=np.full(n,np.nan)
        label[pairs[:,0]]=pairs[:,1]
        d[pairs[:,0]]=dist
        for k,v in dict(image_index=np.full(n,i,dtype=np.int32),
                     column=np.arange(n,dtype=np.int32),xy=xy,matched=y,ref_index=label,error_px=d,**pts).items():
            assert len(v)==n
            if k in ARMS:
                assert np.isfinite(v).all() and np.all((v>=0)&(v<=1))
            values[k].append(v)
        result.append(dict(image_id=r['image_id'],group_id=r['group_id'],noise_level=r['noise_level'],
                           domain=r['domain'],pixel_size_nm=r['pixel_size_nm'],**met,
                           **{'s_'+a:scores[a] for a in ARMS},**{'ms_'+a:t[a] for a in ARMS}))
        elapsed=check()
        if (i+1)%60==0 or i+1==len(rows):
            print('inference',i+1,'of',len(rows),'elapsed s',round(elapsed,1),flush=True)
    cols={k:np.concatenate(v) for k,v in values.items()}
    assert len(cols['matched'])==sum(r['tp']+r['fp'] for r in result)
    return result,cols

def parity(rows,cols,eval_data,split,out,check):
    """Official scorer must reproduce every count, error and coverage curve exactly."""
    parity={}
    for arm in ARMS:
        path=out/(arm+'.csv')
        export_csv(rows,cols,arm,path)
        res=evaluate(eval_data,path,out/'official'/arm,split=split,tolerance=2.)['methods']['participant']
        data=[dict(r,image_confidence=r['s_'+arm]) for r in rows]
        expected=dict(all_images=pooled(data),selective=selective_curve(data))
        if res!=expected:
            raise AssertionError(f'CSV mismatch {arm}: {res} vs {expected}')
        parity[arm]=dict(sha256=sha(path),all_images_equal=True,curve_equal=True)
        gc.collect()
        print('official parity',arm,'elapsed s',round(check(),1),flush=True)
    dump(out/'csv_checks.json',parity)
    return all(v['all_images_equal'] and v['curve_equal'] for v in parity.values())

def run_stage(stage,base,out_base):
    out_base=Path(out_base)
    data=Path(base)/('ladder' if stage in ('pilot','test') else stage)
    out=out_base/stage
    pilot=out_base/'pilot'
    if (out/'run.json').exists():
        raise FileExistsError('Refusing to overwrite a completed run. Choose another --out.')
    out.mkdir(exist_ok=True,parents=True)
    t0=time.perf_counter()
    def check():
        elapsed=time.perf_counter()-t0
        if stage=='pilot' and elapsed>1200:
            dump(out/'incomplete.json',dict(stage=stage,elapsed_s=elapsed,reason='1200 s CPU pilot budget'))
            raise TimeoutError('Pilot exceeded fixed budget')
        return elapsed
    meta={'stage':stage,'source':audit_source(),'environment':runtime()}
    modelfile=pilot/'readout.json'
    if stage=='pilot':
        audit=check_data(data)
        if audit['content_sha256']!='05b1e005f9f375901845e4c9e046b8211530a03186b326e3e743dba582a55077':
            raise AssertionError('Prepared data do not match the pre-experiment fingerprint.')
        dump(out/'integrity.json',audit)
        meta['checks_s']=check()
        t=time.perf_counter()
        params=fit(data,sorted(partition_rows(data,'fit'),key=lambda r:r['image_id']),modelfile,check)
        meta['fit_s']=time.perf_counter()-t
        check()
    else:
        rr=load_json(pilot/'run.json')
        if rr['model_sha256']!=sha(modelfile) or rr['source']!=meta['source']:
            raise ValueError('Pilot model or source provenance changed')
        if stage=='test':
            if check_data(data)!=load_json(pilot/'integrity.json'):
                raise ValueError('Test data changed')
        params=load_json(modelfile)
    meta['model_sha256']=sha(modelfile)
    cohort=partition_rows(data,stage) if stage in ('pilot','test') else read_manifest(data,'test')
    cohort=sorted(cohort,key=lambda r:r['image_id'])
    assert len(cohort)=={'pilot':504,'test':4596,'experimental':10,'wei':94}[stage]
    assert set(r['group_id'] for r in cohort).isdisjoint(params['groups'])
    if stage=='wei':
        from atoms_challenge.prepare import WEI_AUDITED_SHA256
        if WEI_AUDITED_SHA256 not in json.dumps(load_json(data/'metadata.json')):
            raise ValueError('Unknown Wei source version')
    t=time.perf_counter()
    rows,cols=arrays(cohort,params['models'],data,check)
    meta['loop_s']=time.perf_counter()-t
    write_csv(out/'images.csv',rows)
    np.savez_compressed(out/'columns.npz',**cols)
    t=time.perf_counter()
    with tempfile.TemporaryDirectory(dir=out) as d:
        if stage=='pilot':
            manifest_subset(data,Path(d),cohort)
        parity_ok=parity(rows,cols,Path(d) if stage=='pilot' else data,
                         'validation' if stage=='pilot' else 'test',out,check)
    meta['csv_s']=time.perf_counter()-t
    t=time.perf_counter()
    summary=analyze(rows,cols,out)
    summary['csv_parity']=parity_ok
    summary['all']['median_error_px']=float(np.nanmedian(cols['error_px'])) if summary['all']['tp'] else None
    summary['stage']=stage
    dump(out/'analysis.json',summary)
    meta['analysis_s']=time.perf_counter()-t
    if stage=='test':
        rule=decision(load_json(pilot/'analysis.json'),summary)
        dump(out_base/'decision.json',rule)
    meta['total_s']=check()
    meta['images_sha256']=sha(out/'images.csv')
    meta['columns_sha256']=sha(out/'columns.npz')
    meta['analysis_sha256']=sha(out/'analysis.json')
    dump(out/'run.json',meta)
    print('done',stage,'elapsed s',round(meta['total_s'],2),flush=True)

def reexport(path,arm,dest):
    with (Path(path)/'images.csv').open(newline='',encoding='utf-8') as f:
        rows=list(csv.DictReader(f))
    with np.load(Path(path)/'columns.npz',allow_pickle=False) as archive:
        cols={k:archive[k] for k in ('xy','image_index',arm)}
    export_csv(rows,cols,arm,dest)
    expected=load_json(Path(path)/'csv_checks.json')[arm]['sha256']
    if sha(dest)!=expected:
        raise AssertionError('Exported prediction checksum mismatch')
    print(arm,expected)

