"""Run a fixed private comparison on synthetic and experimental data without fitting."""
from pathlib import Path
import sys,time,csv,argparse,json,platform,os,hashlib
import importlib.metadata as meta
from collections import defaultdict, Counter
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validate as v
from validate import sha,save,read,rows,now,check,run,data,metrics,HOME
import measure as m
from diagnostics import controls
from atoms_challenge import prepare, sources
KEYS=m.RANKS+['nonzero','above_min','count_gap','relative_gap','reverse_starter']
def versions():
    return dict(python=platform.python_version(),packages={n:meta.version(n) for n in ('numpy','scipy','pandas','matplotlib')},
                threads={k:os.environ.get(k,'unset') for k in ('OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','OMP_NUM_THREADS')})
def freeze(devroot):
    f=HOME/'frozen.json'
    check(not f.exists(),'Do not replace an existing lock.')
    d=read(devroot/'analysis/receipt.json')
    check(d['status']=='verified' and d['comparator']=='starter' and d['ranking_filter'],'prior decision')
    check(all(v=='1' for v in versions()['threads'].values()),'pin threads')
    files=['validate.py','measure.py','diagnostics.py','evaluate.py','pinned.json','Protocol.md','Confirmation.md','origin.json','requirements.txt']
    lock=dict(timestamp=now(),setting='Private pre-launch. Unchanged reviewed primary comparison.',versions=versions(),
        sources={s:sha(HOME/s) for s in files},
        development={s:sha(devroot/s) for s in ['analysis/receipt.json','analysis/coverage.csv','diagnostic/stress.csv',
            'analysis/measurement.csv','pilot/receipt.json','development/receipt.json']})
    save(f,lock)
    print('Locked',lock['timestamp'],sha(f))
def verify_lock():
    lock=read(HOME/'frozen.json')
    for s,h in lock['sources'].items():check(sha(HOME/s)==h,'changed code '+s)
    check(lock['versions']==versions(),'use recorded software versions and one CPU thread')
    return sha(HOME/'frozen.json')
def infer(im):
    # No truth, filename, noise index, scene ID or other frame is visible here.
    a=v.baseline.predict(im,0.,4,.25)
    b=v.baseline.predict(im,1.,4,.25)
    sig,links=m.score(im,a['xy'],b['xy'],b['image_confidence'])
    more=controls(im,len(a['xy']),len(b['xy']),sig['starter'],sig['noise'])
    sig.update({k:more[k] for k in KEYS if k not in sig})
    check(all(np.isfinite(val) for val in sig.values()),'signal')
    return a,b,sig,links

def cases(ff):
    loss=lambda r:1-r['smooth_edges']/r['edges']
    pool=[r for r in ff if r['f1']>=.8 and r['smooth_edges']<r['edges']]
    if pool:
        mid=np.median([loss(r) for r in pool])
        chosen=min(pool,key=lambda r:(abs(loss(r)-mid),r['image_id']))
    else:
        z=[r for r in ff if r['f1']>=.8 and r['shared_edges']]
        chosen=min(z,key=lambda r:(-r['smooth_common_absolute_total']/r['shared_edges'],r['image_id'])) if z else ff[0]
    return [chosen['image_id'],min(ff,key=lambda r:(r['f1'],r['image_id']))['image_id']]

def check_groups(man,kind,split):
    check(kind in ('experimental','ladder') and split in ('test','validation'),'unsupported request')
    if kind=='experimental':
        expected={f'particlelocseg-experimental-{k:05d}-original' for k in range(10)}
        check(split=='test' and len(set(x['group_id'] for x in man))==10,'transfer membership')
    else:
        parents={f'particlelocseg-ladder-{k:05d}' for k in range(500)
                 if data.split_for_group(f'particlelocseg-ladder-{k:05d}')==split}
        expected={f'{g}-noise-{j:02d}' for g in parents for j in range(12)}
        check(len(parents)==(404 if split=='test' else 96),'group count')
        check(Counter(x['group_id'] for x in man)==Counter({g:12 for g in parents}),'incomplete parent')
    check(len(expected)==len(man) and expected=={r['image_id'] for r in man},'wrong IDs')
    check(all(r['split']==split for r in man),'split contamination')

def compare(src,folder,kind,split):
    folder=Path(folder)
    folder.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    man=data.read_manifest(src,split)
    check_groups(man,kind,split)
    print('Scoring',kind,split,len(man),flush=True)
    ff=[];t_infer=0.
    with (folder/'sites.csv').open('w',newline='') as sf,(folder/'pairs.csv').open('w',newline='') as ef,(folder/'predictions.csv').open('w',newline='') as pf:
        sw,ew,pw=[csv.writer(f) for f in [sf,ef,pf]]
        sw.writerow(['image_id','site','x','y','raw_index','smooth_index','raw_error_px','smooth_error_px'])
        ew.writerow(['image_id','site_a','site_b','distance_px','raw_bias_px','smooth_bias_px'])
        pw.writerow(['image_id','method','x','y','confidence','image_confidence'])
        for ix,item in enumerate(man):
            im,ref=data.read_sample(src,item)
            key=item['image_id']
            t=time.perf_counter()
            a,b,sig,links=infer(im)
            t_infer+=time.perf_counter()-t
            for tag,obj,conf in [('raw',a,a['image_confidence']),('gaussian',b,b['image_confidence']),('agreement',b,sig['agreement'])]:
                if not len(obj['xy']):pw.writerow([key,tag,'','','',conf])
                for pt,local in zip(obj['xy'],obj['confidence']):pw.writerow([key,tag,*pt,local,conf])
            stat=m.audit(key,ref,a['xy'],b['xy'],links,sw,ew)
            tp=stat['both']+stat['smooth_only']
            fp=stat['smooth_n']-tp;fn=stat['refs']-tp
            f1=2*tp/(2*tp+fp+fn) if (tp+fp+fn) else 1.
            raw_f1=2*(stat['both']+stat['raw_only'])/(len(ref)+len(a['xy'])) if len(ref)+len(a['xy']) else 1.
            ff.append(dict(image_id=key,group_id=item['group_id'],noise_level=item['noise_level'],
                tp=tp,fn=fn,fp=fp,f1=f1,raw_f1=raw_f1,**sig,**stat))
            if (ix+1)%1000==0:print('Frames processed',ix+1,flush=True)
    run.write_csv(folder/'frames.csv',ff)
    summary=[dict(stratum=k,**m.summarize(part)) for k,part in m.subsets(ff)]
    run.write_csv(folder/'measurement.csv',summary)
    curves=[dict(stratum=k,**z) for k,part in m.subsets(ff) for rank in KEYS for z in m.curves(part,rank)]
    run.write_csv(folder/'coverage.csv',curves)
    selected={r['rank']:r for r in curves if r['stratum']=='all' and r['requested_coverage']==.75}
    decisions=[]
    for tag in KEYS:
        for i,r in enumerate(sorted(ff,key=lambda r:(-r[tag],r['image_id']))):
            decisions.append(dict(method=tag,place=i+1,image_id=r['image_id'],confidence=r[tag],
                keep=int(i<selected[tag]['accepted_images']),passed=int(r['f1']>=.8),
                available=r['smooth_edges'],total_pairs=r['edges']))
    run.write_csv(folder/'decisions.csv',decisions)
    print('Re-scoring exported coordinates with the original evaluator.',flush=True)
    for name in ('raw','gaussian','agreement'):
        report=run.evaluate(src,folder/'predictions.csv',folder/name,split=split,tolerance=2.,method=name)['methods'][name]
        key='raw' if name=='raw' else 'smooth'
        for field,target in [('f1',key+'_F1'),('mean_error_px',key+'_mean')]:
            check(abs(report['all_images'][field]-summary[0][target])<1e-10,'official discrepancy in '+target)
        replay=rows(folder/name/'per_image.csv')
        check(len(replay)==len(ff),'incomplete replay')
        for stored,current in zip(replay,ff):
            check(stored['image_id']==current['image_id'] and float(stored['f1'])==current['raw_f1' if name=='raw' else 'f1'],'frame replay')
        if name!='raw':
            rank='starter' if name=='gaussian' else 'agreement'
            for official,ours in zip(report['selective'],m.curves(ff,rank)):
                check(all(official[k]==ours[k] for k in ('accepted_images','accepted_failure_rate','reliable_yield','f1')),'selective mismatch')
    info=dict(domain=kind,split=split,n=len(man),examples=cases(ff),counts={k:z['accepted_pass'] for k,z in selected.items()},
              inference_s=t_infer,all_seconds=time.perf_counter()-t0,checked_per_image=3*len(ff))
    if kind=='ladder':
        original=m.RANKS
        try:
            m.RANKS=KEYS
            bs=m.bootstrap(ff,'starter')
        finally:
            m.RANKS=original
        for tag in ('count_gap','nonzero','above_min','relative_gap','noise','reverse_starter'):
            bs['gain_vs_'+tag+'_pp']=100*(bs['agreement']-bs[tag])/len(ff)
        run.write_csv(folder/'draws.csv',[dict(draw=i,**{k:z[i] for k,z in bs.items()}) for i in range(len(bs['starter']))])
        info['intervals']={k:[float(x) for x in np.percentile(z,[2.5,50.,97.5])] for k,z in bs.items()}
        info['decision_threshold']=int(np.ceil(len(ff)*.01))
        info['differences']={tag:selected['agreement']['accepted_pass']-selected[tag]['accepted_pass'] for tag in KEYS}
        def clears(tag):
            field='yield_gain_pp' if tag=='starter' else 'gain_vs_'+tag+'_pp'
            return info['differences'][tag]>=info['decision_threshold'] and info['intervals'][field][0]>0
        info['primary_passed']=clears('starter')
        info['additional_conditions_passed']=all(clears(tag) for tag in ('starter','nonzero','count_gap'))
    info['elapsed_s']=time.perf_counter()-t0
    save(folder/'metrics.json',info)
    print('All checks passed for',kind,split,flush=True)
    return info

def final(raw,out):
    out=Path(out)
    lock=verify_lock()
    out.mkdir(exist_ok=False,parents=True)
    result={'started':now(),'lock':lock,'versions':versions(),'status':'running'}
    save(out/'receipt.json',result)
    try:
        for kind in ('ladder','experimental'):
            f=Path(raw)/sources.SOURCES[kind]['file']
            prepared=out/(kind+'-frames')
            print('Preparing',kind,flush=True)
            prepare.particlelocseg(f,prepared,kind=kind,allow_large=True)
            result[kind]=compare(prepared,out/kind,kind,'test')
            save(out/'receipt.json',result)
        result['hashes']={p.relative_to(out).as_posix():sha(p) for k in ('ladder','experimental')
                          for p in sorted((out/k).rglob('*')) if p.is_file()}
        result['status']='complete'
    except Exception as e:
        result.update(status='stopped',reason=str(e));raise
    finally:
        result['finished']=now()
        save(out/'receipt.json',result)
    return result
if __name__=='__main__':
    app=argparse.ArgumentParser()
    app.add_argument('raw',type=Path)
    app.add_argument('out',type=Path)
    opt=app.parse_args()
    final(opt.raw,opt.out)
