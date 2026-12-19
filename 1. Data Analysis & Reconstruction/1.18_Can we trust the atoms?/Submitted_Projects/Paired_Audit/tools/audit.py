"""Check the supplied evidence offline. No model fitting or source downloads.
The full scorer rerun is a different command, documented in docs/reproduction.md.
Francisco Angulo de Lafuente / Agnuxo1Lab · MIT
"""
import bootstrap_paths
from pathlib import Path
import collections,csv,json,math,sys,tempfile,argparse
import numpy as np
from study.pipeline import sha,load_json,audit_source,reexport
from study.model import ARMS
from study.analysis import decision
from study.partitions import split_ids
ROOT=bootstrap_paths.ROOT
def read(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def ok(v,truth,tol=1.e-10):
    if truth is None:assert v is None or v==''
    else:assert math.isclose(float(v),float(truth),abs_tol=tol,rel_tol=tol),(v,truth)
def pool(rows):
    t,p,n=(sum(int(r[k]) for r in rows) for k in ('tp','fp','fn'))
    error=math.fsum(float(r['matched_distance_sum_px']) for r in rows)
    return dict(n_images=len(rows),tp=t,fp=p,fn=n,precision=t/(t+p) if t+p else float(n==0),
        recall=t/(t+n) if t+n else 1.,f1=2*t/(2*t+n+p) if t+n+p else 1.,
        mean_error_px=error/t if t else None)
def subset(row,table):
    for k,v in pool(table).items():ok(row[k],v)
def audit(folder,stages,export=False):
    versions=audit_source()
    group=split_ids()
    model=load_json(folder/'pilot/readout.json')
    assert set(model['groups'])==set(group['fit'])
    assert len(model['groups'])==45 and model['matched']+model['unmatched']==model['columns']==41882
    expected={'pilot':504,'test':4596,'experimental':10,'wei':94}
    prior=set(group['fit'])
    for stage in stages:
        p=folder/stage
        j=load_json(p/'analysis.json');run=load_json(p/'run.json');checks=load_json(p/'csv_checks.json')
        assert run['source']==versions and j['stage']==stage and run['stage']==stage
        assert run['model_sha256']==sha(folder/'pilot/readout.json')
        for k,fn in [('columns','columns.npz'),('images','images.csv'),('analysis','analysis.json')]:
            assert run[k+'_sha256']==sha(p/fn),(p/fn,'file hash mismatch')
        assert j['csv_parity'] and len(checks)==5
        rows=read(p/'images.csv');n=len(rows);ids=[r['image_id'] for r in rows]
        gids={r['group_id'] for r in rows}
        assert ids==sorted(set(ids)) and n==expected[stage]==j['images'] and len(gids)==j['scenes']
        assert not gids.intersection(prior)
        prior|=gids
        if stage in group:
            assert gids==set(group[stage])
            assert all(v==12 for v in collections.Counter(r['group_id'] for r in rows).values())
        subset(j['all'],rows)
        fail=[float(r['f1'])<.8 for r in rows]
        assert sum(fail)==j['failed_images']
        curves=read(p/'selective.csv')
        assert len(curves)==20
        with np.load(p/'columns.npz',allow_pickle=False) as nd:
            arrays={k:nd[k] for k in nd.files}
        bad=arrays['matched']==0
        ii=arrays['image_index'];col=arrays['column']
        assert np.isfinite(arrays['xy']).all() and np.array_equal(arrays['ref_index']==-1,bad)
        assert np.array_equal(np.isnan(arrays['error_px']),bad)
        assert np.all((arrays['error_px'][~bad]>=0)&(arrays['error_px'][~bad]<=2))
        idx=np.r_[0,np.cumsum([int(r['tp'])+int(r['fp']) for r in rows])]
        assert idx[-1]==len(bad)
        for i,r in enumerate(rows):
            sl=slice(*idx[i:i+2]);label=arrays['ref_index'][sl]
            assert (ii[sl]==i).all() and np.array_equal(col[sl],np.arange(len(label)))
            assert len(set(label[label>=0]))==int(r['tp'])
            assert np.sum(bad[sl])==int(r['fp'])
            assert all(0<=q<int(r['fn'])+int(r['tp']) for q in label[label>=0])
            ok(r['matched_distance_sum_px'],np.nansum(arrays['error_px'][sl]))
            subset(dict(r,n_images=1),[r])
        ok(j['all']['median_error_px'],np.nanmedian(arrays['error_px']))
        for arm in ARMS:
            assert checks[arm]['all_images_equal'] and checks[arm]['curve_equal']
            assert np.isfinite(arrays[arm]).all()
            by_score=sorted(range(n),key=lambda q:(-float(rows[q]['s_'+arm]),ids[q]))
            test=j['methods'][arm]
            official=load_json(p/'official'/arm/'summary.json')['methods']['participant']
            subset(official['all_images'],rows)
            for h,(r,v) in enumerate(zip([r for r in curves if r['method']==arm],official['selective'],strict=True),start=1):
                k=(n*h+3)//4;ix=by_score[:k]
                cnt=sum(fail[i] for i in ix)
                for obj in [r,v]+([test['at_50']] if h==2 else []):
                    ok(obj['requested_coverage'],h/4);ok(obj['coverage'],k/n);ok(obj['accepted_images'],k)
                    ok(obj['accepted_failure_rate'],cnt/k);ok(obj['reliable_yield'],(k-cnt)/n)
                    subset(obj,[rows[i] for i in ix])
                if h==2:
                    assert test['at_50']['failures']==cnt
                    assert test['at_50']['false_warnings']==n-sum(fail)-(k-cnt)
            ok(test['timing_ms']['median'],np.median([float(r['ms_'+arm]) for r in rows]))
            pred=test['points_90']
            k=len(ii)//10
            flagged=np.lexsort((-col.astype('int64'),-ii.astype('int64'),arrays[arm]))[:k]
            assert pred['flagged_unmatched']==int(bad[flagged].sum())
            assert pred['flagged_matched']==int(k-bad[flagged].sum())
            assert pred['retained_unmatched']==int(bad.sum()-bad[flagged].sum())
            assert pred['retained']==len(bad)-k
            if export:
                with tempfile.TemporaryDirectory() as tmp:reexport(p,arm,Path(tmp)/'predictions.csv')
        print(stage,len(gids),'groups,',n,'images,',len(bad),'detections,',sum(fail),'failed. Counts, assignments, 20 coverage rows, five point queues and hashes agree.',flush=True)
    if set(stages)>={'pilot','test'}:
        check=decision(load_json(folder/'pilot/analysis.json'),load_json(folder/'test/analysis.json'))
        assert check==load_json(folder/'decision.json')
        print('Promote:',check['promote'],'Default:',check['default'])
    r=load_json(folder/'pairs/summary.json')
    refs=read(folder/'pairs/references.csv')
    assert len(refs)==r['references']==702
    assert len({(v['image_id'],v['reference']) for v in refs})==len(refs)
    for k,count in collections.Counter(v['status'] for v in refs).items():assert r[k]==count
    for name in ('raw','gaussian'):
        d=[float(v[name+'_error_px']) for v in refs if v[name+'_error_px']!='']
        ok(r[name]['mean_error_px'],np.mean(d));ok(r[name]['median_error_px'],np.median(d))
        ok(r[name]['tp'],len(d))
        paired=[float(v[name+'_error_px']) for v in refs if v['status']=='both']
        ok(r['common_'+name+'_px']['mean'],np.mean(paired))
    print('Reference transitions verified. This is an offline consistency check.')
def main():
    if not __debug__:raise SystemExit('Turn off Python -O to enable verification.')
    ap=argparse.ArgumentParser()
    ap.add_argument('--results',type=Path,default=ROOT/'results')
    ap.add_argument('--stages',nargs='+',choices=['pilot','test','experimental','wei'],default=['pilot','test','experimental','wei'])
    ap.add_argument('--export',action='store_true',help='Also reconstruct and hash each complete prediction CSV in a temporary directory.')
    opt=ap.parse_args()
    audit(opt.results,opt.stages,opt.export)
if __name__=='__main__':main()
