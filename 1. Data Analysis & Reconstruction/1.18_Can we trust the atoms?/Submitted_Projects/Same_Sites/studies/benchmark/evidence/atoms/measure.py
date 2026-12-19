"""Evaluate the frozen two-pass comparison. Pixels and coordinates enter separate functions."""
from pathlib import Path
import numpy as np
import sys,time,csv
from collections import defaultdict, Counter
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validate as v
from validate import check,read,rows,sha,save,metrics,data,run,now
RANKS=['starter','noise','agreement','count','constant']
def points(x):
    return np.asarray([[float(r['x']),float(r['y'])] for r in x if r['x']],dtype=float).reshape(-1,2)

def score(im,a,b,confidence):
    # No truth, filename, noise index, scene or adjacent frames.
    lo,hi=np.percentile(im,[1,99])
    scaled=(im-lo)/max(1e-12,hi-lo)
    res=scaled-gaussian_filter(scaled,1)
    mad=np.median(np.abs(res-np.median(res)))/.6745
    links,dx=metrics.match_coordinates(a,b,2.)
    agr=2.*len(links)/(len(a)+len(b)) if len(a) and len(b) else 0.
    return dict(starter=confidence,noise=-float(mad),agreement=agr,count=float(len(b)),constant=1.),links

def assign(pred,ref):
    idx=np.full(len(ref),-1,dtype=int)
    err=np.full(len(ref),np.nan)
    pairs,d=metrics.match_coordinates(pred,ref,2.)
    idx[pairs[:,1]]=pairs[:,0]
    err[pairs[:,1]]=d
    near=cdist(pred,ref)<=2.
    return idx,err,int((near.sum(axis=0)>1).sum()),int((near.sum(axis=1)>1).sum())

def graph(ref):
    if len(ref)<2:return np.empty((0,2),dtype=int),np.zeros(0)
    d=cdist(ref,ref)
    np.fill_diagonal(d,np.inf)
    nearest=d==d.min(axis=1)[:,None]
    pairs=np.argwhere(np.triu(nearest|nearest.T,1))
    return pairs,d[pairs[:,0],pairs[:,1]]

def edge_error(pred,index,pairs,length):
    present=(index[pairs]>=0).all(axis=1)
    i,j=index[pairs[present]].T
    signed=np.full(len(pairs),np.nan)
    signed[present]=np.linalg.norm(pred[i]-pred[j],axis=1)-length[present]
    return present,signed

def ratio(n,d):return n/d if d else None
def display(x):return float(x) if np.isfinite(x) else ''

def audit(ident,ref,a,b,links,site_writer,pair_writer):
    ia,da,u0,u1=assign(a,ref)
    ib,db,v0,v1=assign(b,ref)
    ra,rb=ia>=0,ib>=0
    both=ra&rb
    signed=da[both]-db[both]
    graph_ids,dist=graph(ref)
    left,dl=edge_error(a,ia,graph_ids,dist)
    right,dr=edge_error(b,ib,graph_ids,dist)
    shared=left&right
    for j,(x,y) in enumerate(ref):
        site_writer.writerow([ident,j,x,y,ia[j],ib[j],display(da[j]),display(db[j])])
    for (i,j),q,x,y in zip(graph_ids,dist,dl,dr):
        pair_writer.writerow([ident,i,j,q,display(x),display(y)])
    raw_ids={j:i for i,j in enumerate(ia) if j>=0}
    sm_ids={j:i for i,j in enumerate(ib) if j>=0}
    same=sum(1 for i,j in links if i in raw_ids and raw_ids[i]==sm_ids.get(j))
    extras=sum(1 for i,j in links if i not in raw_ids and j not in sm_ids)
    z=dict(refs=len(ref),raw_n=len(a),smooth_n=len(b),both=int(both.sum()),raw_only=int((ra&~rb).sum()),
            smooth_only=int((rb&~ra).sum()),neither=int((~(ra|rb)).sum()),links=len(links),same_target=same,
            linked_extras=extras,other_links=len(links)-same-extras,raw_ambiguous_refs=u0,raw_ambiguous_peaks=u1,
            smooth_ambiguous_refs=v0,smooth_ambiguous_peaks=v1,closer=int((signed>0).sum()),
            ties=int((signed==0).sum()),farther=int((signed<0).sum()),edges=len(dist),
            raw_edges=int(left.sum()),smooth_edges=int(right.sum()),shared_edges=int(shared.sum()),
            raw_error_total=float(np.nansum(da)),smooth_error_total=float(np.nansum(db)),
            raw_both_total=float(da[both].sum()),smooth_both_total=float(db[both].sum()))
    for method,dx in [('raw',dl),('smooth',dr)]:
        z[method+'_bias_total']=float(np.nansum(dx))
        z[method+'_absolute_total']=float(np.nansum(np.abs(dx)))
        z[method+'_common_bias_total']=float(dx[shared].sum())
        z[method+'_common_absolute_total']=float(np.abs(dx[shared]).sum())
    return z

def subsets(frames):
    yield 'all',frames
    for level in sorted({z['noise_level'] for z in frames}):
        yield level,[r for r in frames if r['noise_level']==level]

def summarize(xx):
    fields=list(xx[0])
    totals={k:sum(r[k] for r in xx) for k in fields[fields.index('refs'):]}
    for k in ('raw','smooth'):
        matches=totals['both']+totals[k+'_only']
        totals[k+'_fp']=totals[k+'_n']-matches
        totals[k+'_fn']=totals['refs']-matches
        totals[k+'_F1']=ratio(2*matches,totals['refs']+totals[k+'_n'])
        totals[k+'_mean']=ratio(totals[k+'_error_total'],matches)
        totals[k+'_common']=ratio(totals[k+'_both_total'],totals['both'])
        totals[k+'_availability']=ratio(totals[k+'_edges'],totals['edges'])
        for stat in ['bias','absolute']:
            totals[k+'_'+stat]=ratio(totals[k+'_'+stat+'_total'],totals[k+'_edges'])
            totals[k+'_common_'+stat]=ratio(totals[k+'_common_'+stat+'_total'],totals['shared_edges'])
    totals={k:v for k,v in totals.items() if not k.endswith('_total')}
    passed=[r for r in xx if r['f1']>=.8]
    return dict(frames=len(xx),passes=len(passed),pass_with_loss=sum(r['smooth_edges']<r['edges'] for r in passed),
                pass_with_third_lost=sum(r['edges']>0 and 3*r['smooth_edges']<=2*r['edges'] for r in passed),
                pass_with_tenth_lost=sum(r['edges']>0 and 10*r['smooth_edges']<=9*r['edges'] for r in passed),
                **totals)

def curves(part,rank):
    scored=[dict(image_id=r['image_id'],image_confidence=r[rank],f1=r['f1'],tp=r['tp'],fp=r['fp'],
                 fn=r['fn'],matched_distance_sum_px=r['smooth_error_total']) for r in part]
    ordered=sorted(part,key=lambda r:(-r[rank],r['image_id']))
    for pt in metrics.selective_curve(scored):
        k=pt['accepted_images']
        kept=ordered[:k]
        failures=sum(r['f1']<.8 for r in kept)
        passed=k-failures
        check(abs(pt['reliable_yield']*len(part)-passed)<1e-9,'coverage')
        possible=min(failures,sum(r['f1']>=.8 for r in ordered[k:]))
        yield dict(rank=rank,accepted_pass=passed,accepted_fail=failures,headroom=possible,
                   tied_at_cut=sum(r[rank]==kept[-1][rank] for r in part),
                   retained_edges=sum(r['smooth_edges'] for r in kept),requested_edges=sum(r['edges'] for r in kept),
                   **pt)

def bootstrap(rr,chosen,draws=10000):
    groups=sorted({r['group_id'] for r in rr})
    n=len(rr);g=len(groups);k=int(np.ceil(.75*n))
    gids=np.array([groups.index(r['group_id']) for r in rr])
    check(set(np.bincount(gids))=={n//g},'unequal group size')
    ok=np.array([r['f1']>=.8 for r in rr],dtype=int)
    order={m:np.array(sorted(range(n),key=lambda j:(-rr[j][m],rr[j]['image_id']))) for m in RANKS}
    data={m:np.empty(draws,dtype=int) for m in RANKS}
    names=['raw_error_total','smooth_error_total','raw_both_total','smooth_both_total','both','raw_only','smooth_only',
           'raw_edges','smooth_edges','edges','raw_common_absolute_total','smooth_common_absolute_total','shared_edges']
    qty=np.column_stack([np.bincount(gids,weights=[r[m] for r in rr]) for m in names])
    sums=np.empty((draws,len(names)))
    rng=np.random.default_rng(118)
    for t in range(0,draws,100):
        batch=min(100,draws-t)
        chosen_ids=rng.integers(0,g,size=(batch,g))
        copies=np.zeros((batch,g),np.int32)
        np.add.at(copies,(np.arange(batch)[:,None],chosen_ids),1)
        sums[t:t+batch]=copies@qty
        for m in order:
            o=order[m]
            w=copies[:,gids[o]]
            take=np.clip(k-(np.cumsum(w,axis=1)-w),0,w)
            check((take.sum(1)==k).all(),'draw size')
            data[m][t:t+batch]=take@ok[o]
            if t==0:
                for i in range(4):
                    explicit=np.repeat(o,w[i])[:k]
                    check(ok[explicit].sum()==data[m][i],'re-ranking')
    a,b,c,d,shared,only_a,only_b,x,y,z,e,f,ec=sums.T
    check((shared>0).all() and (ec>0).all(),'undefined resampled mean')
    data['all_gain_px']=a/(shared+only_a)-b/(shared+only_b)
    data['common_gain_px']=(c-d)/shared
    data['membership_px']=data['all_gain_px']-data['common_gain_px']
    data['availability_gain_pp']=100*(y-x)/z
    data['spacing_mae_gain_px']=(e-f)/ec
    data['yield_gain_pp']=100*(data['agreement']-data[chosen])/n
    data['reselected_pp']=100*(data['agreement']-np.maximum(data['noise'],data['starter']))/n
    return data

def analyze(dev,out):
    dev=Path(dev)
    receipt=read(dev/'receipt.json')
    check(receipt.get('exact_overlap')==108 and receipt['status']=='verified' and receipt['split']=='validation','verified development folder required')
    check(receipt['protocol_sha256']==v.origin['protocol'] and receipt['script_sha256']==sha(v.__file__),'wrong revision')
    for f,h in receipt['hashes'].items():check(sha(dev/f)==h,'changed input '+f)
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    t0=time.perf_counter()
    log={'start':now(),'script':sha(__file__),'receipt':sha(dev/'receipt.json'),'status':'started'}
    save(out/'receipt.json',log)
    man=v.validate(dev/'frames',500)
    preds=defaultdict(list)
    for r in rows(dev/'baseline/predictions.csv'):preds[r['image_id'],r['method']].append(r)
    perf={(r['image_id'],r['method']):r for r in rows(dev/'baseline/per_image.csv')}
    ff=[];timing=0.
    with (out/'sites.csv').open('w',newline='') as sf,(out/'pairs.csv').open('w',newline='') as ef,(out/'agreement.csv').open('w',newline='') as pf:
        sw,ew,pw=[csv.writer(f) for f in [sf,ef,pf]]
        sw.writerow(['image_id','site','x','y','raw_index','smooth_index','raw_error_px','smooth_error_px'])
        ew.writerow(['image_id','site_a','site_b','distance_px','raw_bias_px','smooth_bias_px'])
        pw.writerow(['image_id','x','y','confidence','image_confidence'])
        for m in man:
            key=m['image_id']
            im,ref=data.read_sample(dev/'frames',m)
            a,b=[points(preds[key,k]) for k in ('raw','gaussian')]
            raw,sm=[perf[key,k] for k in ('raw','gaussian')]
            t=time.perf_counter()
            scores,links=score(im,a,b,float(preds[key,'gaussian'][0]['image_confidence']))
            timing+=time.perf_counter()-t
            for z in preds[key,'gaussian']:pw.writerow([key,z['x'],z['y'],z['confidence'],scores['agreement']])
            audit_row=audit(key,ref,a,b,links,sw,ew)
            for tag,result in [('raw',raw),('smooth',sm)]:
                check(audit_row['both']+audit_row[tag+'_only']==int(result['tp']),'matches')
                check(abs(audit_row[tag+'_error_total']-float(result['matched_distance_sum_px']))<1e-8,'error sum')
            ff.append(dict(image_id=key,group_id=m['group_id'],noise_level=m['noise_level'],
                tp=int(sm['tp']),fn=int(sm['fn']),fp=int(sm['fp']),f1=float(sm['f1']),raw_f1=float(raw['f1']),
                **scores,**audit_row))
    run.write_csv(out/'frames.csv',ff)
    all_stats=[dict(stratum=key,**summarize(part)) for key,part in subsets(ff)]
    run.write_csv(out/'measurement.csv',all_stats)
    report=[dict(stratum=key,**r) for key,part in subsets(ff) for rank in RANKS for r in curves(part,rank)]
    run.write_csv(out/'coverage.csv',report)
    rescored=run.evaluate(dev/'frames',out/'agreement.csv',out/'agreement-rescore',split='validation',tolerance=2.)
    for a,b in zip(rescored['methods']['participant']['selective'],curves(ff,'agreement')):
        check(all(a[k]==b[k] for k in ('n_images','accepted_images','reliable_yield','accepted_failure_rate','f1')),'scoring check')
    fixed={r['rank']:r for r in report if r['stratum']=='all' and r['requested_coverage']==.75}
    chosen=max(('starter','noise'),key=lambda k:fixed[k]['accepted_pass'])
    print('At 75 percent:',{k:v['accepted_pass'] for k,v in fixed.items()},flush=True)
    bs=bootstrap(ff,chosen)
    run.write_csv(out/'paired_draws.csv',[dict(draw=i,**{k:z[i] for k,z in bs.items()}) for i in range(len(bs[chosen]))])
    intervals={k:[float(x) for x in np.percentile(z,[2.5,50.,97.5])] for k,z in bs.items()}
    ga=fixed['agreement']['accepted_pass']-fixed[chosen]['accepted_pass']
    stats=all_stats[0]
    candidates=[r for r in ff if r['f1']>=.8 and r['edges']>r['smooth_edges']]
    if candidates:
        lost=lambda r:1-r['smooth_edges']/r['edges']
        median=np.median([lost(r) for r in candidates])
        case=min(candidates,key=lambda r:(abs(lost(r)-median),r['image_id']))
    else:
        case=min([r for r in ff if r['f1']>=.8 and r['shared_edges']],key=lambda r:(-r['smooth_common_absolute_total']/r['shared_edges'],r['image_id']))
    bad=min(ff,key=lambda r:(r['f1'],r['image_id']))
    log.update(status='verified',completed=now(),seconds=time.perf_counter()-t0,score_seconds=timing,
        comparator=chosen,gain_passes=ga,gain_pp=100*ga/len(ff),headroom=fixed[chosen]['headroom'],
        ranking_filter=ga>=12 and intervals['yield_gain_pp'][0]>0,
        examples=[case['image_id'],bad['image_id']],intervals=intervals,
        hashes={f.relative_to(out).as_posix():sha(f) for f in sorted(out.rglob('*')) if f.is_file() and f.name!='receipt.json'})
    save(out/'receipt.json',log)
    print('Comparison complete.',chosen,ga,'passes, headroom',fixed[chosen]['headroom'],flush=True)
    return log
if __name__=='__main__':analyze(sys.argv[1],sys.argv[2])
