"""Supplementary scene bootstrap of the prespecified secondary column endpoint.
Added after seeing the pilot tie, before reading any test results. No promotion role.
Francisco Angulo de Lafuente, MIT.
"""
import bootstrap_paths
from pathlib import Path
import numpy as np
import csv, json, sys
from study.model import ARMS

def flagged(w,groups,bad,block=1024):
    """The input is sorted, worst first (reverse of the retention order).
    Compute exact lower-tail flagged false positives for each scene resample.
    Combine complete blocks, then take the relevant multiplicities in the cutoff block.
    Float64 represents all integer counts here exactly.
    """
    g=w.shape[1]; n=len(groups); draws=len(w)
    b=(n+block-1)//block
    flat=np.arange(n)//block*g+groups
    hist=np.bincount(flat,minlength=b*g).reshape(b,g).astype(float)
    hist_bad=np.bincount(flat,weights=bad,minlength=b*g).reshape(b,g)
    prec=np.cumsum(w@hist.T,axis=1,dtype=np.int64)
    num=prec[:,-1]
    # N - ceil(.90*N) = floor(N/10) for integer N.
    k=num//10
    last=np.sum(prec<k[:,None],axis=1)
    assert (last<b).all()
    q=np.arange(draws)
    done=np.where(last>0,prec[q,last-1],0)
    remaining=k-done
    accepted_bad=np.where(last>0,np.cumsum(w@hist_bad.T,axis=1)[q,last-1],0.).astype(int)
    for i in range(0,draws,128):
        r=slice(i,i+128)
        indices=last[r,None]*block+np.arange(block)
        sel=np.minimum(indices,n-1)
        m=w[np.arange(i,min(i+128,draws))[:,None],groups[sel]].astype(int)
        m[indices>=n]=0
        take=np.minimum(m,np.maximum(0,remaining[r,None]-m.cumsum(1)+m))
        assert np.array_equal(take.sum(1),remaining[r])
        accepted_bad[r]+=(take*bad[sel]).sum(1)
    assert (accepted_bad<=k).all()
    return np.column_stack((accepted_bad,k-accepted_bad,k,num))

def test_exact():
    rng=np.random.default_rng(42)
    for n in (1,9,10,20,21,99,831):
        gi=rng.integers(0,5,n)
        bad=rng.integers(0,2,n)
        w=rng.multinomial(5,np.full(5,.2),330)
        ans=flagged(w,gi,bad,block=11)
        for actual,weights in zip(ans,w):
            arr=np.repeat(bad,weights[gi])
            k=len(arr)//10
            assert np.array_equal(actual,[sum(arr[:k]),k-sum(arr[:k]),k,len(arr)])

def supplement(folder,dest):
    folder=Path(folder)
    dest=Path(dest);dest.mkdir(exist_ok=True,parents=True)
    with (folder/'images.csv').open(encoding='utf-8',newline='') as f:
        rows=list(csv.DictReader(f))
    assert [r['image_id'] for r in rows]==sorted(r['image_id'] for r in rows)
    met=json.loads((folder/'analysis.json').read_text())
    with np.load(folder/'columns.npz',allow_pickle=False) as nd:
        ii=nd['image_index'];bad=1-nd['matched'];number=nd['column']
        arms={k:nd[k] for k in ARMS}
    unique,mapping=np.unique([r['group_id'] for r in rows],return_inverse=True)
    ng=len(unique)
    rng=np.random.Generator(np.random.PCG64(1182026))
    w=rng.multinomial(ng,np.full(ng,1/ng),4000).astype(float)
    means={}
    results={}
    differences=[]
    metrics=[]
    statistics={}
    for arm,values in arms.items():
        worst=np.lexsort((number,ii,-values))[::-1]
        k=len(worst)//10
        idx=worst[:k]
        x=met['methods'][arm]['points_90']
        e=int(bad[idx].sum())
        assert (e,k-e)==(x['flagged_unmatched'],x['flagged_matched'])
        means[arm]=dict(total=len(worst),flagged=k,correct_alerts=e,
            false_alerts=k-e,alert_precision=e/k,unmatched_recall=e/int(bad.sum()),
            matched_retention=1-(k-e)/int((1-bad).sum()),max_flagged_score=float(values[idx[-1]]))
        results[arm]=flagged(w,mapping[ii[worst]],bad[worst])
        mask=np.zeros(len(bad),bool);mask[idx]=True
        statistics[arm]=mask
        counts=np.bincount(ii[idx],minlength=len(rows))
        errors=np.bincount(ii[idx],weights=bad[idx],minlength=len(rows)).astype(int)
        for i,row in enumerate(rows):
            metrics.append(dict(image_id=row['image_id'],method=arm,predictions=int(row['tp'])+int(row['fp']),
                                unmatched=int(row['fp']),flagged=counts[i],correct_alerts=errors[i],
                                false_alerts=counts[i]-errors[i],unmatched_retained=int(row['fp'])-errors[i]))
    ci={}
    for ref in ('confidence','stability','confidence_fit','patch'):
        d=results['pixelflow'][:,0]-results[ref][:,0]
        difference=means['pixelflow']['correct_alerts']-means[ref]['correct_alerts']
        # A positive change favors PixelFlow. Quantile limits are conditional on the readout.
        tail=np.quantile(d,[.025,.975])
        frac=np.quantile(d/results[ref][:,2],[.025,.975])
        paired=statistics['pixelflow']^statistics[ref]
        ponly=paired&statistics['pixelflow']
        bonly=paired&statistics[ref]
        assert int(bad[ponly].sum()-bad[bonly].sum())==difference
        ci[ref]=dict(delta_correct_alerts=difference,ci95=tail.tolist(),delta_precision=difference/k,
                     precision_ci95=frac.tolist(),different_alerts_each=int(ponly.sum()),
                     unmatched_flagged_only_by_pixelflow=int(bad[ponly].sum()),
                     unmatched_flagged_only_by_comparator=int(bad[bonly].sum()))
    js=dict(note='Supplement added after pilot. Paired 4000 whole-scene resamples, fixed point coverage and readout. No method selection.',
            groups=ng,images=len(rows),arms=means,delta_pixelflow_minus=ci)
    (dest/'point_uncertainty.json').write_text(json.dumps(js,indent=2,allow_nan=False)+'\n')
    np.savez_compressed(dest/'point_bootstrap.npz',**results)
    with (dest/'alert_by_image.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=metrics[0])
        writer.writeheader();writer.writerows(metrics)
    print(met['stage'],json.dumps(ci['patch']))

if __name__=='__main__':
    test_exact()
    supplement(sys.argv[1],sys.argv[2])
