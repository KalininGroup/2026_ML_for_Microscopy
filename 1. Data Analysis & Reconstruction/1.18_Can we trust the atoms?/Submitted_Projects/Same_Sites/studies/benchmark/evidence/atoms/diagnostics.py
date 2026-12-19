"""Descriptive stress tests after looking at the development results. No tuning.
The comparison uses the same Gaussian detections throughout. Extra views never become inputs.
"""
from pathlib import Path
import numpy as np
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import measure as m
import validate as v
from validate import rows,read,sha,check,save,run,data
from scipy.ndimage import gaussian_filter
from collections import Counter

def controls(im,nraw,nsmooth,starter,noise):
    lo,hi=np.percentile(im,[1,99])
    scaled=(im-lo)/max(1e-12,hi-lo)
    res=scaled-gaussian_filter(scaled,1)
    return dict(nonzero=float(np.mean(im!=0)),above_min=float(np.mean(im>im.min())),
        shifted_nonzero=float(np.mean((im+1)!=0)),
        count_gap=-abs(nraw-nsmooth),relative_gap=-abs(nraw-nsmooth)/max(1,nraw+nsmooth),
        raw_ratio=-nraw/max(1,nsmooth),mean_intensity=float(im.mean()),
        mean_residual=float(np.abs(res).mean()),intensity_sd=float(im.std()),
        reverse_starter=-starter,reverse_noise=-noise,reverse_count=-nsmooth,
        zero_share=float(np.mean(im==0)),residual_zero=float(np.mean(res==0)))
additional=['nonzero','above_min','shifted_nonzero','count_gap','relative_gap','raw_ratio','mean_intensity',
            'mean_residual','intensity_sd','reverse_starter','reverse_noise','reverse_count','zero_share']
def diagnostic(dev,ana,out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    check(read(ana/'receipt.json')['status']=='verified','requires finished analysis')
    ff=[]
    byid={r['image_id']:r for r in rows(ana/'frames.csv')}
    for item in v.validate(dev/'frames',500):
        r=byid[item['image_id']]
        im,_=data.read_sample(dev/'frames',item)
        z={k:float(u) if k not in ('image_id','group_id','noise_level') else u for k,u in r.items()}
        z.update(controls(im,int(r['raw_n']),int(r['smooth_n']),z['starter'],z['noise']))
        ff.append(z)
    run.write_csv(out/'image_signals.csv',ff)
    ranks=m.RANKS+additional
    curves=[]; signals=[];choices=[]
    for level,part in m.subsets(ff):
        for name in ranks:
            ordered=sorted(part,key=lambda r:(-r[name],r['image_id']))
            for coverage in (.25,.5,.75,1.):
                k=int(np.ceil(coverage*len(part)))
                selected=ordered[:k]
                failed=[x for x in selected if x['f1']<.8]
                rejected=ordered[k:]
                totals=lambda field:sum(int(r[field]) for r in selected)
                curves.append(dict(level=level,rank=name,coverage=coverage,frames=len(part),accepted=k,
                 passes=k-len(failed),failures=len(failed),yield_pct=100*(k-len(failed))/len(part),
                 retained_edges=totals('smooth_edges'),edges=totals('edges'),
                 pair_availability_pct=100*totals('smooth_edges')/totals('edges'),
                 average_image_availability_pct=100*float(np.mean([r['smooth_edges']/r['edges'] for r in selected if r['edges']])),
                 lost_third=sum(r['edges']>0 and 3*r['smooth_edges']<=2*r['edges'] for r in selected),
                 lost_tenth=sum(r['edges']>0 and 10*r['smooth_edges']<=9*r['edges'] for r in selected),
                 perfect_pairs=sum(r['edges']>0 and r['smooth_edges']==r['edges'] for r in selected),
                 ties=sum(r[name]==selected[-1][name] for r in part),
                 headroom=min(len(failed),sum(r['f1']>=.8 for r in rejected))))
                if level=='all' and coverage==.75 and name in ('starter','noise','agreement','constant','nonzero','count_gap'):
                    for i,z in enumerate(ordered):
                        choices.append(dict(rank=name,image_id=z['image_id'],place=i+1,score=z[name],keep=int(i<k),
                                            passes=int(z['f1']>=.8),smooth_edges=int(z['smooth_edges']),edges=int(z['edges'])))
        signals.append(dict(level=level,frames=len(part),fail=sum(r['f1']<.8 for r in part),
                **{name+'_median':float(np.median([r[name] for r in part])) for name in ['starter','noise','agreement','nonzero','residual_zero']},
                zero_mad=sum(r['noise']==0 for r in part),zero_mad_failure=sum(r['noise']==0 and r['f1']<.8 for r in part),
                high_failure=sum(r['starter']>=.99 and r['f1']<.8 for r in part)))
    run.write_csv(out/'stress.csv',curves)
    run.write_csv(out/'noise.csv',signals)
    run.write_csv(out/'selections.csv',choices)
    kept={x['image_id'] for x in choices if x['rank']=='agreement' and x['keep']==1}
    base={x['image_id'] for x in choices if x['rank']=='starter' and x['keep']==1}
    nonzero={x['image_id'] for x in choices if x['rank']=='nonzero' and x['keep']==1}
    severe=[r for r in ff if r['image_id'] in kept and r['edges'] and 3*r['smooth_edges']<=2*r['edges']]
    offsets=[r for r in ff if r['shifted_nonzero']==1]
    result=dict(label='Post hoc controls on the same development frames only', code=sha(__file__),time=v.now(),
        parents_with_failures=len(set(r['group_id'] for r in ff if r['f1']<.8)),
        accepted_by_agreement_and_starter=len(kept&base),accepted_by_agreement_and_nonzero=len(kept&nonzero),
        parents_in_retained_third_loss=len(set(r['group_id'] for r in severe)),
        all_nonzero_after_unit_offset=len(offsets),total_frames=len(ff),
        severe_by_parent=Counter(r['group_id'] for r in severe),
        parent_count=len(set(x['group_id'] for x in ff)))
    save(out/'summary.json',result)
    return result
if __name__=='__main__':
    d=Path(sys.argv[1])
    print(diagnostic(d/'development',d/'analysis',d/'diagnostic'))
