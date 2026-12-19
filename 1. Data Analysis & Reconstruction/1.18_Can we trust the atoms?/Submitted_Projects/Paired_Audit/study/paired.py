"""Descriptive audit of two official baselines by reference ID. No fitting.
Francisco Angulo de Lafuente, MIT.
"""
from pathlib import Path
import numpy as np
from atoms_challenge.data import read_manifest, read_sample
from atoms_challenge.run import write_csv
from atoms_challenge.baseline import predict
from atoms_challenge.metrics import localization_metrics, match_coordinates, pooled, selective_curve
from .analysis import dump

def describe(pairs):
    both=[r for r in pairs if r['status']=='both']
    raw=np.array([r['raw_error_px'] for r in both])
    smooth=np.array([r['gaussian_error_px'] for r in both])
    shift=np.array([r['displacement_px'] for r in both])
    counts={k:sum(r['status']==k for r in pairs) for k in ('both','raw_only','gaussian_only','neither')}
    def stats(x):
        return {'mean':float(x.mean()),'median':float(np.median(x))} if len(x) else {'mean':None,'median':None}
    return dict(references=len(pairs),**counts,
                closer_after=int((smooth<raw).sum()),further_after=int((smooth>raw).sum()),
                unchanged=int((smooth==raw).sum()),common_raw_px=stats(raw),common_gaussian_px=stats(smooth),
                change_px=stats(smooth-raw),displacement_px=stats(shift))

def compare(data,out):
    out=Path(out)
    out.mkdir(exist_ok=True,parents=True)
    pairs=[]
    metrics=[]
    dets=[]
    by_image=[]
    for r in read_manifest(data,'test'):
        image,truth=read_sample(data,r)
        current=[]
        maps={}
        img=r['image_id']
        for name,sigma in (('raw',0.),('gaussian',1.)):
            u=predict(image,sigma=sigma,min_distance=4,threshold=.25)
            xy=u['xy']
            ij,err=match_coordinates(xy,truth,2.)
            maps[name]={int(j):(int(i),*map(float,xy[i]),float(e)) for (i,j),e in zip(ij,err)}
            refs={int(i):int(j) for i,j in ij}
            met=localization_metrics(xy,truth,2.)
            metrics.append(dict(image_id=img,method=name,image_confidence=u['image_confidence'],**met))
            for ix,((x,y),c) in enumerate(zip(xy,u['confidence'])):
                dets.append(dict(image_id=img,method=name,column=ix,x=x,y=y,confidence=c,
                                 image_confidence=u['image_confidence'],reference=refs.get(ix,'')))
        for j,(x,y) in enumerate(truth):
            a=maps['raw'].get(j)
            b=maps['gaussian'].get(j)
            status='both' if a and b else ('raw_only' if a else ('gaussian_only' if b else 'neither'))
            row=dict(image_id=img,reference=j,x=x,y=y,status=status)
            for name,val in [('raw',a),('gaussian',b)]:
                row.update({name+'_'+k:v for k,v in zip(('column','x','y','error_px'),val or ('',)*4)})
            row.update(displacement_px=float(np.hypot(a[1]-b[1],a[2]-b[2])) if a and b else '',
                       error_change_px=b[3]-a[3] if a and b else '')
            current.append(row)
        info=describe(current)
        by_image.append(dict(image_id=img,**{k:v for k,v in info.items() if not isinstance(v,dict)},
                             **{k+'_'+s:v[s] for k,v in info.items() if isinstance(v,dict) for s in v}))
        pairs.extend(current)
    report=describe(pairs)
    for name in ('raw','gaussian'):
        part=[r for r in metrics if r['method']==name]
        report[name]=dict(**pooled(part),failures=sum(r['f1']<.8 for r in part),
                          median_error_px=float(np.median([r[name+'_error_px'] for r in pairs if r[name+'_error_px']!=''])),
                          selective=selective_curve(part))
        assert report[name]['tp']==report['both']+report[name+'_only']
        assert len(pairs)==report[name]['tp']+report[name]['fn']
    assert len(pairs)==702
    a=report['raw']['mean_error_px']
    b=report['gaussian']['mean_error_px']
    delta=report['change_px']['mean']
    report.update(all_match_difference_px=b-a,composition_remainder_px=b-a-delta)
    dump(out/'summary.json',report)
    for name,rows in [('by_image',by_image),('references',pairs),('metrics',metrics),('detections',dets)]:
        write_csv(out/(name+'.csv'),rows)

