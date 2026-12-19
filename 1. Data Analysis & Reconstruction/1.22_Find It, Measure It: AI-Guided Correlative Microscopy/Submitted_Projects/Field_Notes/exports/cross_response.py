"""One interpretable, supplier-only cross-response with explicit rejection."""
from scipy.ndimage import gaussian_filter, minimum_filter

import numpy as np

AXES=("x","y")
SCALES={"narrow":(.6,3),"main":(1.,4),"wide":(2.,8)}
GUARD=18


def signed_r(a,b):
    if len(a)<64 or min(a.std(),b.std())<=1.e-12:
        return None
    return float(np.corrcoef(a,b)[0,1])


def rmse(a,b):
    return float(np.sqrt(np.mean((a-b)**2))) if len(a) else None


def supports(quads,height,prior=None):
    ne,nw,se,sw=quads
    total=ne+nw+se+sw
    valid=np.isfinite(quads).all(axis=0)&np.isfinite(height)&(total>0)
    if prior is not None:
        valid &= prior
    support=minimum_filter(valid.astype(np.uint8),size=19,mode="constant",cval=0).astype(bool)
    fields=(ne+se-nw-sw,se+sw-ne-nw,nw+se-ne-sw)
    normalized=[np.divide(v,total,out=np.zeros_like(total),where=valid) for v in fields]
    return valid,support,normalized


def smooth(value,known,scale):
    sigma,radius=SCALES[scale]
    return gaussian_filter(np.where(known,value,0.),sigma,radius=radius,mode="constant",cval=0)


def fields(quads,height,pitch,prior=None):
    valid, keep, values=supports(quads,height,prior)
    results={}
    for name in SCALES:
        gradients=np.gradient(smooth(height,valid,name),pitch[1],pitch[0])
        results[name]=(np.stack([smooth(q,valid,name) for q in values],axis=-1),
                       np.stack(gradients[::-1],axis=-1))
    return keep,results


def corners(shape):
    h,w=shape
    return [(x,y,x+w//8,y+h//8) for y in (0,h-h//8) for x in (0,w-w//8)]


def cut(box):
    x,y,z,w=box
    return np.s_[y:w,x:z]


def overlap(a,b):
    return a[0]<b[2] and a[2]>b[0] and a[1]<b[3] and a[3]>b[1]


def expand(box,margin):
    return (box[0]-margin,box[1]-margin,box[2]+margin,box[3]+margin)


def inverse_footprint(bounds,bsd_center,fire_center,scale):
    """Conservative native FIRE source support with bilinear halo."""
    delta=(np.asarray(bounds,dtype=float).reshape(2,2)-bsd_center)/scale
    corners=delta+fire_center
    return (*np.floor(corners[0]-1).astype(int).tolist(),*np.ceil(corners[1]+2).astype(int).tolist())


def guarded(box, train_boxes, mapping=None, all_mappings=()):
    expanded=[expand(b,GUARD) for b in train_boxes]
    if any(overlap(box,b) for b in expanded):
        return "intersects BSD training guard"
    if mapping is not None:
        native=inverse_footprint(box,*mapping)
        if any(overlap(native,inverse_footprint(b,*prior))
               for b in expanded for prior in all_mappings):
            return "intersects conservative FIRE training-image guard"
    return None


def block_features(quads,supplier,pitch,box):
    roi=cut(box)
    mask,raw=fields(quads[:,roi[0],roi[1]],supplier[roi],pitch)
    return int(mask.sum()),float(mask.mean()),{k:(x[mask],y[mask]) for k,(x,y) in raw.items()}


def gather(blocks,scale,axis):
    x=np.concatenate([r[scale][0] for r in blocks])
    y=np.concatenate([r[scale][1][:,axis] for r in blocks])
    return x,y


def model_fit(x,y,axis):
    issues=[]
    if not len(x):
        return None,None,["no common training pixels"],None
    mean=x.mean(axis=0)
    std=x.std(axis=0)
    mid=float(y.mean())
    a=x[:,axis]-mean[axis]
    scalar=float(a@(y-mid)/(a@a)) if a.std()>1.e-12 else 0.
    base=(float(mean[axis]),mid,scalar)
    if min(std)<=1.e-4:
        issues.append("contrast excitation below floor")
    if y.std()<=1.e-5:
        issues.append("supplier slope excitation below floor")
    condition=None
    if min(std)>1.e-4:
        z=(x-mean)/std
        current=np.linalg.cond(z)
        condition=float(current) if np.isfinite(current) else None
        if condition is None or condition>30:
            issues.append("standardized design condition above 30")
    if issues:
        return None,base,issues,condition
    beta=np.linalg.solve(z.T@z+.01*len(x)*np.eye(3),z.T@(y-mid))/std
    return dict(offset=float(mid-mean@beta),coefficient=beta.tolist(),std=std.tolist()),base,[],condition


def predictions(x,model,base,axis):
    result={}
    if base is not None:
        center,mid,slope=base
        result.update(axis_only=mid+(x[:,axis]-center)*slope,
                      constant=np.full(len(x),mid))
    if model is not None:
        result["cross_response"]=x@np.asarray(model["coefficient"])+model["offset"]
    return result


def metrics(pred,target):
    return {key:dict(r=signed_r(a,target),rmse=rmse(a,target)) for key,a in pred.items()}


def relative_stability(full, folds):
    if full is None or any(m is None for m in folds):
        return None,None
    units=np.asarray(full["std"])
    a=np.asarray(full["coefficient"])*units
    b=[np.asarray(m["coefficient"])*units for m in folds]
    lengths=[np.linalg.norm(v) for v in b]
    ref=np.linalg.norm(a)
    if ref<=1.e-15 or min(lengths)<=1.e-15:
        return None,None
    return min(float(a@v/(ref*s)) for v,s in zip(b,lengths,strict=True)),float(max(lengths)/min(lengths))


def fit_axis(blocks,counts,axis):
    full,base,issues,condition=model_fit(*gather(blocks,"main",axis),axis)
    folds=[]
    records=[]
    added={scale:[] for scale in SCALES}
    for i,data in enumerate(blocks):
        fitted,control,errors,cond=model_fit(*gather([r for j,r in enumerate(blocks) if i!=j],"main",axis),axis)
        folds.append(fitted)
        sensitivity={}
        for scale in SCALES:
            x,y=data[scale]
            target=y[:,axis]
            values=predictions(x,fitted,control,axis)
            added[scale].append((values,target))
            sensitivity[scale]=metrics(values,target)
        records.append(dict(held_out_corner=i+1,pixels=counts[i],condition=cond,
                            training_issues=errors,compared=sensitivity))
    pooled={}
    for scale, each in added.items():
        keys=set.intersection(*(set(v) for v,_ in each))
        total=np.concatenate([y for _,y in each])
        pooled[scale]=metrics({k:np.concatenate([v[k] for v,_ in each]) for k in sorted(keys)},total)
    main=pooled["main"]
    verdict=list(issues)
    if min(counts)<256:
        verdict.append("fewer than 256 common pixels in at least one corner")
    if any(m is None for m in folds):
        verdict.append("at least one three-corner design failed")
    c=main.get("cross_response",{})
    score=c.get("r")
    error=c.get("rmse")
    if score is None or score<.35:
        verdict.append("pooled held-out signed r below 0.35 or undefined")
    if error is None or not main.get("constant") or error>.80*main["constant"]["rmse"]:
        verdict.append("held-out RMSE did not beat 0.80 times constant")
    if error is None or not main.get("axis_only") or error>.95*main["axis_only"]["rmse"]:
        verdict.append("held-out RMSE did not beat 0.95 times single-axis")
    good=0
    for record in records:
        values=record["compared"]["main"]
        pair=values.get("cross_response",{})
        if pair.get("r") is not None and pair["r"]>0 and pair["rmse"]<values["constant"]["rmse"]:
            good+=1
    if good<3:
        verdict.append("fewer than three individually positive improving corners")
    cosine,ratio=relative_stability(full,folds)
    if cosine is None or cosine<.80 or ratio is None or ratio>2.5:
        verdict.append("coefficient direction or vector magnitude unstable")
    return dict(accepted=not verdict,model=full if not verdict else None,
                single_axis_baseline=list(base) if base is not None else None,
                issues=verdict,full_condition=condition,minimum_fold_direction_cosine=cosine,
                fold_norm_ratio=ratio,improved_corner_count=good,
                fold_reports=records,pooled_heldout_all_scales=pooled)


def train(quads,supplier,pitch):
    bounds=corners(supplier.shape)
    if min(supplier.shape)//8<19:
        raise ValueError("Spatial corner blocks too small for a full support stencil")
    rows=[block_features(quads,supplier,pitch,b) for b in bounds]
    counts,area,blocks=zip(*rows)
    return dict(training_boxes_xyxy=bounds,corner_pixels=counts,corner_support_fractions=area,
                axes={name:fit_axis(blocks,counts,i) for i,name in enumerate(AXES)})

