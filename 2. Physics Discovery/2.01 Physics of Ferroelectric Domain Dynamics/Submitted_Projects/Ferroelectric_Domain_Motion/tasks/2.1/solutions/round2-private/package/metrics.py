import numpy as np
from scipy import ndimage as ndi

def wall(m):
    return m & ~ndi.binary_erosion(m, border_value=1)

def measures(last, pred, target):
    if any(x.dtype!=bool or x.shape!=target.shape for x in (last,pred,target)):
        raise ValueError("invalid mask")
    edge = wall(last)
    near = ndi.distance_transform_edt(~edge)<=3 if edge.any() else np.zeros_like(edge)
    changed = target!=last
    error = pred!=target
    result = {}
    for region,m in [("near",near),("far",~near)]:
        for label,subset in [("moving",changed),("stable",~changed)]:
            use = m & subset
            result[region+"_"+label] = int(use.sum())
            result[region+"_"+label+"_errors"] = int((use & error).sum())
    p,q = wall(pred),wall(target)
    result["one_empty"] = int(p.any()!=q.any())
    if p.any() and q.any():
        d = (ndi.distance_transform_edt(~p)[q].mean()+ndi.distance_transform_edt(~q)[p].mean())/2
    else:
        d = result["one_empty"] * np.hypot(*p.shape)
    result.update(errors=int(error.sum()), wall_px=float(d), pred_high=int(pred.sum()),
                  prev_high=int(last.sum()),target_high=int(target.sum()))
    assert result["errors"]==sum(v for k,v in result.items() if k.endswith("_errors"))
    return result

def summarize(rows):
    out = {k:sum(r[k] for r in rows) for k in rows[0] if k.startswith(("near","far")) or k in ("errors","one_empty")}
    out.update(n=len(rows), fraction=out["errors"]/(len(rows)*60270),
               mean_wall_px=float(np.mean([r["wall_px"] for r in rows])))
    return out
