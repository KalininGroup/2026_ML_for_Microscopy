import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter
from scipy.spatial import cKDTree
from starter.metrics import match_coordinates, localization_metrics
SHIFT = .5
def support(image, prediction):
    # Score the discrepancy with local high-contrast peaks at a smaller spacing.
    # No extra frames, scene statistics or labels. This cannot alter any detection.
    q = prediction["xy"]
    if not len(q):
        return 0.
    z = np.diff(np.diff(image, axis=1),axis=0)
    noise = np.median(np.abs(z-np.median(z))) / (2*.6745)
    lo, hi = np.percentile(image, [1,99])
    noise /= max(hi-lo, 1e-12)
    e = prediction["processed"]
    detail = e - uniform_filter(e, 9)
    y,x = np.where((detail == maximum_filter(detail,5)) & (detail>0))
    if not len(x):
        return 0.
    h = detail[y,x]
    scale = np.quantile(h,.9)
    threshold = max(.32*scale, 1.05*noise)
    weight = 1/(1+np.exp(np.clip((threshold-h)/(.06*scale+.12*noise+1e-12),-50,50)))
    dist, nearest = cKDTree(q).query(np.column_stack([x,y]))
    found = np.zeros(len(q))
    np.maximum.at(found, nearest, weight*(dist<=2))
    return float(2*found.sum()/(len(q)+weight.sum()))


def evaluate(pred, truth):
    q = pred["xy"]
    pairs, err = match_coordinates(q,truth,2.)
    m = localization_metrics(q,truth,2.)
    links = {int(j):int(i) for i,j in pairs}
    extra = sorted(set(range(len(q)))-set(links.values()))
    missing = sorted(set(range(len(truth)))-set(links))
    shifted = sorted(int(j) for (_,j),e in zip(pairs,err) if e>SHIFT)
    assert (len(links),len(extra),len(missing)) == (m["tp"],m["fp"],m["fn"])
    return dict(**m, shifted=len(shifted)), dict(xy=q.tolist(),confidence=pred["confidence"].tolist(),
        matched=links, extra=extra, missing=missing, shifted=shifted)


def paired(a,b):
    common = sorted(a["matched"].keys() & b["matched"].keys())
    def point(p,j):
        return np.array(p["xy"][p["matched"][j]])
    shifts = [float(np.linalg.norm(point(a,j)-point(b,j))) for j in common]
    return dict(lost=sorted(set(b["missing"])-set(a["missing"])),
                recovered=sorted(set(a["missing"])-set(b["missing"])),
                common=common, displacement_px=shifts,
                moved=[j for j,d in zip(common,shifts) if d>SHIFT])


