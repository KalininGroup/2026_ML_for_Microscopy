"""Shared 2D TEM and SEM features. Square pixels. Mask values 0/1 or 0/255."""
import numpy as np
import cv2
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import skeletonize

def binary(a):
    if not isinstance(a,np.ndarray):
        with Image.open(a) as im: a=np.array(im)
    if a.ndim!=2 or not np.isin(a,[0,1,255]).all():raise ValueError('Expected a binary 2D mask.')
    return a!=0

def extract_features(mask,nm_px,valid=None,details=False):
    """Measure one 2D mask on its native grid. Width is a provisional digital EDT estimate."""
    s=float(nm_px)
    if not 0<s<np.inf:raise ValueError('Invalid XY calibration')
    a=binary(mask)
    v=np.ones_like(a) if valid is None else binary(valid)
    if a.shape!=v.shape or not v.any():raise ValueError('Check valid region')
    a &= v
    sk=skeletonize(a)
    k=np.ones((3,3),np.uint8)
    labeled,components=ndi.label(a,k)
    # Count diagonal edges only where no shorter 4-connected path exists.
    h=sk[:,:-1]&sk[:,1:];vert=sk[:-1]&sk[1:]
    u,w,b,d=sk[:-1,:-1],sk[:-1,1:],sk[1:,:-1],sk[1:,1:]
    diag=u&d&~w&~b;other=w&b&~u&~d
    length=s*(h.sum()+vert.sum()+np.sqrt(2)*(diag.sum()+other.sum()))/1000
    degree=np.zeros_like(a,dtype='uint8')
    degree[:,:-1]+=h;degree[:,1:]+=h;degree[:-1]+=vert;degree[1:]+=vert
    degree[:-1,:-1]+=diag;degree[1:,1:]+=diag;degree[:-1,1:]+=other;degree[1:,:-1]+=other
    # Exclude locations where the medial disk reaches an unknown area or image edge.
    y,x=np.where(sk)
    radii=cv2.distanceTransform(a.astype("uint8"),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[y,x]
    edge=np.minimum.reduce([y+1,x+1,a.shape[0]-y,a.shape[1]-x]).astype(float)
    if not v.all():edge=np.minimum(edge,cv2.distanceTransform(v.astype("uint8"),cv2.DIST_L2,cv2.DIST_MASK_PRECISE)[y,x])
    safe=radii<edge
    widths=2*s*radii[safe&(degree[y,x]==2)]
    use=safe&(degree[y,x]==2)
    labels=labeled[y,x]
    ids=labels[use]
    ends=safe&(degree[y,x]==1)
    pts=np.column_stack([x[ends],y[ends]])
    gaps=[]
    if len(pts)>1:
        from scipy.spatial import cKDTree
        dist,idx=cKDTree(pts).query(pts,k=2)
        for i,j in enumerate(idx[:,1]):
            if j<=i or idx[j,1]!=i or labels[ends][i]==labels[ends][j] or dist[i,1]*s>500:continue
            u1,u2=pts[i],pts[j]
            xx,yy=np.linspace(u1,u2,int(2*dist[i,1])+2).round().astype(int).T
            if v[yy,xx].all():gaps.append([*u1,*u2,dist[i,1]*s])
    def val(fn):return float(fn(widths)) if len(widths) else float('nan')
    metrics=dict(valid_pct=100*v.mean(),positive_px=int(a.sum()),area_um2=a.sum()*(s/1000)**2,
                components=int(components),skeleton_um=length,internal_endpoints=int(ends.sum()),
                largest_skeleton_fraction=np.bincount(labels).max()/len(labels) if len(labels) else np.nan,
                candidate_gaps=len(gaps),edt_samples=len(widths),edt_mean_nm=val(np.mean),
                edt_median_nm=val(np.median),edt_sd_nm=val(np.std),
                edt_min_nm=val(np.min),edt_max_nm=val(np.max),
                p5_nm=val(lambda z:np.percentile(z,5)),p95_nm=val(lambda z:np.percentile(z,95)),
                p10_nm=val(lambda z:np.percentile(z,10)),p90_nm=val(lambda z:np.percentile(z,90)),
                width_cv=val(lambda z:z.std()/z.mean()))
    if details:return metrics,np.column_stack([x[use],y[use],ids,widths]),gaps
    return metrics
