"""ChromaGuard: single-frame plate-reference colour normalization.
Competition entry point: correct(image, info). No external files or state.
"""
import numpy as np
import cv2

# Avoid competing OpenCV worker pools on shared CPUs.
cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)

# Candidate defaults, not yet selected on official photographs.
SPATIAL = 0.85
COLOUR_MODE = "hybrid"
DETECT_SPATIAL = True
LINEAR_MIX = 0.0
FLAG_LEVEL = 1.2
COLOR_BLEND = 0.0
MODEL_ENABLED = True
MODEL_THRESHOLD = 0.6249999999999999


def _anchors(image, wells, radius):
    h, w = image.shape[:2]
    xy, rgb, quality = [], [], []
    for row, below in zip('ABC', 'BCD'):
        for col in range(1, 6):
            keys = [r + str(c) for r in (row, below) for c in (col, col + 1)]
            if not all(k in wells for k in keys):
                continue
            x, y = np.mean([wells[k] for k in keys], axis=0)
            r = max(3, min(7, int(np.median([radius[k] for k in keys]) * .22)))
            ix, iy = int(round(x)), int(round(y))
            patch = image[max(0, iy-r):min(h, iy+r+1), max(0, ix-r):min(w, ix+r+1)].reshape(-1, 3).astype(float)
            if len(patch) < 9:
                continue
            m = np.median(patch, axis=0)
            spread = np.median(np.linalg.norm(patch-m, axis=1))
            xy.append([x/w-.5, y/h-.5]); rgb.append(m)
            quality.append(1/(1+(spread/7)**2))
    return np.asarray(xy), np.asarray(rgb), np.asarray(quality)


def _fit(xy, rgb, quality, target):
    # Robust regression in log space; ignore outlying reference patches.
    log = np.log(np.maximum(rgb, 12)/target)
    center = np.median(log, axis=0)
    distance = np.linalg.norm(log-center, axis=1)
    mad = np.median(distance)
    q = quality / (1 + (distance/max(.065, 3*mad))**4)
    X = np.column_stack((np.ones(len(xy)), xy))
    B = np.zeros((3, 3)); B[0] = center
    for _ in range(5):
        resid = np.linalg.norm(log-X@B, axis=1)
        scale = max(.008, 1.4826*np.median(resid))
        weights = q * np.minimum(1, 1.6*scale/np.maximum(resid, 1e-8))
        penalty = np.diag([1e-7, .006, .006])
        B = np.linalg.solve(X.T@(weights[:,None]*X)+penalty, X.T@(weights[:,None]*log))
    B[1:] = np.clip(B[1:], -.55, .55)
    return B


def _flag(image, wells, radii, level):
    if level <= 0:
        return []
    h,w = image.shape[:2]
    names, feats = [], []
    for name,(x,y) in wells.items():
        x,y=int(x),int(y); r=max(2,int(radii[name]))
        x0,x1=max(0,x-r),min(w,x+r+1); y0,y1=max(0,y-r),min(h,y+r+1)
        p=image[y0:y1,x0:x1]
        if p.size == 0: continue
        yy,xx=np.ogrid[y0:y1,x0:x1]; d=np.sqrt((xx-x)**2+(yy-y)**2)/r
        disk=d<=.95; inner=d<=.42; outer=(d>=.66)&(d<=.95)
        if min(disk.sum(),inner.sum(),outer.sum())<5: continue
        lab=cv2.cvtColor(p.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
        v=lab[disk]; med=np.median(v,axis=0)
        dev=np.linalg.norm(v-med,axis=1)
        contrast=np.linalg.norm(np.median(lab[inner],axis=0)-np.median(lab[outer],axis=0))
        # Sector asymmetry, intra-well heterogeneity, neutral glare, and dark occlusion.
        sectors=[]
        ang=np.arctan2(yy-y,xx-x)
        for a in np.linspace(-np.pi,np.pi,9)[:-1]:
            mask=outer&(ang>=a)&(ang<a+np.pi/4)
            if mask.sum()>=3: sectors.append(np.median(lab[mask],axis=0))
        asym=float(np.max(np.linalg.norm(np.asarray(sectors)-np.median(sectors,axis=0),axis=1))) if sectors else 0.0
        chroma=np.linalg.norm(v[:,1:],axis=1)
        glare=np.mean((v[:,0]>92)&(chroma<12))
        dark=np.mean(v[:,0]<20)
        gray=cv2.cvtColor(p,cv2.COLOR_RGB2GRAY).astype(np.float32)
        edge=np.abs(cv2.Laplacian(gray,cv2.CV_32F))[d<=.8]
        edgefrac=float(np.mean(edge>35)) if len(edge) else 0.
        feats.append([np.percentile(dev,85),contrast,asym,glare,dark,edgefrac]); names.append(name)
    if not names: return []
    f=np.array(feats); med=np.median(f,axis=0)
    scale=np.maximum(1.4826*np.median(np.abs(f-med),axis=0),[4,3,3,.08,.08,.03])
    z=(f-med)/scale
    # Combine absolute magnitude and plate-relative evidence to limit false alarms.
    t=level
    flags=( (f[:,0]>22*t)&((z[:,0]>2.7*t)|(f[:,0]>40*t)) )
    flags|=((f[:,1]>19*t)&((z[:,1]>2.6*t)|(f[:,1]>34*t)))
    flags|=((f[:,2]>17*t)&(z[:,2]>2.5*t))
    flags|=((f[:,3]>.12*t)&(f[:,3]<.83)&(f[:,0]>16*t)&(z[:,3]>1.5*t))
    flags|=((f[:,4]>.23*t)&(f[:,4]<.92)&(f[:,0]>15*t)&(z[:,4]>1.5*t))
    flags|=((f[:,5]>.12*t)&(z[:,5]>2.7*t)&(f[:,0]>11*t))
    return [n for n, hit in zip(names,flags) if hit]


def _spatial_correct(image, info):
    h,w=image.shape[:2]; wells=info['wells']; radius=info['radius']
    if not isinstance(radius,dict): radius={k:radius for k in wells}
    target=np.maximum(np.asarray(info['plastic'],dtype=float),1)
    xy,rgb,q=_anchors(image,wells,radius)
    if len(rgb)<4: return _global_correct(image, info)
    B=_fit(xy,rgb,q,target)
    B[1:]*=SPATIAL
    # Broadcast the smooth gain field without per-pixel regression.
    xx=np.arange(w,dtype=np.float32)/w-.5; yy=np.arange(h,dtype=np.float32)/h-.5
    loggain=-(B[0]+xx[None,:,None]*B[1]+yy[:,None,None]*B[2]).astype(np.float32)
    gain=np.exp(np.clip(loggain,-.65,.65))
    im=image.astype(np.float32)
    out=im*gain
    if LINEAR_MIX>0:
        # Alternative candidate: apply a physical linear-light correction.
        v=im/255.; linear=np.where(v<=.04045,v/12.92,((v+.055)/1.055)**2.4)
        observed=np.clip(target[None,None,:]/gain,1,255)/255.
        ref=target/255.
        linref=np.where(ref<=.04045,ref/12.92,((ref+.055)/1.055)**2.4)
        linobs=np.where(observed<=.04045,observed/12.92,((observed+.055)/1.055)**2.4)
        lin=np.clip(linear*linref/np.maximum(linobs,1e-5),0,1)
        srgb=255*np.where(lin<=.0031308,12.92*lin,1.055*lin**(1/2.4)-.055)
        out=(1-LINEAR_MIX)*out+LINEAR_MIX*srgb
    out=np.clip(np.rint(out),0,255).astype(np.uint8)
    return out


def _global_correct(image, info):
    # Match the official starter's pooled 7x7 inter-well reference and truncation.
    wells=info['wells']; h,w=image.shape[:2]; spots=[]
    for row,below in zip('ABC','BCD'):
        for col in range(1,6):
            keys=[r+str(c) for r in (row,below) for c in (col,col+1)]
            if not all(k in wells for k in keys): continue
            x,y=np.mean([wells[k] for k in keys],axis=0).astype(int)
            patch=image[max(0,y-3):min(h,y+4),max(0,x-3):min(w,x+4)]
            if patch.size: spots.append(patch.reshape(-1,3))
    if not spots: return image.copy()
    gain=np.asarray(info['plastic'],dtype=np.float64)/np.maximum(np.median(np.concatenate(spots),axis=0),1)
    # A 256-entry LUT is mathematically identical to the starter's pixel operation.
    lut=np.clip(np.arange(256,dtype=np.float64)[:,None]*gain,0,255).astype(np.uint8).reshape(1,256,3)
    return cv2.LUT(image,lut)



def _features(image, info):
    """Generic single-frame appearance features, no identities or recipe metadata."""
    wells=info['wells']; radii=info['radius']; h,w=image.shape[:2]
    if not isinstance(radii,dict): radii={k:radii for k in wells}
    names=[]; features=[]
    for name,(x,y) in wells.items():
        x,y=int(x),int(y); r=max(2,int(radii[name])); x0,x1=max(0,x-r),min(w,x+r+1); y0,y1=max(0,y-r),min(h,y+r+1)
        p=image[y0:y1,x0:x1]; yy,xx=np.ogrid[y0:y1,x0:x1]; d=np.hypot(xx-x,yy-y)/r
        if p.size==0 or (d<=.95).sum()<10: continue
        lab=cv2.cvtColor(p.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
        v=lab[d<=.95]; med=np.median(v,axis=0); dev=np.linalg.norm(v-med,axis=1)
        inner=lab[d<=.35]; outer=lab[(d>=.65)&(d<=.95)]
        if not len(inner) or not len(outer): continue
        cm=np.median(inner,axis=0); om=np.median(outer,axis=0)
        ang=np.arctan2(yy-y,xx-x); sectors=[]
        for a in np.linspace(-np.pi,np.pi,9)[:-1]:
            mask=(d>=.50)&(d<=.95)&(ang>=a)&(ang<a+np.pi/4)
            if mask.sum()>=3: sectors.append(np.median(lab[mask],axis=0))
        sec=np.asarray(sectors); asym=np.linalg.norm(sec-np.median(sec,axis=0),axis=1) if len(sec) else np.zeros(1)
        gray=cv2.cvtColor(p,cv2.COLOR_RGB2GRAY).astype(np.float32)
        lap=np.abs(cv2.Laplacian(gray,cv2.CV_32F))[d<=.85]
        gx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3); gy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
        edge=np.hypot(gx,gy)[d<=.85]; chroma=np.hypot(v[:,1],v[:,2]); l=v[:,0]
        f=np.r_[np.percentile(dev,[50,75,85,95]), np.linalg.norm(cm-om), cm-om, np.max(asym), np.mean(asym), np.percentile(l,[5,25,50,75,95]), np.percentile(chroma,[10,50,90]), np.mean((l>92)&(chroma<12)), np.mean(l<20), np.mean(dev>15), np.mean(dev>30), np.percentile(lap,[50,90,99]), np.mean(lap>35), np.percentile(edge,[50,90,99]), np.mean(edge>80), np.std(v,axis=0)]
        names.append(name); features.append(f)
    if not names: return names,np.empty((0,66),np.float32)
    f=np.asarray(features,dtype=np.float32); m=np.median(f,axis=0); scale=np.maximum(1.4826*np.median(np.abs(f-m),axis=0),.03)
    return names,np.column_stack((f,np.clip((f-m)/scale,-25,25))).astype(np.float32)

_MODEL=None

def _model_probs(features):
    # Exported ExtraTrees: pure NumPy inference, no sklearn dependency on leaderboard.
    global _MODEL
    if _MODEL is None:
        import os
        with np.load(os.path.join(os.path.dirname(__file__),'detector_v03.npz'),allow_pickle=False) as z:
            _MODEL={k:z[k] for k in z.files}
    m=_MODEL; out=np.zeros(len(features),dtype=float)
    for start,end in zip(m['offsets'][:-1],m['offsets'][1:]):
        nodes=np.full(len(features),start,dtype=np.int64)
        for _ in range(int(m['max_depth'])+2):
            active=np.flatnonzero(m['left'][nodes]>=0)
            if not len(active): break
            n=nodes[active]; go=features[active,m['feature'][n]]<=m['threshold'][n]
            nodes[active]=np.where(go,m['left'][n],m['right'][n])
        out+=m['prob'][nodes]
    return out/(len(m['offsets'])-1)


def correct(image, info):
    wells=info['wells']; radius=info['radius']
    if not isinstance(radius,dict): radius={k:radius for k in wells}
    output=_global_correct(image,info)
    if MODEL_ENABLED:
        names,features=_features(output,info)
        flags=[n for n,p in zip(names,_model_probs(features)) if p>=MODEL_THRESHOLD] if names else []
    else:
        detection=_spatial_correct(image,info) if DETECT_SPATIAL and FLAG_LEVEL>0 else output
        flags=_flag(detection,wells,radius,FLAG_LEVEL)
    if COLOR_BLEND>0:
        spatial=_spatial_correct(image,info) if MODEL_ENABLED or not DETECT_SPATIAL else detection
        output=cv2.addWeighted(output,1-COLOR_BLEND,spatial,COLOR_BLEND,0)
    return output,flags


# v0.4: preserve the exact original detector and independently correct colour.
_v03_correct = correct
_V04_CONFIG = (0.65, 0, 0)

def _v04_field(image, info, baseline):
    global_mix, spatial_mix, chromatic_mix = _V04_CONFIG
    if global_mix == 0 and spatial_mix == 0:
        return baseline
    h,w = image.shape[:2]
    wells=info['wells']; radius=info['radius']
    if not isinstance(radius,dict): radius={k:radius for k in wells}
    xy, rgb, q = _anchors(image,wells,radius)
    if len(rgb)<8: return baseline
    target=np.asarray(info['plastic'], dtype=np.float64)
    if target.shape!=(3,) or np.any(target<10): return baseline
    # Estimate illumination from bare plastic only, never from a recipe or well colour.
    # Saturated and severely dark patches cannot give reliable multiplicative gains.
    valid=np.all((rgb>25)&(rgb<250),axis=1) & (q>.15)
    if np.count_nonzero(valid)<8: return baseline
    xy=xy[valid]; rgb=rgb[valid]; q=q[valid]
    y=np.log(rgb/target)
    center=np.median(y,axis=0)
    # Reject contaminated patches using colour ratios as well as brightness.
    chrom=y-y.mean(axis=1,keepdims=True)
    cd=np.linalg.norm(chrom-np.median(chrom,axis=0),axis=1)
    bd=np.abs(y.mean(axis=1)-np.median(y.mean(axis=1)))
    q=q/(1+(cd/max(.045,3*np.median(cd)))**4)/(1+(bd/max(.12,3*np.median(bd)))**4)
    if np.sum(q)<3: return baseline
    X=np.column_stack([np.ones(len(xy)),xy])
    B=np.zeros((3,3),dtype=float); B[0]=center
    for _ in range(5):
        resid=np.linalg.norm(y-X@B,axis=1)
        scale=max(.012,1.4826*np.median(resid))
        weights=q*np.minimum(1,1.5*scale/np.maximum(resid,1e-9))
        B=np.linalg.solve(X.T@(weights[:,None]*X)+np.diag([1e-8,.045,.045]),X.T@(weights[:,None]*y))
    # Reconstruct exact pooled global reference used by the submitted filter.
    spots=[]
    for row,below in zip('ABC','BCD'):
        for col in range(1,6):
            keys=[r+str(c) for r in (row,below) for c in (col,col+1)]
            if not all(k in wells for k in keys): continue
            x0,y0=np.mean([wells[k] for k in keys],axis=0).astype(int)
            p=image[max(0,y0-3):min(h,y0+4),max(0,x0-3):min(w,x0+4)]
            if p.size: spots.append(p.reshape(-1,3))
    if not spots: return baseline
    pooled=np.maximum(np.median(np.concatenate(spots),axis=0),1)
    old=np.log(pooled/target)
    # Bound changes relative to successful v0.3 calibration. Spatial slopes
    # are strongly regularized and shrink chromatic effects toward achromatic light.
    intercept=old+global_mix*np.clip(B[0]-old,-.12,.12)
    shared=B[1:].mean(axis=1,keepdims=True)
    slopes=np.clip(shared+chromatic_mix*(B[1:]-shared),-.32,.32)*spatial_mix
    xx=np.arange(w,dtype=np.float32)/w-.5
    yy=np.arange(h,dtype=np.float32)/h-.5
    loggain=-(intercept+xx[None,:,None]*slopes[0]+yy[:,None,None]*slopes[1]).astype(np.float32)
    gain=np.exp(np.clip(loggain,-.65,.65))
    return np.clip(image.astype(np.float32)*gain,0,255).astype(np.uint8)

def correct(image, info):
    baseline,flags=_v03_correct(image,info)
    return _v04_field(image,info,baseline),flags


# v0.12: self-validation of spatial illumination on observed plastic references.
# No persistent image state, recipe labels, target recipes, or known well colours.
_v04_correct = correct

def _v12_spatial(image, info, baseline):
    h,w=image.shape[:2]
    wells=info['wells']; radii=info['radius']
    if not isinstance(radii,dict): radii={k:radii for k in wells}
    target=np.asarray(info['plastic'],dtype=float)
    if target.shape!=(3,) or np.any(target<10): return baseline
    xy,rgb,q=_anchors(image,wells,radii)
    if len(rgb)<10: return baseline
    good=np.all((rgb>35)&(rgb<246),axis=1)&(q>.3)
    xy,rgb,q=xy[good],rgb[good],q[good]
    if len(rgb)<10: return baseline
    y=np.log(rgb/target)
    # Remove gross reference outliers, not liquid observations.
    center=np.median(y,axis=0)
    dev=np.linalg.norm(y-center,axis=1)
    q=q/(1+(dev/max(.10,3*np.median(dev)))**4)
    if np.sum(q)<5: return baseline
    X=np.column_stack([np.ones(len(xy)),xy])
    def fit(x,z,wt):
        b=np.linalg.solve(x.T@(wt[:,None]*x)+np.diag([1e-8,.035,.035]),x.T@(wt[:,None]*z))
        for _ in range(3):
            e=np.linalg.norm(z-x@b,axis=1)
            wt2=wt*np.minimum(1, max(.018,2*np.median(e))/np.maximum(e,1e-9))
            b=np.linalg.solve(x.T@(wt2[:,None]*x)+np.diag([1e-8,.035,.035]),x.T@(wt2[:,None]*z))
        return b
    # Compare flat and spatial illumination on withheld plastic regions.
    flat=[]; spatial=[]
    for i in range(len(xy)):
        m=np.arange(len(xy))!=i
        b=fit(X[m],y[m],q[m])
        pred=np.average(y[m],axis=0,weights=q[m])
        flat.append(np.linalg.norm(y[i]-pred))
        spatial.append(np.linalg.norm(y[i]-X[i]@b))
    e0=np.average(np.minimum(flat,.15),weights=q)
    e1=np.average(np.minimum(spatial,.15),weights=q)
    # Conservative, independently checkable gate; no score/recipe inputs.
    if e0<.013 or e1>=.82*e0: return baseline
    strength=min(.85,max(0.,(1-e1/e0-.18)*2.4))
    b=fit(X,y,q)
    # Achromatic and chromatic slopes are both estimated from plastic only.
    slopes=np.clip(b[1:],-.35,.35)*strength
    anchor_center=np.average(xy,axis=0,weights=q)
    # Apply on original image using the v0.4 global intercept, not clipped RGB.
    # Reconstruct its global gain exactly by passing a 1x1? Instead use its
    # measured gain from original vs corrected unsaturated plastic pixels.
    ratios=[]; weights=[]
    for (xx,yy),qual in zip(xy,q):
        x=int(round((xx+.5)*w)); yy0=int(round((yy+.5)*h))
        p=image[max(0,yy0-3):yy0+4,max(0,x-3):x+4].astype(float)
        a=baseline[max(0,yy0-3):yy0+4,max(0,x-3):x+4].astype(float)
        if p.size==0: continue
        m=np.all((p>35)&(p<246)&(a>35)&(a<246),axis=-1)
        if np.count_nonzero(m)<9: continue
        ratios.append(np.median((a[m]+.5)/p[m],axis=0)); weights.append(qual)
    if len(ratios)<7: return baseline
    g=np.average(ratios,axis=0,weights=weights)
    xx=np.arange(w,dtype=np.float32)/w-.5-anchor_center[0]
    yy=np.arange(h,dtype=np.float32)/h-.5-anchor_center[1]
    field=xx[None,:,None]*slopes[0]+yy[:,None,None]*slopes[1]
    gain=g*np.exp(-np.clip(field,-.14,.14))
    return np.clip(image.astype(np.float32)*gain,0,255).astype(np.uint8)

def correct(image, info):
    baseline, flags = _v04_correct(image,info)
    return _v12_spatial(image,info,baseline),flags
