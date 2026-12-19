"""Features available without fitted columns. A readout can supply any proposed centre."""
import numpy as np
from scipy.ndimage import map_coordinates

def norm(x):
    return np.linalg.norm(x,axis=-1)

def displacement(points):
    return points[:,0]-points[:,1:].mean(1)

def local(image, xy, scale):
    # Same physical patch on both pixel grids. Sampled relative to the detected subpixel location.
    d=np.arange(-6,7)
    grid=np.stack(np.meshgrid(d,d),axis=-1).reshape(-1,2)
    grid=grid[norm(grid)<=6]
    grid=grid*(15.625/scale)
    ring=norm(grid)*scale>=75
    x=xy[:,None,:]+grid
    I=map_coordinates(image,[x[...,1],x[...,0]],order=1,mode='nearest',prefilter=False)
    base=np.median(I[:,ring],axis=1,keepdims=True)
    signal=np.maximum(0,I-base)
    total=signal.sum(1)
    weights=signal/np.maximum(total[:,None],1.e-10)
    shift=weights@grid*scale
    spread=np.sqrt(np.maximum(0,weights@(norm(grid)*scale)**2-norm(shift)**2))
    contrast=(I.max(1)-base[:,0])/np.maximum(1.e-8,I[:,ring].std(1))
    return shift,spread,contrast

def describe(image,A,B,p,scale):
    # Rows for ALL fully linked proposals. No fitted positions, group IDs or image names.
    ix=np.flatnonzero(p['complete'])
    i=p['raw'][ix]
    j=p['filtered'][ix]
    assert (j>=0).all() and (i[:,0]==ix).all()
    x=A[i,:2]
    y=B[j,:2]
    V=displacement(y)*scale
    move=(x-y)*scale
    shift,width,snr=local(image,B[:,:2],scale)
    delta=shift[j]
    change=displacement(delta)
    d=dict(scale=np.full(len(ix),scale),confidence=p['confidence'][ix],centre_conf=p['central'][ix],
           raw_conf=p['raw_conf'][ix],motion=norm(move).max(1),centre_move=norm(move[:,0]),
           drift=norm(displacement(move)),symmetry=-p['symmetry'][ix]*scale,
           gap=p['gap_both'][ix]*scale,amplitude=norm(V),
           spread=norm((y[:,1:]-y[:,:1])*scale).std(1),
           radius=norm((y[:,1:]-y[:,:1])*scale).mean(1))
    # Neighbours use all linked detections. No centre labels or fitted site identities.
    from scipy.spatial import cKDTree
    d["local"]=np.zeros(len(ix))
    if len(ix)>1:
        near=cKDTree(y[:,0]).query(y[:,0],k=min(9,len(ix)))[1][:,1:]
        d["local"]=norm(V-np.median(V[near],axis=1))
    # Moving all five sites by the same vector has zero effect. An alternative ignores covariance.
    pixels=dict(contrast=snr[j].min(1),centre_snr=snr[j[:,0]],centre_width=width[j[:,0]],
                corner_width=width[j[:,1:]].mean(1),max_width=width[j].max(1),
                centre_offset=norm(delta[:,0]),corner_offset=norm(delta[:,1:]).mean(1),
                rss=np.sqrt(norm(delta[:,0])**2+(norm(delta[:,1:])**2).sum(1)/16.))
    joint=dict(centroid_change=norm(change),alignment=np.sum(change*V,axis=1)/np.maximum(1,norm(V)))
    assert np.isfinite(np.array(list({**d,**pixels,**joint}.values()))).all()
    return ix,d,pixels,joint
