"""Automatic spatial recurrence, with distinct centers for native photometry."""
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment
import bounded
from assignment import assign
cv2.setNumThreads(1)


def reference(pos, z):
    # Two most persistent tracks, one joint reference using geometric centrality.
    count = ((z[::2]!=0)&(z[1::2]!=0)).sum(0)
    ids = np.argsort(-count, kind='stable')[:2]
    if len(ids)<2 or min(count[ids])<3:
        return None
    ids=ids[np.argsort(-np.nanmedian(pos[:,ids,0],axis=0))]
    q=pos[:,ids]
    valid=np.flatnonzero(((q>=35)&(q<=220)).all((1,2)))
    if not len(valid):
        return None
    loss=np.sum((q[valid]-np.nanmedian(q,axis=0))**2,axis=(1,2))
    t=valid[loss.argmin()]
    return ids,np.rint(q[t]).astype(int),t


def fit(trace, scans, mode):
    if mode in ('control','calibrated'):
        anchors=np.array([[167,165],[70,85]])
        ref=list(scans).index(42)
        a,b=assign(trace,anchors,ref)
        assert np.allclose(a,b)
        if mode=='control':
            return dict(pos=a, aperture=a, shift=(a-anchors).mean(1),
                        reason=np.full((len(trace)//2,2),'unmasked control'),
                        z=np.ones(a.shape[:2]), ref=scans[ref],anchors=anchors)
    pos,z,shift,reason=bounded.predict(trace)
    aperture=np.full_like(pos,np.nan)
    chosen=None
    if mode=='calibrated':
        costs=np.full((2,pos.shape[1]+2),15.)
        for k in range(pos.shape[1]):
            if (z[:,k]!=0).sum()>=6:
                costs[:,k]=np.nanmedian(np.linalg.norm(pos[:,k,None]-anchors,axis=2),axis=0)
        pairs=[(i,k) for i,k in zip(*linear_sum_assignment(costs)) if costs[i,k]<15]
        chosen=(pairs,a,anchors,ref)
    elif mode in ('medoid','central','consensus'):
        from apertures import reference_shape
        seed=reference(pos,z)
        if seed is not None:
            ids,_,_=seed
            anchors,ref=reference_shape(trace,pos,z,ids,mode)
            a,b=assign(trace,anchors,ref)
            if np.allclose(a,b):
                # Defer to the common translation for the less reliable site.
                snr=[np.median(abs(z[z[:,k]!=0,k])) for k in ids]
                w=int(np.argmin(snr))
                a[:,w]=pos[:,ids[w]]
                chosen=(list(enumerate(ids)),a,anchors,ref)
    elif mode in ('auto','blend'):
        seed=reference(pos,z)
        if seed is not None:
            ids,anchors,ref=seed
            a,b=assign(trace,anchors,ref)
            if np.allclose(a,b):
                chosen=(list(enumerate(ids)),a,anchors,ref)
    elif mode in ('peak','pair','stable','register','rigid'):
        from apertures import apertures
        ids=np.argsort(-((z[::2]!=0)&(z[1::2]!=0)).sum(0),kind='stable')[:2]
        ids=[k for k in ids if np.count_nonzero(z[:,k])>=6]
        aperture=apertures(trace,pos,z,ids,mode)
    elif mode=='bounded':
        aperture[:]=pos
    else:
        raise ValueError(mode)
    if chosen:
        pairs,a,anchors,ref=chosen
        for i,k in pairs:
            aperture[:,k]=(a[:,i]+pos[:,k])*.5 if mode=='blend' else a[:,i]
    for j,k in np.ndindex(reason.shape):
        u=slice(2*j,2*j+2)
        q=pos[u,k]
        p=aperture[u,k]
        if not np.isfinite(q).all():
            p[:]=np.nan
        elif not np.isfinite(p).all():
            reason[j,k]='no assignment anchor'
        elif not ((p>=20)&(p<=235)).all():
            reason[j,k]='edge'
            p[:]=np.nan
        elif np.max(np.linalg.norm(q-p,axis=1))>5:
            reason[j,k]='assignment disagreement'
            p[:]=np.nan
    return dict(pos=pos,aperture=aperture,shift=shift,z=z,reason=reason,
                ref=scans[chosen[-1]] if chosen else -1,
                anchors=chosen[-2] if chosen else np.empty((0,2)))
