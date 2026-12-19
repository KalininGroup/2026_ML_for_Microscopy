"""Estimate scan translations from recurring sites. A single site is provisional."""
import numpy as np
import cv2, detect
cv2.setNumThreads(1)
def observe(trace):
    pos,ok,extra=detect.analyze(trace)
    z=extra['z']
    count=ok.sum(0)
    # At least three settings, recurrent in at least 15% of the scans.
    recurrent=(count>=max(6,len(trace)*.15))
    # Alternate L1 minimizations of positions = template + per-scan shift.
    drift=np.full((len(trace),2),np.nan)
    static=np.full((len(count),2),np.nan)
    for k in np.flatnonzero(recurrent):
        static[k]=np.median(pos[ok[:,k],k],axis=0)
    for _ in range(5):
        for t in range(len(trace)):
            idx=ok[t]&recurrent
            if idx.any():
                drift[t]=np.median(pos[t,idx]-static[idx],axis=0)
        for k in np.flatnonzero(recurrent):
            static[k]=np.median(pos[ok[:,k],k]-drift[ok[:,k]],axis=0)
    both=ok[::2]&ok[1::2]
    why=np.where(both,'observed',np.where(ok[::2]|ok[1::2],'one_repeat','absent')).astype('<U32')
    return pos,z,drift,why,static
def screen(pos,z,drift,why,static):
    # No forced pair, even within a path, when sign or geometry conflicts.
    for t,k in np.ndindex(why.shape):
        u=2*t
        q=pos[u:u+2,k]
        if not np.isfinite(q).all():continue
        reason=None
        if z[u,k]*z[u+1,k]<=0:reason='opposite signs'
        elif np.linalg.norm(q[0]-q[1])>6:reason='inconsistent repeat'
        elif np.isfinite(static[k]).all() and np.max(np.linalg.norm(q-drift[u:u+2]-static[k],axis=1))>4:reason='incoherent shift'
        if reason:
            why[t,k]=reason
            q[:]=np.nan
            z[u:u+2,k]=0
    return pos,z,drift,why
