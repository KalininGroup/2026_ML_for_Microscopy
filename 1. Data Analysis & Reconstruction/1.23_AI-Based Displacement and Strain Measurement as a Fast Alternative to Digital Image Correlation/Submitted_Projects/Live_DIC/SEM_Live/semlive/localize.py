"""Exploratory two-scale shear. Retain the configured strain measurements separately."""
from mechanics import mechanics,slope
import cv2 as cv
import numpy as np

def adaptive(f):
    v=f['valid']
    u=np.nan_to_num(f['uv'])
    g1,_=slope(u,v,10,1)
    g2,good=slope(u,v,10,2)
    def deviator(g):
        return np.stack([g[...,0,0]-g[...,1,1],g[...,0,1]+g[...,1,0]],axis=-1)
    # Check that neighbouring deviatoric increments share direction.
    x=deviator(g1)
    size=np.linalg.norm(x,axis=2)
    common=np.linalg.norm(cv.blur(x,(3,3)),axis=2)
    coherence=common/np.maximum(cv.blur(size,(3,3)),1e-6)
    err=np.linalg.norm(deviator(g1-g2),axis=2)
    interior=cv.erode(good.astype('u1'),np.ones((3,3),'u1'),borderValue=0)>0
    floor=max(.003,float(np.median(err[interior])) if interior.any() else .003)
    weight=np.clip((coherence-.72)/.22,0,1)*np.clip((common/floor-3)/3,0,1)*interior
    hazards=((f['flags']&7)!=0)|f.get('visual_sites',False)
    ok=good&(cv.dilate(hazards.astype('u1'),np.ones((5,5),'u1'))==0)
    if not f['total_ok'] or f['scan_state']=='suspect':ok[:]=False
    weight[~ok]=0
    gradient=g2+weight[...,None,None]*(g1-g2)
    return mechanics(gradient,ok)['max_shear'],weight
