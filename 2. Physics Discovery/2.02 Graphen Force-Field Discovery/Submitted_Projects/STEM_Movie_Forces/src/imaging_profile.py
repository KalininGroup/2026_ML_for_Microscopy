import numpy as np, json
from scipy.spatial import cKDTree
exec(open('imaging_bias.py').read().split('res={}')[0])
from ase.io import read
bins=[(1,1.5),(1.5,2),(2,2.5),(2.5,3),(3,4)]
def prof(P,true,sym,s0,acc):
    ci=np.nonzero(sym=='C')[0]; t=cKDTree(true[ci]); pr=t.query_pairs(1.3*9.03*1.0,output_type='ndarray'); pr=ci[pr]
    dT=np.linalg.norm(true[pr[:,0]]-true[pr[:,1]],axis=1); mid=(true[pr[:,0]]+true[pr[:,1]])/2; ds=np.linalg.norm(mid-true[s0],axis=1)/np.median(dT)
    dP=np.linalg.norm(P[pr[:,0]]-P[pr[:,1]],axis=1); far=(ds>6)&(ds<11); out=[]
    for b0,b1 in bins:
        m=(ds>=b0)&(ds<b1); out.append((np.mean(dT[m])/np.median(dT[far])-1,np.mean(dP[m])/np.median(dP[far])-1))
    return out
for name,f in [('MACE','g22_MACE_3-fold.xyz'),('CHGNet','g22_CHGNet_3-fold.xyz'),('xTB','g22_xtb_3-fold.xyz')]:
    at=read(f); im,pos,sym,atr=render(at); true=pos[:,::-1]
    det=detect(im); d,j=cKDTree(det).query(true); ok=d<2; P=true.copy(); P[ok]=det[j[ok]]
    si=np.nonzero(sym=='Si')[0]; s0=si[np.argmin(np.linalg.norm(true[si]-true.mean(0),axis=1))]
    r=prof(P,true,sym,s0,None); print(name,' '.join(f'{b[0]}-{b[1]}: true {t*100:+.1f}% image {m*100:+.1f}%' for b,(t,m) in zip(bins,r)))
