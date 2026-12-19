import numpy as np
from scipy.spatial import cKDTree
exec(open('imaging_profile.py').read().split("for name,f in")[0])
from ase.io import read
at=read('g22_MACE_3-fold.xyz')
p0=p.copy()
for si_ratio in [6.5,15,30]:
    for tail in [0.0,0.15,0.3]:
        p[:]=p0; p[2]=tail*p0[0]; p[3]=4.0
        im,pos,sym,atr=render(at,si_ratio=si_ratio); true=pos[:,::-1]
        det=detect(im); d,j=cKDTree(det).query(true); ok=d<2; P=true.copy(); P[ok]=det[j[ok]]
        si=np.nonzero(sym=='Si')[0]; s0=si[np.argmin(np.linalg.norm(true[si]-true.mean(0),axis=1))]
        r=prof(P,true,sym,s0,None)
        ci=np.nonzero(sym=='C')[0]; dd,nb=cKDTree(true[ci]).query(true[s0],k=3); nb=ci[nb]
        rat=lambda Q: np.mean(np.linalg.norm(Q[nb]-Q[s0],axis=1))
        print(f'Si/C {si_ratio:4.1f} tail {tail:.2f}: ring1 true {r[0][0]*100:+.1f}% image {r[0][1]*100:+.1f}% | ring2 {r[1][1]*100:+.1f}% | Si-C shift {(rat(P)/rat(true)-1)*100:+.1f}%')
