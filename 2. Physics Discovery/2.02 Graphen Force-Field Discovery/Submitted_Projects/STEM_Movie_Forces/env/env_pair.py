"""Si pair: both Si buckled to the same side vs opposite sides; which is lower, and its projected ratios."""
import sys, json, numpy as np
src=open('env/env_models.py').read().split("res=dict(model=name")[0]; exec(src)
out={}
for lab,sg in [('same side',+1),('opposite sides',-1)]:
    g=sheet(); c=g.cell[0]/2+g.cell[1]/2; si=int(np.argmin(np.linalg.norm((g.positions-c)[:,:2],axis=1))); i,j=neighbor_list('ij',g,1.2*acc); s2=int(j[i==si][0])
    setsi(g,[si,s2]); g.positions[s2,2]+=(sg-1)*0.3   # opposite: s2 goes to -0.3
    relax(g); r,nC,ref=ratio(g,si)
    out[lab]=dict(E=float(g.get_potential_energy()),SiC_over_CC=r,SiSi_over_CC=round(float(np.linalg.norm(g.get_distance(si,s2,mic=True,vector=True)[:2])/ref),4),
                  heights=[round(float(g.positions[k,2]-np.median(g.positions[:,2])),2) for k in (si,s2)])
out['lower']=min(['same side','opposite sides'],key=lambda k:out[k]['E']); out['dE_opposite_minus_same']=round(out['opposite sides']['E']-out['same side']['E'],3)
json.dump(out,open(f'env/pair_{name}.json','w'),indent=1); print(name,json.dumps(out))
