"""Hole environments with H-terminated edges: every 2-fold edge atom (C or the edge Si) gets one H along the outward bisector.
Two starting Si heights (0.3, 1.0 A); keep the lower energy. Same metrics and law as env_models.py."""
import sys, json, time, numpy as np
from ase import Atom
src=open('env/env_models.py').read().split("res=dict(model=name")[0]; exec(src)
def add_H(g):
    i,j=neighbor_list('ij',g,1.2*acc*1.25); d=np.bincount(i,minlength=len(g)); P=g.positions.copy()
    for k in np.nonzero(d==2)[0]:
        nb=j[i==k]; v=sum(g.get_distance(k,n,mic=True,vector=True) for n in nb); u=-v/np.linalg.norm(v)
        L=1.48 if g[k].symbol=='Si' else 1.09; g.append(Atom('H',P[k]+L*u))
    return g
res=dict(model=name,a=round(a,4),edges='H-terminated'); t0=time.time()
for env,rule in [('3-fold Si one row from a hole','inner'),('hole edge, 2-fold','edge')]:
    best=None
    for h0 in (0.3,1.0):
        g,cen=hole(); i,j=neighbor_list('ij',g,1.2*acc); d=np.bincount(i,minlength=len(g)); P=g.positions; edge=np.nonzero(d==2)[0]
        nbs=lambda k:[int(jj) for ii,jj in zip(i,j) if ii==k]
        cand=[k for k in edge if any(n in edge for n in nbs(k))] if rule=='edge' else [k for k in range(len(g)) if d[k]==3 and any(n in edge for n in nbs(k))]
        si=min(cand,key=lambda k:(P[k]-cen)[1]**2-(P[k]-cen)[0]); setsi(g,[si]); g.positions[si,2]+=h0-0.3; add_H(g); relax(g)
        E=g.get_potential_energy()
        if best is None or E<best[0]: best=(E,g,si,h0)
    E,g,si,h0=best
    r,nC,ref=ratio(g,si); sy=np.array(g.get_chemical_symbols()); i,j,d=neighbor_list('ijd',g,2.15)
    c1=int([jj for ii,jj in zip(i,j) if ii==si and sy[jj]=='C'][0])
    out=dict(SiC_over_CC=r,n_C_bonded=nC,start_height=h0,n_H=int((sy=='H').sum()),Si_height_A=round(float(g.positions[si,2]-np.median(g.positions[sy=='C',2])),3),law_SiC=law(g,si,c1))
    res[env]=out; g.write(f'env/hole_H_{name}_{rule}.xyz')
    print(name,env,{k:v for k,v in out.items() if not isinstance(v,dict)},{kk:out['law_SiC'].get(kk) for kk in ('r0_A','k_eV_A2')},round(time.time()-t0),'s',flush=True)
    json.dump(res,open(f'env/envH_{name}.json','w'),indent=1)
