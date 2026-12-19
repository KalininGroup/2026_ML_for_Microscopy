"""6x6 graphene (PBE a) with the same ~0.9 nm hole rule as e9_hole.py, Si on the edge; MACE-relaxed (float64).
Pull-off scan (rigid, +z) of the edge C bonded to Si and of the edge C farthest from Si, MACE energies."""
import numpy as np, json
from ase.build import graphene
from ase.neighborlist import neighbor_list
from ase.optimize import FIRE
from mace.calculators import mace_mp
A=2.467; acc=A/np.sqrt(3)
g=graphene(formula='C2',a=A,size=(6,6,1),vacuum=12.0); g.pbc=True; cen=g.cell[0]/2+g.cell[1]/2
del g[[k for k in range(len(g)) if np.linalg.norm((g.positions[k]-cen)[:2])<1.76*A]]
while True:
    i,j=neighbor_list('ij',g,1.2*acc); d=np.bincount(i,minlength=len(g)); bad=np.nonzero(d<2)[0]
    if len(bad)==0: break
    del g[list(bad)]
i,j=neighbor_list('ij',g,1.2*acc); d=np.bincount(i,minlength=len(g)); P=g.positions; edge=np.nonzero(d==2)[0]
nbs=lambda k:[int(jj) for ii,jj in zip(i,j) if ii==k]
cand=[k for k in edge if any(n in edge for n in nbs(k))]; si=min(cand,key=lambda k:(P[k]-cen)[1]**2-(P[k]-cen)[0])
near=[n for n in nbs(si) if n in edge][0]; far=max(edge,key=lambda k:np.linalg.norm(P[k]-P[si]))
s=g.get_chemical_symbols(); s[si]='Si'; g.set_chemical_symbols(s); g.positions[si,2]+=0.05
M=mace_mp(model='medium',default_dtype='float64',device='cpu'); g.calc=M; FIRE(g,logfile=None).run(fmax=0.01,steps=3000)
DZ=[0,1,2,3,4,5,6,8]; E={}
for lab,k in [('near_Si',near),('far',far)]:
    E[lab]=[]
    for dz in DZ:
        f=g.copy(); f.positions[k,2]+=dz; f.calc=M; E[lab].append(float(f.get_potential_energy()))
out=dict(n_atoms=len(g),SI=int(si),NEAR=int(near),FAR=int(far),dist_far_Si=float(g.get_distance(si,far,mic=True)),DZ=DZ,
         MACE={k:[round(x-v[0],3) for x in v] for k,v in E.items()},E0_MACE=E['near_Si'][0])
g.calc=None; g.write('hole/hole6_mace.xyz'); json.dump(out,open('hole/hole6_mace.json','w'),indent=1); print(json.dumps(out))
