"""A real hole: 8x8 graphene supercell (128 C) with a ~0.9 nm hole (25 atoms removed) cut out (bare, curved edge, mixed zigzag/armchair).
config 'edgeSi': Si replaces a 2-fold edge atom that has an edge neighbour  -> geometry vs data (edge Si) + removal of that edge neighbour
config 'innerSi': Si replaces a 3-fold atom bonded to an edge atom        -> removal of that edge C
Removal gap dE = E_remove(edge C bonded to Si) - E_remove(edge C on the far side of the hole); unrelaxed (sudden) and relaxed."""
import sys, json, time, numpy as np
from ase.build import graphene
from ase.optimize import FIRE
from ase.neighborlist import neighbor_list
name=sys.argv[1]; exec(open('edge/calcs.py').read()); calc=calc_of(name)
def e_a(a):
    g=graphene(a=a,vacuum=8.0); g.pbc=True; g.calc=calc; return g.get_potential_energy()
A=np.linspace(2.40,2.54,8); p=np.polyfit(A,[e_a(a) for a in A],2); a=-p[1]/2/p[0]; acc=a/np.sqrt(3)
def relax(at,steps=1500): at.calc=calc; FIRE(at,logfile=None).run(fmax=0.03,steps=steps); return at.get_potential_energy()
def deg_of(at,cut):
    i,j=neighbor_list('ij',at,cut); return np.bincount(i,minlength=len(at)), i, j
def make_hole():
    g=graphene(a=a,size=(8,8,1),vacuum=8.0); g.pbc=True
    cen=g.cell[0]/2+g.cell[1]/2; cen[2]=g.positions[:,2].mean()
    del g[[k for k in range(len(g)) if np.linalg.norm((g.positions[k]-cen)[:2])<1.76*a]]
    while True:   # strip dangling atoms
        d,_,_=deg_of(g,1.2*acc); bad=np.nonzero(d<2)[0]
        if len(bad)==0: break
        del g[list(bad)]
    return g,cen
res=dict(a=a)
for cfg in ['edgeSi','innerSi']:
  try:
        t0=time.time(); g,cen=make_hole(); d,i,j=deg_of(g,1.2*acc); P=g.positions
        edge=np.nonzero(d==2)[0]; nbs=lambda k:[int(jj) for ii,jj in zip(i,j) if ii==k]
        r_=np.array([np.linalg.norm((P[k]-cen)[:2]) for k in range(len(g))])
        if cfg=='edgeSi':
            cand=[k for k in edge if any(n in edge for n in nbs(k))]; si=min(cand,key=lambda k:(P[k]-cen)[1]**2-(P[k]-cen)[0])   # +x side
            near=[n for n in nbs(si) if n in edge][0]
        else:
            cand=[k for k in range(len(g)) if d[k]==3 and any(n in edge for n in nbs(k))]; si=min(cand,key=lambda k:(P[k]-cen)[1]**2-(P[k]-cen)[0])
            near=[n for n in nbs(si) if n in edge][0]
        far=max(edge,key=lambda k:np.linalg.norm(P[k]-P[si]))
        s=list(g.get_chemical_symbols()); s[si]='Si'; g.set_chemical_symbols(s); g.positions[si,2]+=0.05
        E0=relax(g); base=g.copy(); out={}
        if cfg=='edgeSi':
            ii,jj,dd,DD=neighbor_list('ijdD',base,2.3); sy=np.array(base.get_chemical_symbols())
            m=(ii==si)&(sy[jj]=='C'); o=np.argsort(dd[m])[:2]; V=DD[m][o]; inpl=np.linalg.norm(V[:,:2],axis=1)
            ic,jc,dc,Dc=neighbor_list('ijdD',base,1.7); mid=base.positions[ic]+Dc/2; dh=np.linalg.norm((mid-cen)[:,:2],axis=1)
            keep=(sy[ic]=='C')&(sy[jc]=='C')&(dh>8.0); refp=np.median(np.linalg.norm(Dc[keep][:,:2],axis=1))
            ang=np.degrees(np.arccos(V[0,:2]@V[1,:2]/inpl[0]/inpl[1]))
            out['geometry']=dict(SiC_A=dd[m][o].tolist(),ratio_inplane=round(float(inpl.mean()/refp),4),angle_inplane=round(float(ang),1),
                Si_height_A=round(float(base.positions[si,2]-np.median(base.positions[:,2])),3),n_C_bonded=int((dd[m]<2.1).sum()))
        for lab,k in [('near_Si',near),('far',far)]:
            b=base.copy(); del b[k]; b.calc=calc; Eu=b.get_potential_energy(); Er=relax(b,800)
            out[lab]=dict(unrelaxed=float(Eu-E0),relaxed=float(Er-E0),dist_to_Si_A=float(np.linalg.norm(base.positions[k]-base.positions[si])))
        out['dE_unrelaxed']=round(out['near_Si']['unrelaxed']-out['far']['unrelaxed'],3); out['dE_relaxed']=round(out['near_Si']['relaxed']-out['far']['relaxed'],3)
        out['n_atoms']=len(base); out['time_s']=round(time.time()-t0); res[cfg]=out; base.write(f'edge/hole_{name}_{cfg}.xyz')
        print(name,cfg,json.dumps(out),flush=True)
  except Exception as ex:
    res[cfg]=dict(error=repr(ex)); print(name,cfg,'ERROR',repr(ex),flush=True)
json.dump(res,open(f'edge/e9_{name}.json','w'),indent=1,default=float)
