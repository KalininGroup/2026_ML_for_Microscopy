"""Energy to remove a hole-edge C bonded to Si vs a hole-edge C far from Si, same ribbon, same model.
zigzag: Si one row in from the edge (3-fold), edge C bonded to it.  armchair: Si on the edge, its edge-dimer partner C.
dE = E_remove(near Si) - E_remove(far from Si); the free-C-atom energy cancels. Unrelaxed (sudden) and relaxed."""
import sys, json, time, numpy as np
from ase.build import graphene_nanoribbon, graphene
from ase.optimize import FIRE
from ase.neighborlist import neighbor_list
name=sys.argv[1]; SAT=len(sys.argv)>2
exec(open('edge/calcs.py').read()); calc=calc_of(name)
def e_a(a):
    g=graphene(a=a,vacuum=8.0); g.pbc=True; g.calc=calc; return g.get_potential_energy()
A=np.linspace(2.40,2.54,8); p=np.polyfit(A,[e_a(a) for a in A],2); a=-p[1]/2/p[0]; acc=a/np.sqrt(3)
def ccnb(at):
    s=np.array(at.get_chemical_symbols()); i,j=neighbor_list('ij',at,1.2*acc*1.3)
    return s,i,j
def relax(at): at.calc=calc; FIRE(at,logfile=None).run(fmax=0.03,steps=1500); return at.get_potential_energy()
def remove(at,k):
    s=np.array(at.get_chemical_symbols()); i,j=neighbor_list('ij',at,1.25)
    drop=[k]+[int(jj) for ii,jj in zip(i,j) if ii==k and s[jj]=='H']   # take its H with it
    b=at.copy(); del b[drop]; b.calc=calc; return b
res=dict(a=a)
for kind,n,m in [('zigzag',6,4),('armchair',6,3)]:
  t0=time.time()
  try:
      rb=graphene_nanoribbon(n,m,type=kind,saturated=SAT,C_C=acc,vacuum=8.0); rb.pbc=True
      P=rb.positions; s=np.array(rb.get_chemical_symbols()); C=np.nonzero(s=='C')[0]
      x=P[:,0]; xmin,xmax=x[C].min(),x[C].max(); zc=P[C,2].mean()
      i,j,d=neighbor_list('ijd',rb,1.2*acc); cc=[(ii,jj) for ii,jj in zip(i,j) if s[ii]=='C' and s[jj]=='C']
      deg=np.bincount([ii for ii,_ in cc],minlength=len(rb))
      edgeL=[k for k in C if deg[k]==2 and x[k]<xmin+0.3*acc]; edgeR=[k for k in C if deg[k]==2 and x[k]>xmax-0.3*acc]
      if kind=='zigzag':
          e=min(edgeL,key=lambda k:abs(P[k,2]-zc)); nb=[jj for ii,jj in cc if ii==e]; si=max(nb,key=lambda k:-abs(P[k,2]-P[e,2]))  # inner neighbour
          si=nb[0]; near=e
      else:
          e=min(edgeL,key=lambda k:abs(P[k,2]-zc)); si=e; near=[jj for ii,jj in cc if ii==e and jj in edgeL][0]
      far=max(edgeR,key=lambda k:np.linalg.norm(P[k]-P[si]))
      s=s.astype('<U2'); s[si]='Si'; rb.set_chemical_symbols(list(s)); rb.positions[si,1]+=0.05
      E0=relax(rb); base=rb.copy()
      r={}
      for lab,k in [('near_Si',near),('far',far)]:
          b=remove(base,k); Eu=b.get_potential_energy(); Er=relax(b)
          r[lab]=dict(unrelaxed=Eu-E0,relaxed=Er-E0,dist_to_Si=float(np.linalg.norm(base.positions[k]-base.positions[si])))
      r['dE_unrelaxed']=round(r['near_Si']['unrelaxed']-r['far']['unrelaxed'],3); r['dE_relaxed']=round(r['near_Si']['relaxed']-r['far']['relaxed'],3)
      r['time_s']=round(time.time()-t0); res[kind]=r; print(name,'H' if SAT else 'bare',kind,r,flush=True)
  except Exception as ex: res[kind]=dict(error=repr(ex)); print(name,kind,'ERROR',repr(ex),flush=True)
json.dump(res,open(f'edge/e6_{name}{"_H" if SAT else ""}.json','w'),indent=1,default=float)
