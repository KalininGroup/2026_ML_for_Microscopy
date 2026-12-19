"""Same analysis as slides 5-6 for Si in four environments, one model per call:
 lattice Si-C3 | Si pair (bonded Si-Si, both 3-fold) | 3-fold Si one row from a hole | 2-fold Si on the hole edge.
For each: relax; projected Si-C / far C-C (as the data); Morse law of one Si-C bond (relaxed bond-stretch scan, as law.py);
for the pair also the Si-Si law."""
import sys, json, time, numpy as np
from ase.build import graphene
from ase.optimize import FIRE
from ase.constraints import FixAtoms
from ase.neighborlist import neighbor_list
from scipy.optimize import curve_fit
name='EA_STEM'
sys.path.insert(0,'refit'); from refit import calc_for
calc=calc_for(1.0,0.75,-0.42)
def e_a(a):
    g=graphene(a=a,vacuum=8.0); g.pbc=True; g.calc=calc; return g.get_potential_energy()
A=np.linspace(2.40,2.54,8); p=np.polyfit(A,[e_a(x) for x in A],2); a=-p[1]/2/p[0]; acc=a/np.sqrt(3)
def morse(r,D,al,r0,E0): return D*(1-np.exp(-al*(r-r0)))**2+E0
def relax(at,f=0.02,n=2000): at.calc=calc; FIRE(at,logfile=None).run(fmax=f,steps=n); return at
def scan(at0,i,j,rs):
    E=[]
    for r in rs:
        at=at0.copy(); at.set_constraint(); at.set_distance(i,j,r,fix=0,mic=True); at.set_constraint(FixAtoms(indices=[i,j]))
        at.calc=calc; FIRE(at,logfile=None).run(fmax=0.05,steps=250); E.append(at.get_potential_energy())
    E=np.array(E); return E-E.min()
def law(at,i,j):
    r0=at.get_distance(i,j,mic=True); rs=r0+np.linspace(-0.25,0.6,10); E=scan(at,i,j,rs)
    try:
        q,_=curve_fit(morse,rs,E,p0=[5,1.5,rs[np.argmin(E)],0],maxfev=50000)
        return dict(r0_A=round(float(q[2]),3),k_eV_A2=round(float(2*q[0]*q[1]**2),1),rs=rs.tolist(),E=E.tolist())
    except Exception as ex: return dict(error=repr(ex),rs=rs.tolist(),E=E.tolist())
def sheet(n=6):
    g=graphene(a=a,size=(n,n,1),vacuum=8.0); g.pbc=True; return g
def hole(n=6):
    g=sheet(n); cen=g.cell[0]/2+g.cell[1]/2
    del g[[k for k in range(len(g)) if np.linalg.norm((g.positions[k]-cen)[:2])<1.76*a]]
    while True:
        i,j=neighbor_list('ij',g,1.2*acc); d=np.bincount(i,minlength=len(g)); bad=np.nonzero(d<2)[0]
        if len(bad)==0: break
        del g[list(bad)]
    return g,cen
def setsi(g,idx):
    s=list(g.get_chemical_symbols())
    for k in idx: s[k]='Si'
    g.set_chemical_symbols(s)
    for k in idx: g.positions[k,2]+=0.3
def ratio(at,si,edge_cut=None):
    sy=np.array(at.get_chemical_symbols()); i,j,d,D=neighbor_list('ijdD',at,2.15)
    m=(i==si)&(sy[j]=='C'); sic=np.linalg.norm(D[m][:,:2],axis=1).mean(); nC=int(m.sum())
    ic,jc,dc,Dc=neighbor_list('ijdD',at,1.75); mid=at.positions[ic]+Dc/2
    deg=np.bincount(ic,minlength=len(at))
    dsi=np.linalg.norm((mid-at.positions[si])[:,:2],axis=1)
    keep=(sy[ic]=='C')&(sy[jc]=='C')&(dsi>4.0)&(deg[ic]==3)&(deg[jc]==3)
    ref=np.median(np.linalg.norm(Dc[keep][:,:2],axis=1)); return round(float(sic/ref),4),nC,float(ref)
res=dict(model=name,a=round(a,4)); t0=time.time()
envs={}
# 1 lattice
g=sheet(); c=g.cell[0]/2+g.cell[1]/2; si=int(np.argmin(np.linalg.norm((g.positions-c)[:,:2],axis=1))); setsi(g,[si]); relax(g); envs['lattice Si-C3']=(g,si,None)
# 2 bonded pair
g=sheet(); si=int(np.argmin(np.linalg.norm((g.positions-c)[:,:2],axis=1))); i,j=neighbor_list('ij',g,1.2*acc); s2=int(j[i==si][0]); setsi(g,[si,s2]); relax(g); envs['Si pair (Si-Si bonded), 3-fold']=(g,si,s2)
# 3/4 hole
for env,rule in [('3-fold Si one row from a hole','inner'),('hole edge, 2-fold','edge')]:
    g,cen=hole(); i,j=neighbor_list('ij',g,1.2*acc); d=np.bincount(i,minlength=len(g)); P=g.positions; edge=np.nonzero(d==2)[0]
    nbs=lambda k:[int(jj) for ii,jj in zip(i,j) if ii==k]
    cand=[k for k in edge if any(n in edge for n in nbs(k))] if rule=='edge' else [k for k in range(len(g)) if d[k]==3 and any(n in edge for n in nbs(k))]
    si=min(cand,key=lambda k:(P[k]-cen)[1]**2-(P[k]-cen)[0]); setsi(g,[si]); relax(g); envs[env]=(g,si,None)
for env,(g,si,s2) in envs.items():
    try:
        r,nC,ref=ratio(g,si); sy=np.array(g.get_chemical_symbols()); i,j,d=neighbor_list('ijd',g,2.15)
        c1=int([jj for ii,jj in zip(i,j) if ii==si and sy[jj]=='C'][0])
        out=dict(SiC_over_CC=r,n_C_bonded=nC,Si_height_A=round(float(g.positions[si,2]-np.median(g.positions[:,2])),3),law_SiC=law(g,si,c1))
        if s2 is not None:
            out['SiSi_over_CC']=round(float(np.linalg.norm(g.get_distance(si,s2,mic=True,vector=True)[:2])/ref),4); out['law_SiSi']=law(g,si,s2)
        res[env]=out; print(name,env,{k:(v if not isinstance(v,dict) else {kk:vv for kk,vv in v.items() if kk in('r0_A','k_eV_A2','error')}) for k,v in out.items()},round(time.time()-t0),'s',flush=True)
    except Exception as ex:
        res[env]=dict(error=repr(ex)); print(name,env,'ERROR',repr(ex),flush=True)
json.dump(res,open(f'env/env_{name}.json','w'),indent=1)
