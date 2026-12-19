"""Refit the Si–C part of the Erhart-Albe potential to STEM: length scale s (lambda1, lambda2 / s; R, D * s) from the
STEM lattice bond ratio, energy scale e (A, B * e) from the ML stiffness k. Then predict held-out STEM sites."""
import sys, json, time, numpy as np
from ase.build import graphene
from ase.optimize import FIRE
from ase.neighborlist import neighbor_list
from ase.calculators.tersoff import Tersoff
from scipy.optimize import curve_fit
_o=Tersoff._calc_bij_d; Tersoff._calc_bij_d=lambda self,z,b,n: 0.0 if z==0 else _o(self,z,b,n)
SRC='potentials/SiC.erhart-albe.tersoff'
def write_pot(s,e,fn,h=None):
    toks=[l.split('#')[0].split() for l in open(SRC)]; toks=sum(toks,[]); out=[]
    for k in range(0,len(toks),17):
        t=toks[k:k+17]; el=t[:3]; v=list(map(float,t[3:]))
        # v: m gamma lambda3 c d h n beta lambda2 B R D lambda1 A
        pair_ij={el[0],el[1]}=={'Si','C'}; pair_ik={el[0],el[2]}=={'Si','C'}
        if pair_ij: v[8]/=s; v[12]/=s; v[9]*=e; v[13]*=e
        if pair_ik: v[10]*=s; v[11]*=s
        if h is not None and el==['Si','C','C']: v[5]=h
        out.append(' '.join(el)+' '+' '.join(f'{x:.10g}' for x in v))
    open(fn,'w').write('\n'.join(out)+'\n')
def calc_for(s,e,h=None):
    fn=f'/tmp/ea_{s:.5f}_{e:.4f}_{h}.tersoff'; write_pot(s,e,fn,h); return Tersoff.from_lammps(fn)
def morse(r,D,al,r0,E0): return D*(1-np.exp(-al*(r-r0)))**2+E0
def lat_a(calc):
    def e_a(a):
        g=graphene(a=a,vacuum=8.0); g.pbc=True; g.calc=calc; return g.get_potential_energy()
    A=np.linspace(2.40,2.54,8); p=np.polyfit(A,[e_a(x) for x in A],2); return -p[1]/2/p[0]
def relax(at,calc,f=0.02,n=2000): at.calc=calc; FIRE(at,logfile=None).run(fmax=f,steps=n); return at
def sheet(a,n=6):
    g=graphene(a=a,size=(n,n,1),vacuum=8.0); g.pbc=True; return g
def setsi(g,idx):
    s=list(g.get_chemical_symbols())
    for k in idx: s[k]='Si'
    g.set_chemical_symbols(s)
    for k in idx: g.positions[k,2]+=0.3
def ratio(at,si):
    sy=np.array(at.get_chemical_symbols()); i,j,d,D=neighbor_list('ijdD',at,2.15)
    m=(i==si)&(sy[j]=='C'); sic=np.linalg.norm(D[m][:,:2],axis=1).mean()
    ic,jc,dc,Dc=neighbor_list('ijdD',at,1.75); mid=at.positions[ic]+Dc/2; deg=np.bincount(ic,minlength=len(at))
    dsi=np.linalg.norm((mid-at.positions[si])[:,:2],axis=1)
    keep=(sy[ic]=='C')&(sy[jc]=='C')&(dsi>4.0)&(deg[ic]==3)&(deg[jc]==3)
    ref=np.median(np.linalg.norm(Dc[keep][:,:2],axis=1)); return float(sic/ref),float(ref)
def lattice(calc,a):
    g=sheet(a); c=g.cell[0]/2+g.cell[1]/2; si=int(np.argmin(np.linalg.norm((g.positions-c)[:,:2],axis=1))); setsi(g,[si]); relax(g,calc); return g,si
def kSiC(g,si,calc):
    from ase.constraints import FixAtoms
    sy=np.array(g.get_chemical_symbols()); i,j=neighbor_list('ij',g,2.15); c1=int([jj for ii,jj in zip(i,j) if ii==si and sy[jj]=='C'][0])
    r0=g.get_distance(si,c1,mic=True); rs=r0+np.linspace(-0.25,0.6,10); E=[]
    for r in rs:
        at=g.copy(); at.set_constraint(); at.set_distance(si,c1,r,fix=0,mic=True); at.set_constraint(FixAtoms(indices=[si,c1]))
        at.calc=calc; FIRE(at,logfile=None).run(fmax=0.05,steps=250); E.append(at.get_potential_energy())
    E=np.array(E)-min(E); q,_=curve_fit(morse,rs,E,p0=[5,1.5,rs[np.argmin(E)],0],maxfev=50000); return float(2*q[0]*q[1]**2),float(q[2])
if __name__=='__main__':
    s,e=float(sys.argv[1]),float(sys.argv[2]); h=float(sys.argv[3]) if len(sys.argv)>3 and sys.argv[3]!='-' else None
    calc=calc_for(s,e,h); a=lat_a(calc); g,si=lattice(calc,a); r,_=ratio(g,si)
    out=dict(s=s,e=e,h=h,a=a,ratio=r,height=float(g.positions[si,2]-sorted(g.positions[:,2])[len(g)//2]))
    if len(sys.argv)>4: out['k'],out['r0']=kSiC(g,si,calc)
    print(json.dumps(out),flush=True)
