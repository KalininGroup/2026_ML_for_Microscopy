import sys, numpy as np, json
from dmace import *
from ase.io import read
from ase.constraints import FixAtoms
from scipy.optimize import curve_fit
K=float(sys.argv[1]); c0=float(sys.argv[2]); g=read('start_lattice.xyz'); si=int(open('start_lattice.xyz.si').read()); calc=calc_for(K,c0)
g.calc=calc; FIRE(g,logfile=None).run(fmax=0.02,steps=500)
sy=np.array(g.get_chemical_symbols()); i,j=neighbor_list('ij',g,2.15); c1=int([jj for ii,jj in zip(i,j) if ii==si and sy[jj]=='C'][0])
r0=g.get_distance(si,c1,mic=True); rs=r0+np.linspace(-0.25,0.6,10); E=[]
for r in rs:
    at=g.copy(); at.set_constraint(); at.set_distance(si,c1,r,fix=0,mic=True); at.set_constraint(FixAtoms(indices=[si,c1])); at.calc=calc
    FIRE(at,logfile=None).run(fmax=0.05,steps=250); E.append(at.get_potential_energy())
E=np.array(E)-min(E); m=lambda r,D,al,r0,E0: D*(1-np.exp(-al*(r-r0)))**2+E0
q,_=curve_fit(m,rs,E,p0=[5,1.5,rs[np.argmin(E)],0],maxfev=50000); print(json.dumps(dict(K=K,r0=float(q[2]),k=float(2*q[0]*q[1]**2))))
