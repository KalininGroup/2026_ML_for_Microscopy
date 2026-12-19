import json, numpy as np
exec(open('local_runner.py').read())
from ase.calculators.tersoff import Tersoff
from scipy.optimize import curve_fit
exec(open('g22_mlip_v1.ipynb').read() and __import__('nbformat').read('g22_mlip_v1.ipynb',as_version=4).cells[7].source.split('UR = {}')[0])
T=json.load(open('tersoff_results.json'))
for name, f in [('Tersoff 1989', 'SiC.tersoff'), ('Erhart-Albe 2005', 'SiC.erhart-albe.tersoff')]:
    calc = Tersoff.from_lammps(f); a=T[name]['a_lattice_A']
    at, si = make_si3(a, calc); relax(at, fmax=0.02, steps=600)
    i, j, d = neighbor_list('ijd', at, 2.2); c1 = int(j[(i == si)][0]); r0 = at.get_distance(si, c1, mic=True)
    rs = r0 + np.linspace(-0.25, 0.6, 12); E = scan(at, si, c1, rs, calc)
    pos = at.positions; far = int(np.argmax(np.linalg.norm(find_mic(pos - pos[si], at.cell, pbc=True)[0][:, :2], axis=1)))
    i, j, d = neighbor_list('ijd', at, 1.7); c2 = int(j[i == far][0]); r0c = at.get_distance(far, c2, mic=True)
    rsc = r0c + np.linspace(-0.2, 0.5, 12); Ec = scan(at, far, c2, rsc, calc)
    fit={}
    for nm,x,y in [('Si-C',rs,E),('C-C',rsc,Ec)]:
        p,_=curve_fit(morse,x,y,p0=[5,2,x[np.argmin(y)],0],maxfev=20000); fit[nm]=dict(D_eV=p[0],alpha_1_per_A=p[1],r0_A=p[2],k_eV_per_A2=2*p[0]*p[1]**2)
    T[name]['U_SiC']=dict(r=rs.tolist(),E=E.tolist()); T[name]['U_CC']=dict(r=rsc.tolist(),E=Ec.tolist()); T[name]['morse']=fit
    print(name,{k:{kk:round(float(vv),3) for kk,vv in v.items()} for k,v in fit.items()},flush=True)
json.dump(T,open('tersoff_results.json','w'),indent=1,default=float)
