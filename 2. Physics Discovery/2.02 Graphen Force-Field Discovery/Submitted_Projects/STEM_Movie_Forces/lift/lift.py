"""3-D 'lifting' of 2-D STEM patches: x, y fixed at the measured positions (scaled to the model's C-C length),
heights relaxed with the model (outer ring > 7.5 A held flat). Reports Si height, 3-D Si-C, and in-plane force
left on the Si site vs on ordinary C further out (how far the measured layout is from the model's equilibrium)."""
import numpy as np, json, sys, time
from ase import Atoms
from ase.constraints import FixCartesian, FixAtoms
from ase.optimize import FIRE
from ase.neighborlist import neighbor_list
def lift_one(pt, calc, acc, h0=1.0):
    xy=np.array(pt['xy'])*acc; n=len(xy); si=pt['si']
    at=Atoms(pt['sym'],positions=np.c_[xy,np.zeros(n)],cell=[60,60,30],pbc=False); at.center()
    at.positions[si,2]+=h0
    r=np.linalg.norm(xy-xy[si],axis=1); outer=np.nonzero(r>7.5)[0]
    at.set_constraint([FixAtoms(indices=outer),FixCartesian(np.setdiff1d(np.arange(n),outer),mask=(1,1,0))])
    at.calc=calc; FIRE(at,logfile=None).run(fmax=0.02,steps=800)
    F=at.get_forces(apply_constraint=False); z=at.positions[:,2]; sy=np.array(pt['sym'])
    i,j,d=neighbor_list('ijd',at,2.15); nbC=[int(jj) for ii,jj,dd in zip(i,j,d) if ii==si and sy[jj]=='C']
    ic,jc=neighbor_list('ij',at,1.75); deg=np.bincount(ic,minlength=n)
    ring=np.nonzero((r>2.5)&(r<6.0)&(sy=='C'))[0]; zref=np.median(z[ring])
    ref=np.nonzero((r>3.5)&(r<6.5)&(sy=='C')&(deg==3))[0]
    site=[si]+nbC
    rms=lambda ids: float(np.sqrt(np.mean(np.sum(F[ids][:,:2]**2,axis=1)))) if len(ids) else float('nan')
    return dict(h_Si=round(float(z[si]-zref),3),SiC_3D=round(float(np.mean([at.get_distance(si,k) for k in nbC])),3) if nbC else None,
                n_C=len(nbC),F_site=round(rms(site),3),F_ref=round(rms(ref),3),F_ratio=round(rms(site)/max(rms(ref),1e-6),3))
if __name__=='__main__':
    name=sys.argv[1]; nmax=int(sys.argv[2]) if len(sys.argv)>2 else 999
    exec(open('edge/calcs.py').read()); calc=calc_of(name)
    if name in ('Tersoff','EA'):          # ASE Tersoff: 0**(n-1) with n<1 when an atom has a single neighbour; the derivative term is zero then
        from ase.calculators.tersoff import Tersoff as _T
        _orig=_T._calc_bij_d
        _T._calc_bij_d=lambda self,zeta,beta,n: 0.0 if zeta==0 else _orig(self,zeta,beta,n)
    from ase.build import graphene
    def e_a(a):
        g=graphene(a=a,vacuum=8.0); g.pbc=True; g.calc=calc; return g.get_potential_energy()
    A=np.linspace(2.40,2.54,8); p=np.polyfit(A,[e_a(x) for x in A],2); a=-p[1]/2/p[0]; acc=a/np.sqrt(3)
    import os
    PT=json.load(open('lift/patches.json')); t0=time.time()
    out=json.load(open(f'lift/lift_{name}.json')) if os.path.exists(f'lift/lift_{name}.json') else {'model':name,'acc':acc}
    for env,pts in PT.items():
        out.setdefault(env,[])
        for pt in pts[:nmax]:
            if any(x.get('frame')==pt['frame'] and x.get('site')==pt['site'] for x in out[env]): continue
            try: res=lift_one(pt,calc,acc)
            except Exception as ex: res=dict(error=repr(ex))
            res.update(frame=pt['frame'],site=pt['site']); out[env].append(res); json.dump(out,open(f'lift/lift_{name}.json','w'),indent=1)
        ok=[x for x in out[env] if 'F_ratio' in x]
        if not ok: continue
        print(name,env,len(ok),'h_Si %.2f'%np.median([x['h_Si'] for x in ok]),'SiC3D %.3f'%np.median([x['SiC_3D'] for x in ok if x['SiC_3D']]),
              'F_ratio %.2f'%np.median([x['F_ratio'] for x in ok]),'%.0f s'%(time.time()-t0),flush=True)
        json.dump(out,open(f'lift/lift_{name}.json','w'),indent=1)
