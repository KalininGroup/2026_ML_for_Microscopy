"""Si at a bare graphene edge (zigzag and armchair ribbons): relax with each model, measure
in-plane Si-C / far C-C (two Si-C bonds) and C-Si-C angle, same quantities as e4_data.py."""
import sys, json, time, numpy as np
from ase.build import graphene_nanoribbon, graphene
from ase.optimize import FIRE
from ase.neighborlist import neighbor_list
name=sys.argv[1]; SAT=len(sys.argv)>2
def calc_of(n):
    if n=='MACE':
        from mace.calculators import mace_mp; return mace_mp(model='medium',default_dtype='float64',device='cpu')
    if n=='CHGNet':
        from chgnet.model.dynamics import CHGNetCalculator; return CHGNetCalculator(use_device='cpu')
    if n=='xTB':
        from tblite.ase import TBLite; return TBLite(method='GFN2-xTB',verbosity=0)
    from ase.calculators.tersoff import Tersoff
    return Tersoff.from_lammps({'Tersoff':'SiC.tersoff','EA':'SiC.erhart-albe.tersoff'}[n])
calc=calc_of(name)
# model lattice constant: 2-atom graphene cell scan
def e_a(a):
    g=graphene(a=a,vacuum=8.0); g.pbc=True; g.calc=calc; return g.get_potential_energy()
A=np.linspace(2.40,2.54,8); E=[e_a(a) for a in A]; p=np.polyfit(A,E,2); a=-p[1]/2/p[0]; acc=a/np.sqrt(3)
res=dict(a_lattice=a,CC=acc)
for kind,n,m in [('zigzag',6,4),('armchair',6,3)]:
    t0=time.time()
    rb=graphene_nanoribbon(n,m,type=kind,saturated=SAT,C_C=acc,vacuum=8.0); rb.pbc=True
    pos=rb.positions; isC=np.array(rb.get_chemical_symbols())=='C'; x=np.where(isC,pos[:,0],1e9)
    # ribbon: periodic along z, width along x, normal y
    ed=np.nonzero(x<x.min()+0.3)[0]; si=int(ed[np.argmin(np.abs(pos[ed,2]-pos[:,2].mean()))])
    sym=rb.get_chemical_symbols(); sym[si]='Si'; rb.set_chemical_symbols(sym)
    rb.positions[si,1]+=0.05; rb.calc=calc
    FIRE(rb,logfile=None).run(fmax=0.02,steps=1500)
    i,j,d,D=neighbor_list('ijdD',rb,2.3)
    m_=(i==si)&(np.array(rb.get_chemical_symbols())[j]=='C'); Dv=D[m_]; dd=d[m_]
    o=np.argsort(dd); Dv=Dv[o][:2]; dd=dd[o][:2]
    inplane=np.linalg.norm(Dv[:,[0,2]],axis=1)
    # far C-C: interior bonds farther than 4 acc from Si and > 1.5 acc from either edge
    ic,jc,dc,Dc=neighbor_list('ijdD',rb,1.7); P=rb.positions; s=np.array(rb.get_chemical_symbols())
    mid=(P[ic]+Dc/2); dsi=np.linalg.norm(mid-P[si],axis=1)
    xr=P[:,0]; xc=P[s=='C',0]; keep=(s[ic]=='C')&(s[jc]=='C')&(dsi>4*acc)&(P[ic,0]>xc.min()+1.5*acc)&(P[ic,0]<xc.max()-1.5*acc)
    ref3=np.median(dc[keep]); refp=np.median(np.linalg.norm(Dc[keep][:,[0,2]],axis=1))
    v1,v2=Dv[0][[0,2]],Dv[1][[0,2]]; ang=np.degrees(np.arccos(v1@v2/np.linalg.norm(v1)/np.linalg.norm(v2)))
    res[kind]=dict(SiC_A=dd.tolist(),SiC_inplane_over_CC=(inplane/refp).round(4).tolist(),mean_ratio=round(float((inplane/refp).mean()),4),
        ratio_3D=round(float(dd.mean()/ref3),4),angle_inplane=round(float(ang),1),Si_out_of_plane_A=round(float(P[si,1]-np.median(P[:,1])),3),
        n_Si_C_bonds=int(m_.sum()),time_s=round(time.time()-t0))
    rb.write(f'edge/edge_{name}_{kind}{"_H" if SAT else ""}.xyz')
    print(name,kind,res[kind],flush=True)
json.dump(res,open(f'edge/e5_{name}{"_H" if SAT else ""}.json','w'),indent=1,default=float)
