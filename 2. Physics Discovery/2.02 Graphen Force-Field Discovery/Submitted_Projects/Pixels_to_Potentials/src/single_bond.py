"""Second MACE estimate of the Si-C stiffness: stretch one bond at a time.

One neighbour of the centre atom is moved along its bond by +-0.04 A (all else fixed), around
Si in the relaxed sheet and around a C in pristine graphene; k(Si-C) = k(C-C) + (E"_Si - E"_C).
Writes results/mace_single_bond.json. Usage: python single_bond.py <out_dir>
"""
import json, sys, numpy as np
from pathlib import Path
sys.path.insert(0,'src')
from ase.io import read
from mace.calculators import mace_mp
from mace_ref import graphene_sheet
calc=mace_mp(model="medium",default_dtype="float64",device="cpu")
out=Path(sys.argv[1])
m=json.load(open(str(out)+'/results/mace_si_graphene.json'))
rel=read(str(out)+'/results/mace_si_graphene_relaxed.xyz')
i_si=rel.get_chemical_symbols().index('Si')
ref=graphene_sheet(8,14,a_cc=m['C_C_eq_MACE_A'])
def scan(atoms,c,which):
    cell=np.diag(atoms.cell); d=atoms.positions-atoms.positions[c]; d[:,:2]-=cell[:2]*np.round(d[:,:2]/cell[:2])
    r=np.linalg.norm(d,axis=1); nn=np.argsort(r)[1:4]; j=nn[which]; u=d[j]/r[j]
    ds=np.linspace(-0.04,0.04,9); e=[]
    for dl in ds:
        t=atoms.copy(); t.calc=calc; t.positions[j]+=dl*u; e.append(t.get_potential_energy())
    return 2*np.polyfit(ds,e,2)[0]
res={}
si=[scan(rel,i_si,w) for w in range(3)]
c=[scan(ref,100,w) for w in range(3)]
ks=json.load(open(str(out)+'/results/mace_ks.json'))
res=dict(d2E_single_Si=si,d2E_single_C=c,k_SiC_single_bond=float(ks['k_CC_MACE']+np.mean(si)-np.mean(c)))
(out/'results'/'mace_single_bond.json').write_text(json.dumps(res, indent=2)); print(json.dumps(res))
