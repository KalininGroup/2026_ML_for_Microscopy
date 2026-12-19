import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pickle, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from predict import RAW, load_templates, meta
from assemble import *
from evalstruct import to_struct, rmsd_A
from pymatgen.core import Element
EL={e:Element(e) for e in Z}
V={}
for i in (1,2,3): V.update(pickle.load(open('valfits_%d.pkl'%i,'rb')))
tm={t.id:t for t in load_templates(meta[meta.split=='train'].id.tolist())}
rows=[]
for qi,(sid,p) in enumerate(V.items()):
    if not p or not p.get('ok'): continue
    L,A,els,fr=parse_answer(RAW[sid]['ans']); tr=to_struct(L,A,els,fr)
    scs=[f['sc'] for f in p['fits']]; smax=max(scs)
    for r,f in enumerate(p['fits']):
        T=tm[f['T']]; m=f['m']; a=np.linalg.norm(f['a']); b=np.linalg.norm(f['b'])
        pr=assemble(T,m,f['a'],f['b']); rr=rmsd_A(to_struct(pr['L'],pr['A'],pr['els'],pr['fr']),tr)
        cross=f['a'][0]*f['b'][1]-f['a'][1]*f['b'][0]
        rows.append(dict(sid=sid,rank=r,sc=f['sc'],dsc=smax-f['sc'],dZ=sum(abs(Z[s]-Z[e]) for s,e in m.items()),
            same=sum(s!=e for s,e in m.items()),dpg=sum(abs(EL[s].row-EL[e].row)+.5*abs(EL[s].group-EL[e].group) for s,e in m.items()),
            lra=abs(np.log(a/T.L[0])),lrb=abs(np.log(b/T.L[1])),n=T.n,ntrue=len(tr),cross=np.sign(cross),
            dgam=abs(pr['A'][2]-T.A[2]) if hasattr(T,'A') else 0, aval=a, rms=(rr[0] if rr else np.nan), T=f['T']))
    if qi%20==0: print(qi,flush=True)
pd.DataFrame(rows).to_pickle('sel_data.pkl'); print('done',len(rows))
