import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pickle, glob, numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from predict import RAW, load_templates, meta
from assemble import *
from evalstruct import to_struct, rmsd_A
from pymatgen.core import Element
EL={e:Element(e) for e in Z}
EN={e:(EL[e].X if EL[e].X==EL[e].X else 2.0) for e in Z}
RAD={e:float(EL[e].atomic_radius or 1.5) for e in Z}
def inv(m,P):
    ks=list(m); n=0
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            d1=P[ks[i]]-P[ks[j]]; d2=P[m[ks[i]]]-P[m[ks[j]]]
            if d1*d2<0: n+=1
    return n
def role(T,m):
    z=np.array([f[2] for f in T.fr]); dz=np.abs(z-z.mean())*T.L[2]
    if dz.sum()<1e-6: return 0.0,0.0
    a=sum(EN[m[s]]*d for s,d in zip(T.els,dz))/dz.sum()-np.mean([EN[m[s]] for s in T.els])
    b=sum(EN[s]*d for s,d in zip(T.els,dz))/dz.sum()-np.mean([EN[s] for s in T.els])
    return a,b
old=pd.read_pickle('sel_data.pkl'); cache={(r.sid,r['rank']):r.rms for _,r in old.iterrows()}
V={}
for f in sorted(glob.glob('valfits_*.pkl')): V.update(pickle.load(open(f,'rb')))
tm={t.id:t for t in load_templates(meta[meta.split=='train'].id.tolist())}
part=int(sys.argv[1]); tot=int(sys.argv[2]); rows=[]; ncomp=0
for qi,(sid,p) in enumerate(V.items()):
    if not p or not p.get('ok') or qi%tot!=part: continue
    tr=None; smax=max(f['sc'] for f in p['fits'])
    for r,f in enumerate(p['fits']):
        T=tm[f['T']]; m=f['m']; a=np.linalg.norm(f['a']); b=np.linalg.norm(f['b']); cr=f['a'][0]*f['b'][1]-f['a'][1]*f['b'][0]
        if (sid,r) in cache: rms=cache[(sid,r)]
        else:
            if tr is None:
                L,A,els,fr=parse_answer(RAW[sid]['ans']); tr=to_struct(L,A,els,fr)
            pr=assemble(T,m,f['a'],f['b']); rr=rmsd_A(to_struct(pr['L'],pr['A'],pr['els'],pr['fr']),tr); rms=rr[0] if rr else np.nan; ncomp+=1
        ra,rb=role(T,m); ens=[EN[s] for s in m]; ene=[EN[e] for e in m.values()]
        rows.append(dict(sid=sid,rank=r,sc=f['sc'],dsc=smax-f['sc'],dZ=sum(abs(Z[s]-Z[e]) for s,e in m.items()),same=sum(s!=e for s,e in m.items()),
            dpg=sum(abs(EL[s].row-EL[e].row)+.5*abs(EL[s].group-EL[e].group) for s,e in m.items()),lra=abs(np.log(a/T.L[0])),lrb=abs(np.log(b/T.L[1])),n=T.n,cross=np.sign(cr),
            en_abs=sum(abs(x-y) for x,y in zip(ens,ene)),en_inv=inv(m,EN),rad_inv=inv(m,RAD),z_inv=inv(m,{e:Z[e] for e in Z}),
            role_new=ra,role_old=rb,role_diff=abs(ra-rb),rms=rms,T=f['T']))
    if qi%50==0: print(qi,ncomp,flush=True)
pd.DataFrame(rows).to_pickle('sel_data2_part%d.pkl'%part); print('done',len(rows),'queries',len(V))
