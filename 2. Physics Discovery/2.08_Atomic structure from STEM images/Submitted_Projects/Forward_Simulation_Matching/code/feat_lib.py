import numpy as np, pandas as pd
from assemble import Z
from pymatgen.core import Element
EL={e:Element(e) for e in Z}; EN={e:(EL[e].X if EL[e].X==EL[e].X else 2.0) for e in Z}; RAD={e:float(EL[e].atomic_radius or 1.5) for e in Z}
ZZ={e:Z[e] for e in Z}
def inv(m,P):
    ks=list(m); n=0
    for i in range(len(ks)):
        for j in range(i+1,len(ks)):
            if (P[ks[i]]-P[ks[j]])*(P[m[ks[i]]]-P[m[ks[j]]])<0: n+=1
    return n
def role(T,m):
    z=np.array([f[2] for f in T.fr]); dz=np.abs(z-z.mean())*T.L[2]
    if dz.sum()<1e-6: return 0.0,0.0
    a=sum(EN[m[s]]*d for s,d in zip(T.els,dz))/dz.sum()-np.mean([EN[m[s]] for s in T.els]); b=sum(EN[s]*d for s,d in zip(T.els,dz))/dz.sum()-np.mean([EN[s] for s in T.els]); return a,b
BASE=['rank','sc','dsc','nm','dZ','same','dpg','dZr','dpgr','lra','lrb','lrar','n','cross','nsame','nT']
NEW=['en_abs','en_inv','rad_inv','z_inv','role_new','role_old','role_diff','en_absr','en_invr','rad_invr','z_invr','role_diffr']
def make_rows(sid,fits,tm):
    rows=[]; smax=max(f['sc'] for f in fits)
    for r,f in enumerate(fits):
        T=tm[f['T']]; m=f['m']; a=np.linalg.norm(f['a']); b=np.linalg.norm(f['b']); cr=f['a'][0]*f['b'][1]-f['a'][1]*f['b'][0]; ra,rb=role(T,m)
        rows.append(dict(sid=sid,rank=r,sc=f['sc'],dsc=smax-f['sc'],dZ=sum(abs(Z[s]-Z[e]) for s,e in m.items()),same=sum(s!=e for s,e in m.items()),
          dpg=sum(abs(EL[s].row-EL[e].row)+.5*abs(EL[s].group-EL[e].group) for s,e in m.items()),lra=abs(np.log(a/T.L[0])),lrb=abs(np.log(b/T.L[1])),n=T.n,cross=np.sign(cr),
          en_abs=sum(abs(EN[s]-EN[e]) for s,e in m.items()),en_inv=inv(m,EN),rad_inv=inv(m,RAD),z_inv=inv(m,ZZ),role_new=ra,role_old=rb,role_diff=abs(ra-rb),T=f['T'],fi=r,rms=f.get('rms',np.nan)))
    return rows
def add_derived(D):
    g=D.groupby('sid')
    D['nm']=g.sc.transform(lambda s:(s-s.mean())/(s.std()+1e-9)); D['dZr']=D.dZ-g.dZ.transform('min'); D['dpgr']=D.dpg-g.dpg.transform('min'); D['lrar']=D.lra-g.lra.transform('min')
    D['nsame']=D.groupby(['sid','T']).sc.transform('count'); D['nT']=g['T'].transform('nunique')
    for c in ['en_abs','en_inv','rad_inv','z_inv','role_diff']: D[c+'r']=D[c]-g[c].transform('min')
    return D
