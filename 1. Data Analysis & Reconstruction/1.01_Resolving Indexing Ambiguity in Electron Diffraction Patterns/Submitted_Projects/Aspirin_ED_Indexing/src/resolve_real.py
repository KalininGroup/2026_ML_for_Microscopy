"""real data: usable frames -> resolve ambiguity -> global setting from pooled metric -> merge -> outputs + validation (no CIF here)"""
import sys,json,pickle,numpy as np,pandas as pd
sys.path.insert(0,__file__.rsplit('/',1)[0]); import pipeline,ambiguity,merge
from cell import *
R=sys.argv[1]; F=pickle.load(open(R+'/index_true.pkl','rb')); FD=pickle.load(open(R+'/index_decoy.pkl','rb')); out={}
L=np.array([f.get('L',-99) for f in F]); LD=np.array([f.get('L',-99) for f in FD])
for th in (20,30,40,60,80,100): out[f'frames_score_gt_{th}']=dict(true=int((L>th).sum()),decoy=int((LD>th).sum()))
U=[f for f,d in zip(F,FD) if pipeline.usable(f,d)]; UD=[f for f in FD if pipeline.usable(f)]; out['usable_true']=len(U); out['usable_decoy']=len(UD); out['n_frames']=len(F)
ambiguity.normalise(U); s,z,info=ambiguity.solve(U); dL=np.array([f['dL'] for f in U]); pooled=float(np.sum(s*dL)); g=1 if pooled>0 else -1; s=s*g
out.update(solve={k:float(v) for k,v in info.items()},pooled_metric_dL=pooled,n_metric_agrees_with_intensity=int(np.sum(np.sign(dL)==s)),median_z=float(np.median(z)),n_z_gt3=int((z>3).sum()),n_swapped=int((s<0).sum()))
# bootstrap the global decision over frames
rng=np.random.default_rng(0); bs=[np.sum((s*dL)[rng.integers(len(dL),size=len(dL))])>0 for _ in range(2000)]; out['global_bootstrap_frac']=float(np.mean(bs))
fr=merge.apply(U,s); T=merge.table(fr); m=merge.merged(T)
out['cc_half']=merge.cc_half(T); out['cc_half_shells']=merge.shells(T); out['n_obs']=len(T); out['n_unique_2m']=len(m)
# controls: (a) no resolution (all setting 0) (b) indices shuffled between frames (c) random signs
T0=merge.table(merge.apply(U,np.ones(len(U)))); out['cc_half_unresolved']=merge.cc_half(T0)
Tr=merge.table(merge.apply(U,rng.choice([-1,1],len(U)))); out['cc_half_random_signs']=merge.cc_half(Tr)
Ts=T.copy(deep=True); Iv=Ts.I.to_numpy().copy(); fv=Ts.fid.to_numpy(); rs=np.random.default_rng(1)
for q in np.unique(fv): k=np.flatnonzero(fv==q); Iv[k]=Iv[rs.permutation(k)]
Ts['I']=Iv; out['cc_half_shuffled_within_frame']=merge.cc_half(Ts)
# Laue check, triclinic merge (Friedel only): CC between I(h,k,l) and its 2-fold mate (-h,k,-l), and the swap mate (l,-k,h)
def friedel(H): H=np.array(H).copy(); f=(H[:,0]<0)|((H[:,0]==0)&((H[:,1]<0)|((H[:,1]==0)&(H[:,2]<0)))); H[f]*=-1; return H
def laue(frs):
    m1=merge.merged(merge.table(frs,friedel)).set_index(['H','K','L']).I; o={}
    for nm,M in (('twofold_b',np.diag([-1,1,-1])),('swap_ac',SWAP)):
        K=np.array(m1.index.tolist()); K2=friedel(K@M.T); k=[tuple(x) in m1.index and tuple(x)!=tuple(y) for x,y in zip(K2,K)]
        o[nm]=(float(np.corrcoef(m1.values[k],m1.loc[[tuple(x) for x in K2[k]]].values)[0,1]),int(np.sum(k)))
    return o
out['cc_triclinic_resolved']=laue(fr); out['cc_triclinic_unresolved']=laue(merge.apply(U,np.ones(len(U))))
out['cc_triclinic_random_signs']=[laue(merge.apply(U,np.random.default_rng(k).choice([-1,1],len(U))))['swap_ac'][0] for k in range(5)]
# absences, validation only (never input)
def absn(m):
  mm=m.copy(); mm['N']=mm.I/mm.groupby(pd.cut(mm.g,10)).I.transform('mean')
  def cls(q): return dict(n=int(len(q)),meanN=float(q.N.mean()) if len(q) else None)
  return dict(h0l_l_odd=cls(mm[(mm.K==0)&(mm.L%2==1)]),h0l_l_even=cls(mm[(mm.K==0)&(mm.L%2==0)&(mm.L+mm.H!=0)]),h0l_h_odd=cls(mm[(mm.K==0)&(mm.H%2!=0)]),h0l_h_even=cls(mm[(mm.K==0)&(mm.H%2==0)]),
     k0_odd=cls(mm[(mm.H==0)&(mm.L==0)&(mm.K%2==1)]),k0_even=cls(mm[(mm.H==0)&(mm.L==0)&(mm.K%2==0)]))
out['absence_check']=absn(m); out['absence_check_unresolved']=absn(merge.merged(T0))
import heldout; out['heldout_delta_cc']=heldout.heldout([dict(f) for f in U])
# outputs
sc=merge.write_hklf4(T,R+'/aspirin_setting_A.hkl'); merge.write_ins(R+'/aspirin_setting_A.ins','aspirin serial PED, setting A, consistent indexing, metric only'); T.to_csv(R+'/aspirin_unmerged_setting_A.csv',index=False); Tsw=T.copy(); Tsw[['h','k','l']]=T[['h','k','l']].values@SWAP.T; merge.write_hklf4(Tsw,R+'/aspirin_setting_B.hkl'); merge.write_ins(R+'/aspirin_setting_B.ins','aspirin serial PED, setting B = A reindexed (h,k,l)->(l,-k,h)')
m.to_csv(R+'/aspirin_merged_2m_setting_A.csv',index=False); mB=merge.merged(merge.table(merge.apply(U,-s))); mB.to_csv(R+'/aspirin_merged_2m_setting_B.csv',index=False)
pd.DataFrame(dict(file=[f['file'] for f in U],setting=s,z=z,metric_dL=dL,score=[f['L'] for f in U],n_refl=[len(f['H']) for f in U])).to_csv(R+'/frames.csv',index=False)
json.dump(out,open(R+'/real_summary.json','w'),indent=1,default=float); print(json.dumps(out,indent=1,default=float))
