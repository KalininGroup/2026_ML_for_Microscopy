"""SEALED final check (run once after freeze). Reference = kinematic electron |F|^2 from the CIF atoms (gemmi).
The CIF is not used anywhere else in the pipeline."""
import sys,os,json,pickle,numpy as np,gemmi,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import merge,pipeline,ambiguity; from cell import *
H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=H+'/results'
st=gemmi.read_small_structure(H+'/data/sealed_cif/aspirin.cif'); st.change_occupancies_to_crystallographic()
calc=gemmi.StructureFactorCalculatorE(st.cell)
def F2(h): return abs(calc.calculate_sf_from_small_structure(st,list(map(int,h))))**2
A=pd.read_csv(R+'/aspirin_merged_2m_setting_A.csv'); B=pd.read_csv(R+'/aspirin_merged_2m_setting_B.csv')
def cc(m):
    ref=np.array([F2(h) for h in m[['H','K','L']].values]); k=m.n>=2
    return float(np.corrcoef(m.I[k],ref[k])[0,1]),float(np.corrcoef(np.sqrt(np.clip(m.I[k],0,None)),np.sqrt(ref[k]))[0,1]),int(k.sum())
o=dict(n_atoms=len(st.sites),spacegroup=st.spacegroup_hm,cc_A=cc(A),cc_B=cc(B))
fr=pd.read_csv(R+'/frames.csv'); F=pickle.load(open(R+'/index_true.pkl','rb')); FD=pickle.load(open(R+'/index_decoy.pkl','rb'))
U=[f for f,d in zip(F,FD) if pipeline.usable(f,d)]; ambiguity.normalise(U); assert [f['file'] for f in U]==list(fr.file)
T0=merge.table(merge.apply(U,np.ones(len(U)))); o['cc_unresolved']=cc(merge.merged(T0))
# per frame truth from the reference
truth=[]; 
for f in U:
    a=np.array([F2(h) for h in f['H']]); b=np.array([F2(h) for h in f['H']@SWAP.T]); y=np.sqrt(np.clip(f['I'],0,None))
    ca=np.corrcoef(y,np.sqrt(a))[0,1]; cb=np.corrcoef(y,np.sqrt(b))[0,1]; truth.append(ca-cb)
truth=np.array(truth); dec=np.abs(truth)>=0.2; t=np.where(truth>0,1,-1)
ours=fr.setting.values; met=np.where(fr.metric_dL.values>0,1,-1)
agree=np.mean(ours[dec]==t[dec]); o.update(n_frames=len(U),n_decisive=int(dec.sum()),
  per_frame_agreement_ours=float(max(agree,1-agree)),ours_global_matches_cif_label=bool(agree>.5),
  per_frame_agreement_metric_only=float(np.mean(met[dec]==t[dec])),per_frame_agreement_ours_conf_z3=float(np.mean((ours==t)[dec&(fr.z.values>3)]) if agree>.5 else float(np.mean((ours!=t)[dec&(fr.z.values>3)]))),n_decisive_z3=int((dec&(fr.z.values>3)).sum()))
json.dump(o,open(R+'/sealed_check.json','w'),indent=1); print(json.dumps(o,indent=1))
