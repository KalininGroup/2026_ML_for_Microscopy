"""negative control for the sealed comparator: reference |F|^2 permuted among reflections -> CC must be ~0. No decision uses it."""
import os,sys,json,numpy as np,gemmi,pandas as pd; H=os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R=H+'/results'
st=gemmi.read_small_structure(H+'/data/sealed_cif/aspirin.cif'); st.change_occupancies_to_crystallographic(); c=gemmi.StructureFactorCalculatorE(st.cell)
m=pd.read_csv(R+'/aspirin_merged_2m_setting_A.csv'); m=m[m.n>=2]; ref=np.array([abs(c.calculate_sf_from_small_structure(st,list(map(int,h))))**2 for h in m[['H','K','L']].values])
rng=np.random.default_rng(0); cc=[float(np.corrcoef(m.I,rng.permutation(ref))[0,1]) for _ in range(200)]
o=dict(n=len(m),cc_true_order=float(np.corrcoef(m.I,ref)[0,1]),cc_permuted_mean=float(np.mean(cc)),cc_permuted_max=float(np.max(cc)))
json.dump(o,open(R+'/sealed_negative_control.json','w'),indent=1); print(o)
