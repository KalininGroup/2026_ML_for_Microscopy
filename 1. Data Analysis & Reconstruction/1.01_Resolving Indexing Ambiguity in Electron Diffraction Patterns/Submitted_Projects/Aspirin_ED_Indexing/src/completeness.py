import sys,os,json,numpy as np,pandas as pd; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from cell import *
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))+'/results'; m=pd.read_csv(R+'/aspirin_merged_2m_setting_A.csv'); d=1/m.g.max()
H,g=hkls(CELL,d); U={tuple(h) for h in canon(H)}; o=dict(dmin=float(d),unique_possible_2m=len(U),unique_measured=len(m),completeness=len(m)/len(U),median_multiplicity=float(m.n.median()))
json.dump(o,open(R+'/completeness.json','w'),indent=1); print(o)
