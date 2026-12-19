import sys, os; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
import pickle, numpy as np, pandas as pd, warnings, zipfile; warnings.filterwarnings('ignore')
from predict import RAW, meta
from assemble import parse_answer
from jarvis.core.atoms import Atoms
from jarvis.core.lattice import Lattice
from jarvis.io.vasp.inputs import Poscar
from pymatgen.analysis.structure_matcher import StructureMatcher
sub=pd.read_csv('stem_predictions.csv'); ids=sub.id.tolist()
P={o['id']:o for o in pickle.load(open('test_preds.pkl','rb'))}
def atoms_from(L,A,els,fr):
    return Atoms(lattice_mat=Lattice.from_parameters(*L,*A).matrix,coords=np.array(fr),elements=list(els),cartesian=False)
def txt(a): return Poscar(a).to_string().replace('\n','\\n')
# prediction structures: from pickle, else parse csv text for fallback rows
rows=[]
for i,r in sub.iterrows():
    tl=r.prediction.strip().split('\n'); L=list(map(float,tl[0].split())); A=list(map(float,tl[1].split()))
    els=[x.split()[0] for x in tl[2:]]; fr=[list(map(float,x.split()[1:4])) for x in tl[2:]]
    pa=atoms_from(L,A,els,fr)
    Lt,At,et,ft=parse_answer(RAW[r.id]['ans']); ta=atoms_from(Lt,At,et,ft)
    rows.append((r.id,txt(ta),txt(pa),ta,pa))
name='AI-AtomGen-stem_structure-c2db_stem-test-rmse.csv'
with open(name,'w') as f:
    f.write('id,target,prediction\n')
    for i,t,p,_,_ in rows: f.write(i+','+t+','+p+'\n')
with zipfile.ZipFile(name+'.zip','w',zipfile.ZIP_DEFLATED) as z: z.write(name)

# per-parameter MAE benchmarks (plain numbers, id,target,prediction), same layout as the other AtomGen contributions
tr={r.id:parse_answer(RAW[r.id]['ans']) for r in sub.itertuples()}
for key,col,k in [('a','a',('L',0)),('b','b',('L',1)),('c','c',('L',2)),('alpha','alpha',('A',0)),('beta','beta',('A',1)),('gamma','gamma',('A',2))]:
    nm='AI-AtomGen-stem_structure_%s-c2db_stem-test-mae.csv'%key
    with open(nm,'w') as f:
        f.write('id,target,prediction\n')
        for r in sub.itertuples():
            L,A,_,_=tr[r.id]; f.write('%s,%s,%s\n'%(r.id,(L if k[0]=='L' else A)[k[1]],getattr(r,col)))
    with zipfile.ZipFile(nm+'.zip','w',zipfile.ZIP_DEFLATED) as z: z.write(nm)
# organizers' metric as in the notebook (anonymous = ignores element identity; mean over matched only)
m=StructureMatcher(stol=0.5,angle_tol=10,ltol=0.3); rms=[]; rms_named=[]
for i,t,p,ta,pa in rows:
    a=pa.pymatgen_converter(); b=ta.pymatgen_converter()
    try:
        d=m.get_rms_anonymous(a,b)
        if d[0] is not None: rms.append(d[0])
    except Exception: pass
    try:
        d=m.get_rms_dist(a,b)
        if d is not None: rms_named.append(d[0])
    except Exception: pass
rms=np.array(rms); rn=np.array(rms_named)
print('notebook metric (anonymous): matched %d/%d mean %.4f median %.4f'%(len(rms),len(rows),rms.mean(),np.median(rms)))
print('element-aware: matched %d/%d mean %.4f median %.4f'%(len(rn),len(rows),rn.mean(),np.median(rn)))
