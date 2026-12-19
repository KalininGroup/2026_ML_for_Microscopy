"""Score the frozen LightGBM-2209 picks on the internal Validation split (473 formula-grouped held-out images from the
official Train data) and select representative cases for Figure 13 by fixed rules (first by sample id in each class):
  high_accuracy      : strict hit and rms < 0.02 A
  column_overlap     : strict hit and the true cell has >= 1 mixed-element projected column (0.3 A)
  out_of_plane       : registered, xy < 0.05 A, dz > 0.3 A
  layer_order_roles  : registered, rms > 0.3 A, element layer sequence differs from truth
  primitive_supercell: Cartesian unregistered, tight StructureMatcher equivalent (attempt_supercell)"""
import os
os.environ['OMP_NUM_THREADS']='1'
import sys,json,glob
from pathlib import Path
import numpy as np,pandas as pd
T=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(T/'Independent_Test_Evaluation/Post_Test_Failure_Analysis/src'))
import analyze as A
from pymatgen.core import Structure
H=T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits'
ZE={v:k for k,v in A.C.Z.items()}
def truth(r):
    L=np.array(r['L_A']);el=[ZE[z] for z in r['Z']];a,b,c=np.linalg.norm(L,axis=1)
    g=np.degrees(np.arccos(L[0]@L[1]/a/b))
    return dict(frac=r['frac'],L_A=r['L_A'],Z=r['Z'],elements=el,abc=[a,b,c],angles=[90,90,g])
def main():
    V={json.loads(l)['raw']['sid']:truth(json.loads(l)['raw']) for l in open(H/'structures/validation.jsonl')}
    rows=[]
    for p in sorted(glob.glob(str(T/'Phase_IX_Precision_Refined_LightGBM/00_frozen_baseline/[0-9]*.json')),key=lambda p:int(Path(p).stem)):
        sid=int(Path(p).stem)
        if sid not in V:continue
        d=json.load(open(p));b=d['best'];c=dict(lattice=json.loads(b['lattice']) if isinstance(b['lattice'],str) else b['lattice'],
            frac=json.loads(b['frac']) if isinstance(b['frac'],str) else b['frac'],elements=json.loads(b['elements'].replace("'",'"')) if isinstance(b['elements'],str) else b['elements'])
        q=V[sid];r=A.cart_label(c,q);tz,_,_=A.truth_z(q);ts,_=A.layer_seq(tz,q['elements']);zz,_,_=A.pz(c);ps,_=A.layer_seq(zz,c['elements'])
        T2=np.array(q['L_A'])[:2,:2];_,_,els=A.columns(np.array(q['frac'])[:,:2]@T2,q['Z'],T2)
        eq=None
        if not r['registered']:
            try:eq=int(bool(A.SMT.fit(A.pstruct(c),A.tstruct(q))))
            except Exception:eq=0
        rows.append(dict(sample_id=sid,**{k:r[k] for k in ['registered','hit','rms','xy','dz']},layer_equal=int(ts==ps),mixed_col=int(any(len(e)>1 for e in els)),tightSM_equiv=eq,n_atoms=len(q['Z'])))
    D=pd.DataFrame(rows);D.to_csv(Path(__file__).parent/'val_frozen_pick_scores.csv',index=False)
    R=lambda m:D[m].sort_values('sample_id').sample_id.tolist()
    sel=dict(high_accuracy=R((D.hit==1)&(D.rms<.02))[:1],column_overlap=R((D.hit==1)&(D.mixed_col==1)&(D.n_atoms>=5))[:1],
        out_of_plane=R((D.registered==1)&(D.xy<.05)&(D.dz>.3))[:1],layer_order_roles=R((D.registered==1)&(D.rms>.3)&(D.layer_equal==0))[:1],
        primitive_supercell=R((D.registered==0)&(D.tightSM_equiv==1))[:1])
    (Path(__file__).parent/'val_selection.json').write_text(json.dumps(sel,indent=1))
    print(len(D),'samples; registered',int(D.registered.sum()),'hits',int(D.hit.sum()),'mean rms reg',D.rms.mean());print(sel)
    print({k:int(v) for k,v in dict(hi=((D.hit==1)&(D.rms<.02)).sum(),oop=((D.registered==1)&(D.xy<.05)&(D.dz>.3)).sum(),lay=((D.registered==1)&(D.rms>.3)&(D.layer_equal==0)).sum(),prim=((D.registered==0)&(D.tightSM_equiv==1)).sum(),unreg=(D.registered==0).sum()).items()})
if __name__=="__main__":main()
