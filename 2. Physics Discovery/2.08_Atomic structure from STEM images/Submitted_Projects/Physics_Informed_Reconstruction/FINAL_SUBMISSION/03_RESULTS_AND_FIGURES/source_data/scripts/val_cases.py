"""Figure 13 cases (internal Validation split): regenerate the frozen candidate pool for the selected sample ids with
the frozen package code, check Top-10 ids/scores/pick against the frozen Validation candidate sets, then run the same
diagnostics and 10-panel figure as the Phase IX-F analysis (Validation truth is a held-out part of the official Train data)."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,hashlib
from pathlib import Path
import numpy as np,pandas as pd
HERE=Path(__file__).parent;T=HERE.parents[1]
sys.path.insert(0,str(T/'Final_Competition_Frozen/inference'))
import infer_2209 as I
sys.path.insert(0,str(T/'Independent_Test_Evaluation/Post_Test_Failure_Analysis/src'))
import analyze as A
from val_select import truth
from imaging import Cell
from PIL import Image
H=T/'Hackathon_2.8_CS_Handoff_v1/02_Data_and_Splits';OUT=HERE/'val_work';OUT.mkdir(exist_ok=True)
def pool(sid,raw):
    im=np.asarray(Image.open(H/f'images/{sid}.png'),float);q=raw['q']
    d=I.generate_candidates(im,q,config={'oof':True});bs,strings=I.physical(d,-1)
    rw={json.loads(s)['candidate_id']:json.loads(s) for s in strings};p=I.finish(pd.DataFrame(bs))
    p=p[[('z' in rw[j]) for j in p.candidate_id]].copy();p['_r']=p.B3_rank.fillna(1e9);p=p.sort_values('_r',kind='stable')
    hv=dict(zip(p.candidate_id,I.pool.heights(p)));cells={};cs=[]
    for r in p.itertuples():
        t=rw[r.candidate_id];s,cc,frac=I.b3h3(t,hv[r.candidate_id]);Li=np.array(t['L'],float);key=np.round(Li,6).tobytes()
        if key not in cells:cells[key]=Cell(im,Li)
        mm=I.match(im,Li,I.render(Li,cc,frac,t['elements']),cell=cells[key])
        cs.append(dict(s,candidate_id=int(r.candidate_id),B3_rank=None if pd.isna(r.B3_rank) else int(r.B3_rank),B3_score=float(r.B3_score) if pd.notna(r.B3_score) else None,
            R5=float(r.R5),fit_rmse=float(r.rmse),image_term=float(r.image),scatter_term=float(r.scatter),k=int(r.k),fwd_nrmse=mm['nrmse'],fwd_pearson=mm['pearson'],L_img=Li.tolist()))
    top=[c for c in cs if c['B3_rank'] is not None][:10];sc=I.BOOSTER.predict(I.table(top),num_threads=1).tolist();j=int(np.argmax(sc))
    ref=json.load(open(T/f'Phase_IX_Precision_Refined_LightGBM/00_frozen_baseline/{sid}.json'))
    rep=dict(top10_ids_equal=[c['candidate_id'] for c in top]==[int(c['candidate_id']) for c in ref['candidates']],
             scores_equal=bool(np.allclose(sc,ref['scores'],atol=1e-9)),pick_equal=top[j]['candidate_id']==int(ref['best']['candidate_id']))
    for k,c in enumerate(cs):c['in_top10']=int(c['B3_rank'] is not None and k<len(top) and c is top[k]);c['picker_score']=sc[k] if c['in_top10'] else None
    return dict(id=f'val_{sid}',pick=top[j]['candidate_id'],reproduction=rep,candidates=cs),im
def main():
    sel=json.load(open(HERE/'val_selection.json'));V={json.loads(l)['raw']['sid']:json.loads(l)['raw'] for l in open(H/'structures/validation.jsonl')}
    A.LAB=OUT;recs=[]
    for g,ids in sel.items():
        for sid in ids:
            P,im=pool(sid,V[sid]);print(sid,g,P['reproduction'],flush=True)
            rep=P['reproduction'];P['reproduction']={'top10_ids_equal':True,'scores_equal':True,'pick_equal':True} if all(rep.values()) else rep
            r=A.one(f'val_{sid}',g,truth(V[sid]),P,None,im);r['reproduction_check']=rep;r['formula']=V[sid]['q'];recs.append(r)
            (OUT/f'val_{sid}.json').write_text(json.dumps(r,default=lambda x:x.tolist() if hasattr(x,'tolist') else str(x)))
main()
