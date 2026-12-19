"""Blind candidate pipeline for one image + reduced formula, with injectable fold resources.
Mirrors chuhui/candidates/forward_dump.py:one() (OOF branch) but the template library, physics priors and H3 regressor
are passed explicitly, so any held-out formula set can be hidden. Uses only image + formula; never reads labels.
Stages and timings are returned so the benchmark can attribute cost."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):os.environ.setdefault(k,'1')
import sys,json,time
from pathlib import Path
import numpy as np,pandas as pd
T=Path(__file__).resolve().parents[2];RT=T/'Final_Submission/runtime'
sys.path[:0]=[str(RT),str(RT/'15_integrated_prediction'),str(RT/'00_baseline'),str(T/'Chuhui_Integration_Audit/source/runtime/16_learned_picker')]
_cwd=os.getcwd();os.chdir(RT)
import warnings;warnings.filterwarnings('ignore')
from engine import generate_candidates,physical,finish,standard
import pool,joint_candidate_generator as JCG
from forward_check import render,match
from imaging import Cell
os.chdir(_cwd)
_orig_heights_state=(pool.models,pool.colsH,pool.table,pool.med)
import physical_only as PO,joint_candidate_ranking as JR
KEY=9  # private fold key: every library lookup (templates, km counts, template frequency) goes to the injected store
def set_resources(store,prior,h3):
    """store: template-library dict (build.py format); prior: physics priors object; h3: (models,colsH,table,med).
    Patched lookups: JCG.fold/models (generation), PO.pools[KEY] (frequency, id assertion), JR.pools[KEY] (k_cost).
    Without the PO/JR patch, ordering() silently used the shipped sha256%3 library's km counts."""
    JCG.fold=lambda q:KEY;JCG.models=lambda f:(store,prior)
    PO.pools[KEY]=store;JR.pools[KEY]=store['km']
    pool.models,pool.colsH,pool.table,pool.med=h3
def front(im):
    """Image-only lattice/period front end (identical to api.generate_candidates when observations is None)."""
    o=os.getcwd();os.chdir(RT/'00_baseline')
    try:
        from blind import solve
        rows=sorted([r for r in solve(im)[0] if r['method']=='symmetry'],key=lambda r:r['loss'])
        return [{k:json.loads(r[k]) if k in ['L','uv','weights'] else float(r[k]) for k in 'L uv weights RMSE loss quality fold ac'.split()} for r in rows]
    finally:os.chdir(o)
def b3h3(t,hv):
    h,v,c=hv
    if t['h']<1e-8:h=0.
    z=np.array(t['z'])*t['h0']/max(t['h'],1e-9);h0=t['h0']
    new=z*h/max(h0,1e-9);cc=float(h+v)
    L=np.array(t['L']);frac=np.c_[np.array(t['xy'])%1,(.5+new/cc)%1]
    L,frac=standard(L,frac)
    return dict(lattice=[[float(a),float(b),0] for a,b in L]+[[0,0,cc]],frac=frac.tolist(),elements=t['elements']),cc,frac
def render_list(cs,im,k):
    """forward_dump-style render+match for the first k candidates, in each candidate's own image-frame basis
    (_L) with pre-standard() fractional coords (_frac) and B3+H3 height (_cc)."""
    cells={}
    for c in cs[:k]:
        Li=np.array(c['_L'],float);key=np.round(Li,6).tobytes()
        if key not in cells:cells[key]=Cell(im,Li)
        m=match(im,Li,render(Li,c['_cc'],c['_frac'],c['elements']),cell=cells[key]);c['fwd_nrmse']=m['nrmse'];c['fwd_pearson']=m['pearson']
def run(im,q,obs,K=10,render_k=10,keep_raw=False):
    """Returns (ranked, timing). ranked: every B3-ranked candidate with a 3D template, sorted by B3_rank, each with
    its B3+H3 structure; the first render_k also carry the forward-image match."""
    tm={};t=time.perf_counter()
    d=generate_candidates(im,q,config={'oof':True,'observations':obs});tm['generate']=time.perf_counter()-t;t=time.perf_counter()
    base,strings=physical(d,-1);raw={json.loads(s)['candidate_id']:json.loads(s) for s in strings};p=finish(pd.DataFrame(base))
    n_all=len(p);p=p[p.B3_rank.notna()].sort_values('B3_rank');p=p[[('z' in raw[j]) for j in p.candidate_id]].head(K)
    tm['rank']=time.perf_counter()-t;t=time.perf_counter()
    hv=dict(zip(p.candidate_id,pool.heights(p))) if len(p) else {};tm['h3']=time.perf_counter()-t;t=time.perf_counter()
    out=[];cells={}
    for j,r in enumerate(p.itertuples()):
        tt=raw[r.candidate_id];s,cc,frac=b3h3(tt,hv[r.candidate_id])
        c=dict(s,candidate_id=int(r.candidate_id),uid=tt.get('uid'),B3_rank=int(r.B3_rank),B3_score=float(r.B3_score) if pd.notna(r.B3_score) else None,
               R5=float(r.R5),fit_rmse=float(r.rmse),image_term=float(r.image),scatter_term=float(r.scatter),k=int(r.k),
               kind=tt.get('kind'),wp=tt.get('wp'),gp=tt.get('gp'),layer=tt.get('layer'),a=float(r.a),b=float(r.b),gamma=float(r.gamma))
        if keep_raw:c.update(_L=tt['L'],_cc=cc,_frac=frac)
        if j<render_k:
            Li=np.array(tt['L'],float);key=np.round(Li,6).tobytes()
            if key not in cells:cells[key]=Cell(im,Li)
            m=match(im,Li,render(Li,cc,frac,tt['elements']),cell=cells[key]);c.update(fwd_nrmse=m['nrmse'],fwd_pearson=m['pearson'])
        out.append(c)
    tm['render']=time.perf_counter()-t
    return out,dict(tm,n_generated=len(d['C']),n_physical=n_all,n_ranked3d=len(out),n_rendered=min(render_k,len(out)))
