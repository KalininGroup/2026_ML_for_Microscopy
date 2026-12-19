"""Frozen competition inference: B3 physical candidates + H3 heights + LightGBM 2209 picker (55 features, Top-10).
Inputs per sample (allow-list): id (identifier only), image (256x256 PNG), question text -> reduced chemical formula
parsed from "The chemical formula is X." No answer/messages field is accepted.
Resources (all inside this package): runtime/00_baseline (generator, lib.json, models/f3.pkl, models/priors.pkl,
weights.json), runtime/06_thickness_regression/thickness_regressor.joblib (H3), runtime/16_learned_picker
(picker_lgbm.joblib, features.json, forward_check.py). Same resources as the frozen Validation replay, which this code
reproduced end to end with zero difference (ids, B3+H3 structures, forward match, 55 features, pick).
usage: python infer_2209.py MANIFEST.json OUT_DIR [WORKER NWORKERS]
MANIFEST.json: [{"id":..,"question":..,"image":"relative/or/absolute.png"}, ...]  (paths relative to the manifest)
Writes OUT_DIR/<sha24(id)>.json per sample (resumable), never overwrites."""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS','BLIS_NUM_THREADS'):os.environ[k]='1'
import sys,json,re,math,time,hashlib,traceback,warnings
from pathlib import Path
from collections import Counter
warnings.filterwarnings('ignore')
PKG=Path(__file__).resolve().parents[1];RT=PKG/'runtime'
sys.path[:0]=[str(PKG/'deps'),str(RT),str(RT/'15_integrated_prediction'),str(RT/'00_baseline'),str(RT/'16_learned_picker')]
import numpy as np,pandas as pd,joblib,pickle
from PIL import Image
_cwd=os.getcwd();os.chdir(RT)
from engine import generate_candidates,physical,finish,standard
import pool,joint_candidate_generator as JCG,physical_only as PO,joint_candidate_ranking as JR
from forward_check import render,match
from imaging import Cell
os.chdir(_cwd)
import lightgbm as lgb
# ---------------- resources ----------------
KEY=9
STORE=pickle.load(open(RT/'00_baseline/models/f3.pkl','rb'));PRIOR=pickle.load(open(RT/'00_baseline/models/priors.pkl','rb'))
H3=joblib.load(RT/'06_thickness_regression/thickness_regressor.joblib');H3[0]['ET'].steps[-1][1].n_jobs=1
JCG.fold=lambda q:KEY;JCG.models=lambda f:(STORE,PRIOR);PO.pools[KEY]=STORE;JR.pools[KEY]=STORE['km']
pool.models,pool.colsH,pool.table,pool.med=H3
_m,_F=joblib.load(RT/'16_learned_picker/picker_lgbm.joblib');BOOSTER=_m if isinstance(_m,lgb.Booster) else _m.booster_
FEATURES=json.load(open(RT/'16_learned_picker/features.json'));assert BOOSTER.feature_name()==FEATURES==list(_F)
# ---------------- 55 features (picker_data.py / picker_train.py definitions) ----------------
P=pd.read_csv(RT/'00_baseline/element_properties_complete.csv').set_index('element')
COL=P.Column.to_dict();ZZ=P.Z.to_dict();EN=P.Electronegativity.to_dict();RAD=P.covalent_A.to_dict()
RAW=['B3_rank','B3_score','R5','fit_rmse','image_term','scatter_term','k','fwd_nrmse','fwd_pearson']
DIFF=['fwd_nrmse','fit_rmse','B3_score','R5','image_term','h','p_sig_el','p_sig_col','cnt_sig_col']
def layers(z,el,tol=.3):
    o=np.argsort(z);out=[];last=None
    for i in o:
        if last is None or z[i]-last>tol:out.append([])
        out[-1].append(el[i]);last=z[i]
    return [sorted(x) for x in out]
def sigs(z,el):
    L=layers(np.asarray(z,float),el);se=tuple('-'.join(x) for x in L);sc=tuple('-'.join(str(int(COL[e])) for e in x) for x in L)
    return min(se,se[::-1]),min(sc,sc[::-1]),L
def ms(el):return tuple(sorted(Counter(int(COL[e]) for e in set(el)).items()))
SE,SC,ME,MC=Counter(),Counter(),Counter(),Counter()
for a in json.load(open(RT/'00_baseline/lib.json')).values():
    s1,s2,_=sigs(a['z_centered'],a['names']);SE[s1]+=1;SC[s2]+=1;ME[tuple(sorted(set(a['names'])))]+=1;MC[ms(a['names'])]+=1
def feats(c):
    el=c['elements'];Lt=np.array(c['lattice']);cc=Lt[2][2];z=np.array(c['frac'])[:,2]*cc;z=z-z.mean()
    s_el,s_col,L=sigs(z,el);top,bot=L[-1],L[0];outer=top+bot;mid=L[len(L)//2]
    fz=lambda xs,d:float(np.mean([d[e] for e in xs]));allel=sorted(set(el))
    r=dict(h=float(np.ptp(z)),c=float(cc),n_layers=len(L),flat=float(np.ptp(z)<.3),n_atoms=len(el),
     outer_Z=fz(outer,ZZ),outer_EN=fz(outer,EN),outer_rad=fz(outer,RAD),outer_col=fz(outer,COL),inner_Z=fz(mid,ZZ),inner_EN=fz(mid,EN),inner_col=fz(mid,COL),
     outer_EN_minus_mean=fz(outer,EN)-fz(el,EN),outer_Z_minus_mean=fz(outer,ZZ)-fz(el,ZZ),outer_rad_minus_mean=fz(outer,RAD)-fz(el,RAD),
     sym_outer=float(sorted(top)==sorted(bot)),outer_halogen=float(np.mean([COL[e]==17 for e in outer])),outer_chalc=float(np.mean([COL[e]==16 for e in outer])),
     n_el=len(allel),mean_Z=fz(el,ZZ),mean_EN=fz(el,EN),cnt_sig_el=SE[s_el],cnt_sig_col=SC[s_col],cnt_set_el=ME[tuple(allel)],cnt_set_col=MC[ms(el)])
    r['p_sig_el']=(r['cnt_sig_el']+.1)/(r['cnt_set_el']+1);r['p_sig_col']=(r['cnt_sig_col']+.1)/(r['cnt_set_col']+1);return r
def table(cs):
    d=pd.DataFrame([dict({k:c[k] for k in RAW},**feats(c)) for c in cs]).astype({'B3_score':float}).sort_values('B3_rank',kind='stable')
    for k in DIFF:d[k+'_d1']=d[k]-d[k].iloc[0];d[k+'_dmin']=d[k]-d[k].min()
    d['rank_in']=d.B3_rank;return d[FEATURES]
# ---------------- inference ----------------
def formula_from_question(q):
    m=re.fullmatch(r'The chemical formula is ([A-Za-z0-9]+)\. Generate atomic structure description with lattice lengths, angles, coordinates, and atom types\. Also predict the Miller index\.',q.strip())
    if not m:raise ValueError('unexpected question text')
    c=Counter()
    for e,n in re.findall(r'([A-Z][a-z]?)([0-9]*)',m.group(1)):c[e]+=int(n or 1)
    g=math.gcd(*c.values());return ''.join(e+str(c[e]//g) for e in sorted(c))
def b3h3(t,hv):
    h,v,c=hv
    if t['h']<1e-8:h=0.
    z=np.array(t['z'])*t['h0']/max(t['h'],1e-9);h0=t['h0'];new=z*h/max(h0,1e-9);cc=float(h+v)
    L=np.array(t['L']);frac=np.c_[np.array(t['xy'])%1,(.5+new/cc)%1];L,frac=standard(L,frac)
    return dict(lattice=[[float(a),float(b),0] for a,b in L]+[[0,0,cc]],frac=frac.tolist(),elements=t['elements']),cc,frac
def predict(im,q,K=10):
    d=generate_candidates(im,q,config={'oof':True})   # 'oof' only routes the library lookup to KEY (the full f3 store)
    base,strings=physical(d,-1);raw={json.loads(s)['candidate_id']:json.loads(s) for s in strings};p=finish(pd.DataFrame(base))
    p=p[p.B3_rank.notna()].sort_values('B3_rank');p=p[[('z' in raw[j]) for j in p.candidate_id]].head(K)
    if not len(p):raise ValueError('no 3D candidate')
    hv=dict(zip(p.candidate_id,pool.heights(p)));cs=[];cells={}
    for r in p.itertuples():
        t=raw[r.candidate_id];s,cc,frac=b3h3(t,hv[r.candidate_id]);Li=np.array(t['L'],float);key=np.round(Li,6).tobytes()
        if key not in cells:cells[key]=Cell(im,Li)
        m=match(im,Li,render(Li,cc,frac,t['elements']),cell=cells[key])
        cs.append(dict(s,candidate_id=int(r.candidate_id),B3_rank=int(r.B3_rank),B3_score=float(r.B3_score) if pd.notna(r.B3_score) else None,R5=float(r.R5),
                       fit_rmse=float(r.rmse),image_term=float(r.image),scatter_term=float(r.scatter),k=int(r.k),fwd_nrmse=m['nrmse'],fwd_pearson=m['pearson']))
    s=BOOSTER.predict(table(cs),num_threads=1);j=int(np.argmax(s))
    return cs[j],[float(v) for v in s],[c['candidate_id'] for c in cs]
def main(man,out,w=0,nw=1):
    rows=json.load(open(man));base=Path(man).resolve().parent;out=Path(out);out.mkdir(parents=True,exist_ok=True)
    for r in rows[w::nw]:
        assert set(r)<= {'id','question','image','image_sha256'},'only allow-listed input fields'
        p=out/(hashlib.sha256(r['id'].encode()).hexdigest()[:24]+'.json')
        if p.exists():continue
        t0=time.time()
        try:
            ip=Path(r['image']);ip=ip if ip.is_absolute() else base/ip;b=ip.read_bytes()
            if 'image_sha256' in r:assert hashlib.sha256(b).hexdigest()==r['image_sha256']
            im=np.asarray(Image.open(ip),float);q=formula_from_question(r['question'])
            best,scores,ids=predict(im,q)
            rec=dict(id=r['id'],formula=q,lattice=best['lattice'],frac=best['frac'],elements=best['elements'],candidate_id=best['candidate_id'],
                     B3_rank=best['B3_rank'],scores=scores,candidate_ids=ids,seconds=time.time()-t0,status='ok')
        except Exception:
            rec=dict(id=r['id'],status='error',error=traceback.format_exc()[-800:],seconds=time.time()-t0)
        tmp=p.with_suffix('.part');tmp.write_text(json.dumps(rec));tmp.replace(p);print(r['id'],rec['status'],round(rec['seconds'],1),flush=True)
if __name__=='__main__':main(sys.argv[1],sys.argv[2],*(int(a) for a in sys.argv[3:5]))
