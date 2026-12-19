"""One-shot pre-registered evaluation of the frozen prediction independent_run_352.jsonl (Phase IX-E).

Authorization status: the organisers have NOT replied to the question whether local access to the official test
answers is permitted. This run is NOT formally authorised; it is a single local evaluation performed on the
instruction of the team lead (Xiaoyu) and is recorded as such.

modes
  dryrun : Training data only (HF train answers). Predictions = parsed Train truth (expect 0 error) plus a
           deterministic perturbation set (exercise unregistered / wrong-composition / shifted paths). No test data.
  test   : requires PREREGISTRATION.json; verifies sha256 of this script, the evaluator, the config, the Cartesian
           scorer, the predictions and the sealed answers; creates eval_only/SCORED_ONCE.lock with O_EXCL (refuses if
           it exists); reads ONLY columns id, answer of the sealed parquet in an isolated pyarrow-26 subprocess.
           Per-sample results -> eval_only/ (local, read-only, never synced). Aggregates -> reports/.

Metrics (kept separate, never mixed)
  LATTICE  : |a|,|b|,|c| = norms of predicted lattice vectors vs answer a,b,c; angles from pymatgen Lattice vs
             answer angles; MAE over all samples with a valid prediction (denominator stated). Raw, no re-basing.
             Diagnostic: eq_a = |a| difference after finite integer re-basing (cartesian.basis).
  JARVIS   : StructureMatcher(stol=0.5, angle_tol=10, ltol=0.3).get_rms_dist(pred, target)[0]; dimensionless
             (normalised by (V/N)^(1/3)); mean over matched pairs only (jarvis_leaderboard rebuild.py L467-500).
  CART (A) : frozen cartesian.py score(); registered = assignment exists; mean over registered, atom-pooled,
             median, in-plane (xy) and out-of-plane (dz) components; strict hit = matched and rms<0.1 A.
"""
import os
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):os.environ[k]='1'
import sys,json,re,hashlib,subprocess,time,warnings,platform
from pathlib import Path
import numpy as np,pandas as pd
warnings.filterwarnings('ignore')
S=Path(__file__).resolve().parent;E=S.parent;T=E.parent
RT=E/'frozen_model/runtime';HF=T/'.venv_hfread/bin/python'
TEST_PARQUET=E/'eval_only/test-00000-of-00001.parquet'
TRAIN_PARQUET=T/'data/official_hf_c2db_stem/train_meta/train-00000-of-00001.parquet'
PRED=E/'predictions/independent_run_352.jsonl'
MANIFEST=T/'data/official_hf_c2db_stem/test_inputs/manifest.json'
IDS=E/'predictions/official_test_ids.json'
PREREG=S/'PREREGISTRATION.json';LOCK=E/'eval_only/SCORED_ONCE.lock'
sys.path.insert(0,str(S))
from evaluate import parse_answer
o=os.getcwd();os.chdir(RT);sys.path[:0]=[str(RT),str(RT/'10_ML2_candidate_pool')]
import cartesian as C
os.chdir(o)
from pymatgen.core import Structure,Lattice,Composition
from pymatgen.analysis.structure_matcher import StructureMatcher
SM=StructureMatcher(stol=.5,angle_tol=10,ltol=.3)
BINS=[('<0.05',0,.05),('0.05-0.1',.05,.1),('0.1-0.2',.1,.2),('0.2-0.5',.2,.5),('0.5-1',.5,1),('>1',1,np.inf)]
PEN=[.25,.5,1.,2.]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def read_answers(pq):
    code=("import pyarrow.parquet as pq,json,sys;t=pq.read_table(sys.argv[1],columns=['id','answer']);"
          "json.dump(t.to_pylist(),sys.stdout)")
    out=subprocess.run([str(HF),'-I','-c',code,str(pq)],capture_output=True,text=True,check=True).stdout
    return {r['id']:r['answer'] for r in json.loads(out)}
def qformula(q):
    m=re.fullmatch(r'The chemical formula is ([A-Za-z0-9]+)\. Generate atomic structure description with lattice '
                   r'lengths, angles, coordinates, and atom types\. Also predict the Miller index\.',q)
    return m.group(1)
def valid(p,formula):
    """complete valid prediction: present, finite, volume>0, >=1 atom, frac/elements consistent, reduced composition
    equal to the input formula (question text; no answer information used)."""
    try:
        L=np.array(p['lattice'],float);f=np.array(p['frac'],float);el=list(p['elements'])
        ok=L.shape==(3,3) and np.isfinite(L).all() and np.isfinite(f).all() and f.ndim==2 and f.shape[1]==3 \
           and len(el)==len(f)>0 and abs(np.linalg.det(L))>1e-3
        if ok and formula is not None:
            ok=Composition(''.join(el)).reduced_formula==Composition(formula).reduced_formula
        return bool(ok)
    except Exception:return False
def one(p,q,Zmap):
    """p: prediction dict (lattice 3x3, frac, elements) or None; q: parsed answer (+Z)."""
    r=dict(n_true=len(q['Z']))
    if p is None:return r
    L=np.array(p['lattice'],float);f=np.array(p['frac'],float);h=L[2,2]
    lat=Lattice(L);abc=lat.abc;ang=lat.angles
    for k,i in zip('abc',range(3)):r[f'err_{k}']=abs(abc[i]-q['abc'][i])
    for k,i in zip(('alpha','beta','gamma'),range(3)):r[f'err_{k}']=abs(ang[i]-q['angles'][i])
    r['n_pred']=len(p['elements'])
    r['composition_equal_truth']=int(sorted(p['elements'])==sorted(q['elements']))
    t=dict(valid=True,L=L[:2,:2],xy=f[:,:2],z=(f[:,2]-.5)*h,c=h,elements=p['elements'])
    c=C.score(t,q);rms=c.get('rms')
    r.update(eq_a=c['eq_a'],lattice_basis_found=c['lattice'],comparable=c['comparable'],registered=int(rms is not None),
             matched=c['matched'],hit=c['hit'],rms=rms,xy=c.get('xy'),dz=c.get('dz'),max_site=c.get('max_site'))
    try:
        s=SM.get_rms_dist(Structure(L,p['elements'],f),Structure(q['L_A'],q['elements'],q['frac']))
        s=None if s is None else float(s[0])
    except Exception as e:s=None;r['sm_exception']=type(e).__name__
    r['sm']=s;r['sm_matched']=int(s is not None)
    return r
def aggregate(df,N):
    v=df[df.valid==1];reg=df[df.registered==1];sm=df[df.sm_matched==1]
    R=reg.rms.to_numpy();n=reg.n_true.to_numpy()
    def pooled(x):return float(np.sqrt((n*x**2).sum()/n.sum())) if len(x) else None
    a=dict(N_total=N,
      prediction_present=int(df.present.sum()),complete_valid_predictions=int(v.shape[0]),
      complete_valid_rate=float(v.shape[0]/N),composition_equal_truth=int(df.composition_equal_truth.fillna(0).sum()),
      lattice=dict(denominator=int(v.shape[0]),unit_lengths='Angstrom',unit_angles='degree',
        MAE_a=float(v.err_a.mean()),MAE_b=float(v.err_b.mean()),MAE_c=float(v.err_c.mean()),
        MAE_alpha=float(v.err_alpha.mean()),MAE_beta=float(v.err_beta.mean()),MAE_gamma=float(v.err_gamma.mean()),
        MAE_angles_mean_of_three=float(v[['err_alpha','err_beta','err_gamma']].to_numpy().mean()),
        median_err_a=float(v.err_a.median()),n_err_a_lt_0p3=int((v.err_a<.3).sum()),
        diagnostic_MAE_a_after_integer_rebasing=float(v.eq_a.mean())),
      jarvis_structurematcher=dict(unit='dimensionless (normalised by (V/N)^(1/3)); NOT Angstrom',
        matched=int(sm.shape[0]),unmatched_or_exception=int(N-sm.shape[0]),match_rate=float(sm.shape[0]/N),
        normalised_rmse_mean_over_matched=float(sm.sm.mean()) if len(sm) else None,denominator_of_mean=int(sm.shape[0]),
        median_over_matched=float(sm.sm.median()) if len(sm) else None),
      cartesian=dict(unit='Angstrom',registered=int(reg.shape[0]),unregistered=int(N-reg.shape[0]),
        denominator_of_registered_statistics=int(reg.shape[0]),
        mean_rmsd_registered=float(R.mean()) if len(R) else None,
        atom_pooled_rmsd_registered=pooled(R),median_rmsd_registered=float(np.median(R)) if len(R) else None,
        mean_inplane_xy_registered=float(reg.xy.mean()),mean_outofplane_z_registered=float(reg.dz.mean()),
        atom_pooled_inplane_xy_registered=pooled(reg.xy.to_numpy()),atom_pooled_outofplane_z_registered=pooled(reg.dz.to_numpy()),
        n_rmsd_gt_0p5=int((R>.5).sum()),n_rmsd_gt_1=int((R>1).sum()),
        matched_c5pct_maxsite0p25=int(df.matched.fillna(0).sum()),
        strict_hits_rms_lt_0p1=int(df.hit.fillna(0).sum()),strict_hit_rate_over_N=float(df.hit.fillna(0).sum()/N),
        n_rmsd_lt_0p1_registered_any=int((R<.1).sum()),
        full_sample_mean_with_unregistered_penalty={str(p):float((R.sum()+p*(N-len(R)))/N) for p in PEN},
        penalty_note='assumption for illustration only, not an official metric'),
      error_distribution=[dict(bin=b,count=int(((R>=lo)&(R<hi)).sum()),denominator=N) for b,lo,hi in BINS]
        +[dict(bin='unregistered',count=int(N-len(R)),denominator=N)])
    return a
def evaluate(preds,answers,formulas,Zmap):
    rows=[]
    for i,ans in answers.items():
        q=parse_answer(ans);q['Z']=[Zmap[e] for e in q['elements']]
        p=preds.get(i);r=dict(id=i,present=int(p is not None),valid=int(p is not None and valid(p,formulas.get(i))))
        r.update(one(p if r['valid'] else None,q,Zmap));rows.append(r)
    df=pd.DataFrame(rows)
    for k in ('registered','matched','hit','sm_matched','composition_equal_truth'):
        if k not in df:df[k]=0
        df[k]=df[k].fillna(0).astype(int)
    return df
def env():
    import pymatgen.core,scipy
    return dict(python=sys.version.split()[0],numpy=np.__version__,pandas=pd.__version__,scipy=scipy.__version__,
                pymatgen=pymatgen.core.__version__,platform=platform.platform(),machine=platform.machine())
def hashes():
    return {'score_once.py':sha(__file__),'evaluate.py':sha(S/'evaluate.py'),'scoring_config.json':sha(S/'scoring_config.json'),
            'cartesian.py':sha(RT/'10_ML2_candidate_pool/cartesian.py'),'independent_run_352.jsonl':sha(PRED),
            'submission_independent_run.csv.zip':sha(E/'predictions/submission_independent_run.csv.zip'),
            'test_parquet':sha(TEST_PARQUET),'manifest.json':sha(MANIFEST),
            'picker_lgbm.joblib':sha(RT/'16_learned_picker/picker_lgbm.joblib')}
def dryrun():
    A=read_answers(TRAIN_PARQUET);Zmap=C.Z;ids=sorted(A)[:120];A={i:A[i] for i in ids}
    rng=np.random.default_rng(20261217)
    truth={i:parse_answer(A[i]) for i in ids}
    def asp(q):return dict(lattice=q['L_A'],frac=q['frac'],elements=q['elements'])
    exact={i:asp(truth[i]) for i in ids}
    d0=evaluate(exact,A,{i:None for i in ids},Zmap);a0=aggregate(d0,len(ids))
    pert={}
    for k,i in enumerate(ids):
        p=asp(truth[i]);m=k%4
        if m==1:  # in-plane shift + periodic image (should give ~0 Cartesian after re-basing)
            p['frac']=((np.array(p['frac'])+[.37,.11,0])%1).tolist()
        elif m==2:  # random 0.03 A Gaussian displacement
            L=np.array(p['lattice']);f=np.array(p['frac']);f=f+rng.normal(0,.03,f.shape)@np.linalg.inv(L);p['frac']=f.tolist()
        elif m==3:  # wrong composition -> invalid vs formula / unregistered
            p['elements']=[p['elements'][0]]*len(p['elements'])
        pert[i]=p
    form={i:Composition(''.join(truth[i]['elements'])).reduced_formula for i in ids}
    d1=evaluate(pert,A,form,Zmap);a1=aggregate(d1,len(ids))
    checks=dict(exact_max_rms=float(d0.rms.max()),exact_registered=int(d0.registered.sum()),exact_sm_max=float(d0.sm.max()),
        exact_sm_matched=int(d0.sm_matched.sum()),exact_lat_a_max=float(d0.err_a.max()),exact_ang_max=float(d0[['err_alpha','err_beta','err_gamma']].max().max()),
        shift_max_rms=float(d1[d1.index%4==1].rms.max()),noise_mean_rms=float(d1[d1.index%4==2].rms.mean()),
        wrongcomp_valid=int(d1[d1.index%4==3].valid.sum()),wrongcomp_registered=int(d1[d1.index%4==3].registered.sum()))
    ok=(checks['exact_max_rms']<1e-6 and checks['exact_registered']==len(ids) and checks['exact_sm_max']<1e-6
        and checks['exact_lat_a_max']<1e-9 and checks['shift_max_rms']<1e-6 and 0.02<checks['noise_mean_rms']<0.08
        and checks['wrongcomp_valid']==0 and checks['wrongcomp_registered']==0)
    out=dict(mode='dryrun (Training answers only; no test data read)',n=len(ids),checks=checks,passed=bool(ok),
             aggregate_exact=a0,aggregate_perturbed=a1,env=env(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    (E/'reports/score_once_dryrun.json').write_text(json.dumps(out,indent=1));print(json.dumps(checks,indent=1),'PASSED' if ok else 'FAILED')
    assert ok
def test():
    pre=json.loads(PREREG.read_text());h=hashes()
    bad={k:(pre['sha256'][k],v) for k,v in h.items() if pre['sha256'].get(k)!=v}
    assert not bad,f'pre-registered hashes differ: {bad}'
    fd=os.open(LOCK,os.O_CREAT|os.O_EXCL|os.O_WRONLY,0o444)  # raises FileExistsError on a second attempt
    os.write(fd,json.dumps(dict(started=time.strftime('%Y-%m-%dT%H:%M:%S%z'),sha256=h)).encode());os.close(fd)
    man=json.loads(MANIFEST.read_text());form={m['id']:qformula(m['question']) for m in man}
    preds={}
    for l in open(PRED):r=json.loads(l);preds[r['id']]=r
    A=read_answers(TEST_PARQUET);ids=json.loads(IDS.read_text())
    assert sorted(A)==sorted(ids)==sorted(form),'id sets differ'
    t0=time.time();df=evaluate(preds,A,form,C.Z);N=len(ids)
    per=E/'eval_only/per_sample_scores_independent_run.csv';df.to_csv(per,index=False);os.chmod(per,0o444)
    agg=aggregate(df,N)
    out=dict(prediction_file='independent_run_352.jsonl',submission_file='submission_independent_run.csv.zip',
        authorization='Organisers have NOT replied regarding permission to access the test answers; this local evaluation '
                      'is not formally authorised. Performed once, on instruction of the team lead.',
        single_run=True,sha256=h,per_sample_location='eval_only/ (local only; not synced, not used for training)',
        runtime_s=round(time.time()-t0,1),env=env(),time=time.strftime('%Y-%m-%dT%H:%M:%S%z'),metrics=agg)
    o=E/'reports/test_aggregate_metrics.json';o.write_text(json.dumps(out,indent=1));os.chmod(o,0o444)
    pd.DataFrame(agg['error_distribution']).to_csv(E/'reports/test_error_distribution.csv',index=False)
    print(json.dumps(out,indent=1))
if __name__=='__main__':
    {'dryrun':dryrun,'test':test}[sys.argv[1]]()
